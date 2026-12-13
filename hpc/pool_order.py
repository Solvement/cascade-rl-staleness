"""Pair observed e352 prompt indices. Projections and actual consumption remain separate."""
import argparse
from itertools import combinations
import json
from pathlib import Path

from cascade.math_pool import COMPLETE, check_pool, descriptor, order, prompts
from cascade.provenance import content_id, file_sha256
from hpc.summarize import audit, read_rows


def overlaps(orders):
    return {f"{x}/{y}": len(set(orders[x]) & set(orders[y])) for x, y in combinations(sorted(orders), 2)}


def projected():
    orders = {str(seed): order(seed)[:size] for seed, size in
              [(42, 128), (101, 384), (102, 384)] + [(s, 1152) for s in range(1, 6)]}
    return dict(kind="EXPECTED_ONLY", math_pool=descriptor(), complete_prompts=COMPLETE, indices=orders,
                order_sha256={s: content_id(ids) for s, ids in orders.items()},
                intersections=overlaps(orders))


def measured(path, terminal):
    spec = json.loads((path/"run.json").read_bytes())
    event = json.loads((path/"execution.json").read_bytes())
    check_pool(spec)
    rows = read_rows(path/"metrics.jsonl") if (path/"metrics.jsonl").exists() else []
    samples = read_rows(path/"reward_samples.jsonl") if (path/"reward_samples.jsonl").exists() else []
    stage, seed, k = spec["stage"], spec["seed"], spec["k"]
    repeat = stage == "R"
    total = {"G0": 16, "P1": 48, "I1": 144, "I2": 144, "R": 144}[stage]
    if (spec["repeat"] != repeat or not event["job_id"] or len(rows) > total
            or any(event[key] != spec[key] for key in ("stage", "k", "seed", "model_id", "data_sha256"))
            or event["steps"] != total):
        raise ValueError("Unexpected training run")
    complete = event["status"] == "complete" and terminal == "COMPLETED"
    if complete:
        if len(rows) != total:
            raise ValueError("Missing completed steps")
        audit(rows, k, repeat=repeat, batch=8, lr=spec["learning_rate"], samples=samples)
    expected = order(seed)
    actual, unique = [], []
    counts = {phase: dict(zero=0, groups=0) for phase in ("initial", "updated", "consumed")}
    for t, m in enumerate(rows):
        indices = [g["prompt_id"] for g in m["groups"]]
        policy = t - t % k
        if (m["step"] != t + 1 or m["generation_policy_step"] != policy or m["policy_lag"] != t % k
                or indices != prompts(expected, t, repeat=repeat)):
            raise ValueError("Wrong prompt sequence or lag")
        zero = 0
        for i, group in enumerate(m["groups"]):
            start = ((policy if repeat else t)*8+i)*8
            ids = list(range(start, start+8))
            if group["exposure_ids"] != ids:
                raise ValueError("Wrong response order")
            values = []
            for eid in ids:
                s = samples[eid]
                if (s["exposure_id"] != eid or s["prompt_id"] != group["prompt_id"] or
                        s["group_id"] != group["group_id"] or s["reward"] not in (0, 1)):
                    raise ValueError("Mismatched response")
                values.append(s["reward"])
            zero += len(set(values)) == 1
        if m["active_groups"] != 8-zero or m["frac_reward_zero_std"] != zero/8:
            raise ValueError("Incorrect zero variance count")
        actual.extend(indices)
        phases = ["consumed"]
        if not repeat or t % k == 0:
            phases.append("initial" if policy == 0 else "updated")
            unique.extend(indices)
        for phase in phases:
            counts[phase]["zero"] += zero
            counts[phase]["groups"] += 8
    if len(set(unique)) != len(unique):
        raise ValueError("Unexpected fresh prompt reuse")
    return dict(stage=stage, k=k, seed=seed, job=event["job_id"], terminal=terminal, status=event["status"],
                error=event.get("error_type"), complete=complete, steps=len(rows), indices=actual, fresh=unique,
                order_sha256=content_id(actual), counts=counts, model_id=spec["model_id"],
                protocol_id=spec.get("protocol_id"), run_sha256=file_sha256(path/"run.json"))


def paired(runs):
    groups, cells = {}, set()
    if len({r["model_id"] for r in runs}) != 1:
        raise ValueError("Mixed stage-1 models")
    for r in runs:
        cell = (r["stage"], r["k"], r["seed"])
        if cell in cells:
            raise ValueError("Duplicate cell")
        cells.add(cell)
        key = str(r["seed"])
        prev = groups.get(key, [])
        n = min(len(prev), len(r["fresh"]))
        if prev[:n] != r["fresh"][:n]:
            raise ValueError("Within-seed pairing failed")
        if r["stage"] in ("I1", "P1") and r["complete"]:
            groups[key] = r["fresh"]
    return dict(kind="OBSERVED", math_pool=descriptor(), complete_prompts=COMPLETE,
                intersections=overlaps(groups), runs=runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--expected", action="store_true")
    source.add_argument("--run", nargs=2, action="append", metavar=("DIRECTORY", "SLURM_STATE"))
    args = parser.parse_args()
    result = projected() if args.expected else paired([measured(Path(p), s) for p, s in args.run])
    with args.output.open("x") as f:
        json.dump(result, f, sort_keys=True, separators=(",", ":"))
