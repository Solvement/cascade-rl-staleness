"""Verify clean-process artifacts and compare the three diagnostic prefixes, without tolerances."""
import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from cascade.provenance import adapter_id, file_sha256
from hpc.resume_probe import state_hash
from hpc.summarize import audit, read_rows

ARMS = ("Full-1", "Full-2", "Resume-8")


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    with path.open("x") as out:
        json.dump(value, out, sort_keys=True, indent=2)


def check(path):
    resume = path.name == "Resume-8"
    first = 9 if resume else 1
    event = read(path / "execution.json")
    src = path.parent / "Full-1"
    if (event["status"] != "complete" or event["steps"] != 16
            or event["resume"] != (str((path / "checkpoint-8").resolve()) if resume else None)
            or read(path / "run.json") != read(src / "run.json")):
        raise ValueError("Inconsistent run identity, execution or origin")
    trace, responses = read_rows(path / "metrics.jsonl"), read_rows(path / "reward_samples.jsonl")
    if len(trace) != 16 or len(responses) != 1024 or any(not x["finite"] for x in trace):
        raise ValueError("Incomplete or nonfinite trajectory")
    audit(trace, 1, batch=8, samples=responses)
    if resume and (trace[:8] != read_rows(src / "metrics.jsonl")[:8]
                   or responses[:512] != read_rows(src / "reward_samples.jsonl")[:512]):
        raise ValueError("Changed origin prefix")
    for t in range(first, 17):
        requests = read_rows(path / f"requests-{t}.jsonl")
        if len(requests) != 64:
            raise ValueError("Missing requests")
        for j, req in enumerate(requests):
            i = 64*(t-1)+j
            if (req["exposure_id"] != responses[i]["exposure_id"] or req["exposure_id"] != i
                    or req["request_seed"] != 100_000_300 + i or not req["token_ids"]):
                raise ValueError("Request seed, sample or ordering mismatch")
    report = dict(pre9=read(path / "before-rollout.json"), job=event["job_id"], checkpoints={})
    for step in (8, 16):
        c = path / f"checkpoint-{step}"
        trainer = read(c / "trainer_state.json")
        if (trainer["max_steps"] != 96 or trainer["global_step"] != step
                or read(c / "checkpoint.json")["adapter_id"] != adapter_id(c)):
            raise ValueError("Wrong schedule or adapter identity")
        item = {"adapter": state_hash(load_file(str(c / "adapter_model.safetensors"), device="cpu"))}
        for name in ("optimizer.pt", "scheduler.pt", "cascade_rollout.pt", "rng_state.pth"):
            # Private job outputs only.
            state = torch.load(c / name, map_location="cpu", weights_only=name != "rng_state.pth")
            if name == "optimizer.pt" and (not state["state"] or any(int(x["step"]) != step
                                                                   for x in state["state"].values())):
                raise ValueError("Wrong optimizer progress")
            if name == "scheduler.pt" and state["last_epoch"] != step:
                raise ValueError("Wrong scheduler progress")
            if name == "cascade_rollout.pt" and (state["step"] != step or state["buffer"] is not None):
                raise ValueError("Wrong rollout boundary")
            item[name] = state_hash(state)
            del state
        report["checkpoints"][str(step)] = item
        with (path / f"checkpoint-{step}.sha256").open("x") as manifest:
            for f in sorted(c.iterdir()):
                if f.is_file():
                    manifest.write(f"{file_sha256(f)}  {f.name}\n")
    save(path / "verified.json", report)
    print(path.name, "verified checkpoint hashes and update coverage", flush=True)


def differences(root, arm):
    left, right = root / "Full-1", root / arm
    start = 9 if arm == "Resume-8" else 1
    x, y = [read(p / "verified.json") for p in (left, right)]
    pre = {k: x["pre9"]["state"][k]["loaded"] == v["loaded"] for k, v in y["pre9"]["state"].items()}
    pre.update(policy=x["pre9"]["policy"] == y["pre9"]["policy"],
               prompt=x["pre9"]["prompt_tokens_sha256"] == y["pre9"]["prompt_tokens_sha256"])
    endpoints = {t: {k: a == y["checkpoints"][t][k] for k, a in state.items()}
                 for t, state in x["checkpoints"].items()}
    a, b = [read_rows(p / "metrics.jsonl") for p in (left, right)]
    l, r = [read_rows(p / "reward_samples.jsonl") for p in (left, right)]
    result = []
    for t in range(start, 17):
        m, n = a[t-1], b[t-1]
        trace = [k for k in ("groups", "learning_rate", "reward_sum", "dapo_tokens",
                             "grad_norm", "dapo_loss", "loss", "entropy") if m[k] != n[k]]
        row = dict(step=t, trace=trace, grad_norm=[m["grad_norm"], n["grad_norm"]],
                   tokens=0, texts=0, rewards=0, seeds=0, prompts=0, first=None)
        q, s = [read_rows(p / f"requests-{t}.jsonl") for p in (left, right)]
        for u, v in zip(q, s, strict=True):
            i = u["exposure_id"]
            row["prompts"] += u["prompt_sha256"] != v["prompt_sha256"]
            row["seeds"] += u["request_seed"] != v["request_seed"]
            row["tokens"] += u["token_ids"] != v["token_ids"]
            row["texts"] += l[i]["completion"] != r[i]["completion"]
            row["rewards"] += l[i]["reward"] != r[i]["reward"]
            if row["first"] is None and u["token_ids"] != v["token_ids"]:
                aa, bb = u["token_ids"], v["token_ids"]
                row["first"] = [i, next((j for j, (k, h) in enumerate(zip(aa, bb)) if k != h), min(len(aa), len(bb)))]
        result.append(row)
    same = all(pre.values()) and all(all(d.values()) for d in endpoints.values()) and all(
        not any(z[k] for k in ("trace", "tokens", "texts", "rewards", "seeds", "prompts")) for z in result)
    return dict(pre9=pre, checkpoints=endpoints, steps=result, exact=same)


def summarize(root):
    restored = {name: {k: v["loaded"] == v["saved"]
                       for k, v in read(root / name / "verified.json")["pre9"]["state"].items()}
                for name in ARMS}
    pairs = {name: differences(root, name) for name in ARMS[1:]}
    result = dict(restored=restored, comparisons=pairs,
                  exact=all(all(p.values()) for p in restored.values()) and all(v["exact"] for v in pairs.values()))
    save(root / "comparison.json", result)
    print("Diagnostic comparison only. Strict equality:", result["exact"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("arm", choices=(*ARMS, "compare"))
    args = parser.parse_args()
    if args.arm == "compare":
        summarize(args.root)
    else:
        check(args.root / args.arm)
