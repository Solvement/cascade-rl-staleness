"""Read-only e409 P1 to main-protocol join. All anchors are supplied independently."""
import json
import os
from pathlib import Path

from cascade import continuity as c
from cascade.eval_contract import FROZEN
from cascade.math_pool import descriptor
from cascade.provenance import adapter_id, file_sha256
from cascade.register import resolve

CELLS = ((1, 101), (1, 102), (8, 101), (8, 102))


def collapse(rows):
    c.check(len(rows) == 48, "P1 incomplete endpoint")
    return collapsed_prefix(rows)


def collapsed_prefix(rows):
    return first_collapse(rows) is not None


def first_collapse(rows):
    # Each step consumes 64 responses. Integer sums implement the exact strict threshold.
    check = c.check
    check(all(r["step"] == i and r["reward_count"] == 64
                                 and type(r["reward_sum"]) in (float, int)
                                 and 0 <= r["reward_sum"] <= 64 and int(r["reward_sum"]) == r["reward_sum"]
                                 for i, r in enumerate(rows, 1)), "P1 reward denominator")
    peak = consecutive = 0
    for i in range(8, len(rows)+1):
        total = sum(r["reward_sum"] for r in rows[i-8:i])
        consecutive = consecutive+1 if 2*total < peak else 0
        if consecutive == 20:
            return i
        peak = max(peak, total)
    return None


def roster(assets):
    for name, sha in FROZEN["scorers"].items():
        c.check(file_sha256(assets/name) == sha, "scorer revision")
    result = {}
    for task, pin in FROZEN["benchmarks"].items():
        raw = (assets/f"{task}.jsonl").read_bytes()
        rows = list(map(json.loads, raw.splitlines()))
        c.check(c.digest(raw) == pin["sha256"] and len(rows) == pin["rows"], "wrong benchmark inputs")
        result[task] = rows
    return result


def panel(folder, assets, records, model_id, source_id, binding, adapter, score, answer):
    summary = c.read(folder/"summary.json")
    raw = (folder/"traces.jsonl").read_bytes()
    if assets is not None:
        from cascade.ifeval_protocol import binding as score_binding, require_protocol
        from cascade.ifeval_rescore import verify_evidence
        scoring_key = require_protocol(assets)
        verify_evidence(summary, scoring_key)
    expected = dict(FROZEN["greedy"], schema="cascade-eval-v2.1", stage="P1" if binding else "S1",
                    model_id=model_id, s1_source_id=source_id, adapter_id=adapter,
                    formal=True, panel_role="full", panel_scope="full", panel_complete=True,
                    step=48 if binding else 0, panel_contract_id=c.identity(FROZEN),
                    traces_sha256=c.digest(raw), **binding)
    c.check(c.identity({k: summary[k] for k in expected}) == c.identity(expected)
            and summary.get("diagnostic_only", False) is False
            and summary.get("kind", "EXPERIMENT") == "EXPERIMENT"
            and ("fixture" not in summary or assets is None)
            and set(summary["metrics"]) == set(FROZEN["benchmarks"])
            and summary["benchmark_sources"] == FROZEN["source_revisions"], "wrong P1 panel binding")
    seen = {k: 0 for k in records}
    totals = dict.fromkeys(seen, 0)
    for line in raw.splitlines():
        row = json.loads(line)
        task = row["benchmark"]
        c.check(task in seen and seen[task] < len(records[task])
                and row.get("diagnostic_only", False) is False and row.get("kind", "EXPERIMENT") == "EXPERIMENT",
                "unexpected panel row")
        item = records[task][seen[task]]
        # A protocol freeze is offline. Replay each recorded completion under the fixed scorer.
        decision = score(task, item, row["response"], assets)
        fixed = dict(item, **decision, answer=answer(row["response"]), s1_source_id=source_id, **binding)
        if task == "ifeval" and assets is not None:
            fixed.update(score_binding(scoring_key, row["response"]))
        c.check(c.identity({k: row[k] for k in fixed}) == c.identity(fixed), "row identity or score changed")
        seen[task] += 1
        totals[task] += int(decision["correct"])
    for key, n in seen.items():
        stat = summary["metrics"][key]
        c.check(n == FROZEN["benchmarks"][key]["rows"] == stat["n"]
                and stat["dataset_sha256"] == FROZEN["benchmarks"][key]["sha256"]
                and stat["correct"] == totals[key] and stat["accuracy"] == totals[key]/n,
                "incomplete or inconsistent panel")
    c.check(seen["math500"] == 500, "wrong MATH-500 denominator")
    return dict(summary_sha256=file_sha256(folder/"summary.json"), traces_sha256=c.digest(raw),
                math_correct=totals["math500"])


def collect(directory, runs, external, snapshot_id, protocol, records, assets, score, answer, *, synthetic=False):
    """Inputs are already resolved to their immutable register version by verify."""
    model, source = protocol["stage1_id"], protocol["s1_source_id"]
    key = c.identity(protocol)
    register_id = c.identity(c.table(external))
    baseline = panel(directory/"baseline", assets, records, model, source, {}, None, score, answer)
    entries, values = [], []
    for k, seed in CELLS:
        cell = dict(stage="P1", k=k, seed=seed, protocol_id=key, s1_source_id=source,
                    stage1_id=model, math_pool=descriptor(), steps=48, batch=8, microbatch=2,
                    learning_rate=protocol["shared_lr"], beta=0.0, repeat=False, length=2048,
                    prompt_length=1024, vllm_memory=.30, save_steps=8)
        cell_id = c.identity(cell)
        paths, terminal = c.history(external, cell_id)
        c.check(paths and isinstance(terminal, dict) and terminal["outcome"] == "complete", "missing P1 attempt")
        path = paths[-1]
        reg = c.read(path/"registration.json")
        c.check(reg["registered_ns"] > protocol["frozen_at_ns"] > 0
                and Path(reg["run_name"]).name == reg["run_name"], "late freeze or invalid run name")
        run = runs/reg["run_name"]
        kind = "SYNTHETIC" if synthetic else "EXPERIMENT"
        c.check(all(c.read(run/f).get("kind", "EXPERIMENT") == kind for f in ("run.json", "execution.json")),
                "incompatible evidence kind")
        attempt_id = c.select(path, run, register_id)
        binding = dict(cell_id=cell_id, attempt_id=attempt_id, terminal_id=c.identity(terminal),
                       register_id=register_id, snapshot_id=snapshot_id)
        endpoint = run/"checkpoint-48"
        adapter = adapter_id(endpoint)
        cp = c.checkpoint_hash(endpoint, attempt_id, 48)
        if not synthetic:
            c.check(c.read(endpoint/"checkpoint.json")["adapter_id"] == adapter, "wrong adapter")
        traces = panel(directory/f"k{k}-s{seed}", assets, records, model, source, binding, adapter, score, answer)
        entries.append(dict(k=k, seed=seed, **binding, **traces, adapter_id=adapter,
                            checkpoint_sha256=cp, metrics_sha256=file_sha256(run/"metrics.jsonl")))
        rows = list(map(json.loads, (run/"metrics.jsonl").read_bytes().splitlines()))
        gain = (traces["math_correct"]-baseline["math_correct"])/5
        values.append(dict(k=k, seed=seed, step=48, lr=protocol["shared_lr"], complete=True,
                           collapse=collapse(rows), gain_pp=gain))
    evidence = dict(protocol_id=key, register_id=register_id, snapshot_id=snapshot_id,
                    stage1_id=model, s1_source_id=source, baseline=baseline, cells=entries)
    return evidence, values


def verify(model, source, lr, p1):
    from cascade.evaluate import score_response, final_answer
    key = os.environ.get("CASCADE_P1_PROTOCOL_ID")
    c.check(key and key.isalnum() and len(key) == 64, "require prior P1 identity")
    directory = Path("evidence/p1")/key
    p = c.read(directory/"protocol.json")
    c.check(c.identity(p) == key and p["phase"] == "P1" and "p1" not in p and "grid_pp" not in p
            and p["s1_source_id"] == source and p["stage1_id"] == model
            and p.get("kind", "EXPERIMENT") == "EXPERIMENT" and p["continuity"] == "e401"
            and p["math_pool"] == descriptor() and p["shared_lr"] == lr
            and p["training_definition"] == c.DEFINITION and p["evaluation_plan"], "independent P1 configuration")
    external, snap = resolve(os.environ["CASCADE_P1_REGISTER_ID"], os.environ["CASCADE_SNAPSHOT_HEAD"])
    assets = Path(os.environ["CASCADE_PANEL_ASSETS"])
    packet, values = collect(directory, Path("runs"), external, snap, p, roster(assets), assets,
                             score_response, final_answer)
    c.check(c.identity(packet) == os.environ["CASCADE_P1_EVIDENCE_ID"]
            and c.identity(values) == c.identity(p1), "different P1 archive or supplied gain")
    return packet


def bound(p):
    """Cheap launch-time join to the independently pinned, already replayed packet."""
    e = p.get("p1_evidence", {})
    c.check(c.identity(e) == os.environ.get("CASCADE_P1_EVIDENCE_ID")
            and e["protocol_id"] == os.environ["CASCADE_P1_PROTOCOL_ID"]
            and e["register_id"] == os.environ["CASCADE_P1_REGISTER_ID"]
            and e["stage1_id"] == p["stage1_id"] and e["s1_source_id"] == p["s1_source_id"]
            and [(x["k"], x["seed"]) for x in e["cells"]] == list(CELLS), "P1 evidence anchor")
    values = [dict(k=x["k"], seed=x["seed"], step=48, lr=p["shared_lr"], complete=True, collapse=False,
                   gain_pp=(x["math_correct"]-e["baseline"]["math_correct"])/5) for x in e["cells"]]
    c.check(c.identity(values) == c.identity(p["p1"]), "P1 gain substitution")
