"""Evaluation scope and immutable inputs for the Qwen panel in PLAN 6cb8c87."""
import json
from pathlib import Path

from cascade.provenance import content_id, file_sha256


FROZEN = json.loads(Path(__file__).with_name("formal_panel.json").read_bytes())
FULL = frozenset(FROZEN["benchmarks"])
CADENCE = frozenset({"ifeval", "math500"})
GATE = frozenset({"ifeval"})


def scope(step, stage, names, role=None):
    """An endpoint always needs five tasks. Shards are never standalone panels."""
    present = frozenset(names)
    if not present or len(present) != len(names) or not present <= FULL:
        raise ValueError("Unknown, empty or duplicate benchmark list")
    end = {"S1": 0, "P1": 48, "I1": 144, "I2": 144, "R": 144}.get(stage)
    if (end is None or type(step) is not int or not 0 <= step <= end
            or (step == 0) != (stage == "S1") or step % 16):
        raise ValueError("Invalid formal stage or update")
    if role is None:
        if present == CADENCE and step < end:
            role = "cadence"
        else:
            role = "full"
    if role == "partial" and present < FULL:
        return role
    if role == "s1_gate" and stage == "S1" and present == GATE:
        return role
    if role == "cadence" and step < end and present == CADENCE:
        return role
    if role in ("matched", "full") and present == FULL:
        return role
    raise ValueError("Incomplete or incorrect panel for this evaluation role")


def verify_inputs(args, manifest, datasets, source_id):
    stage = "S1"
    if args.adapter:
        run = json.loads((args.adapter.parent / "run.json").read_bytes())
        if run.get("s1_source_id") != source_id or run.get("model_id") != args.stage1_id:
            raise ValueError("Different S1 execution in adapter run")
        stage = run["stage"]
    role = scope(args.step, stage, args.benchmarks, getattr(args, "panel_role", None))
    for key in ("seed", "max_new_tokens", "max_model_len", "batch_size"):
        if type(getattr(args, key)) is not int or getattr(args, key) != FROZEN["greedy"][key]:
            raise ValueError(f"Changed formal decoding parameter {key}")
    for name, (rows, digest) in datasets.items():
        if (manifest["source_revisions"][name] != FROZEN["source_revisions"][name]
                or {"rows": len(rows), "sha256": digest} != FROZEN["benchmarks"][name]):
            raise ValueError(f"Changed benchmark or revision {name}")
    for file, expected in FROZEN["scorers"].items():
        task = "ifbench" if file.startswith("scorers/ifbench") else "ifeval"
        if task in datasets and file_sha256(args.assets_dir / file) != expected:
            raise ValueError(f"Changed official scorer {file}")
    label = {"cadence": "core", "matched": "full"}.get(role, role)
    return {"panel_role": role, "panel_scope": label,
            "stage": stage, "panel_complete": role in ("full", "matched"),
            "panel_contract_id": content_id(FROZEN)}


def read_parts(args, datasets, panel, source_id, adapter_id, score, answer):
    """Replay disjoint whole benchmarks. No inference or best-of duplicate selection."""
    result = {}
    for directory in args.reuse_panel:
        summary = json.loads((directory / "summary.json").read_bytes())
        path = directory / "traces.jsonl"
        expected = dict(FROZEN["greedy"], schema="cascade-eval-v2.1", s1_source_id=source_id,
                        step=args.step, stage=panel["stage"], model_id=args.stage1_id,
                        adapter_id=adapter_id, panel_contract_id=content_id(FROZEN),
                        traces_sha256=file_sha256(path))
        names = summary["metrics"]
        role = summary.get("panel_role")
        if (any(summary.get(k, object()) != v for k, v in expected.items())
                or role not in ("partial", "cadence", "s1_gate")
                or scope(args.step, panel["stage"], names, role) != role
                or summary.get("formal") is not (role != "partial")
                or not names.keys() <= datasets.keys() or names.keys() & result.keys()):
            raise ValueError("Different source, duplicate task or damaged evaluation part")
        records = {name: [] for name in names}
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                records[row["benchmark"]].append(row)
        for name, metric in names.items():
            original, digest = datasets[name]
            rows = records[name]
            if name == "ifeval":
                from cascade.ifeval_protocol import binding
                from cascade.ifeval_rescore import verify_evidence
                verify_evidence(summary, panel["ifeval_protocol_id"])
            if (len(original) != len(rows) or metric["n"] != len(rows)
                    or metric["dataset_sha256"] != digest
                    or summary["benchmark_sources"][name] != FROZEN["source_revisions"][name]):
                raise ValueError("Incomplete or different evaluation roster")
            for item, row in zip(original, rows, strict=True):
                values = dict(item, **score(name, item, row["response"], args.assets_dir),
                              answer=answer(row["response"]), s1_source_id=source_id)
                if name == "ifeval":
                    values.update(binding(panel["ifeval_protocol_id"], row["response"]))
                if content_id({k: row[k] for k in values}) != content_id(values):
                    raise ValueError("Evaluation part failed input or score replay")
            total = sum(r["correct"] for r in rows)
            checks = [v for r in rows for v in r.get("instruction_correct", [])]
            if (metric["correct"] != total or metric["accuracy"] != total / len(rows)
                    or metric["response_tokens"] != sum(r["response_tokens"] for r in rows)
                    or (checks and metric["instruction_strict_accuracy"] != sum(checks)/len(checks))):
                raise ValueError("Evaluation part failed aggregation")
            result[name] = (rows, dict(metric, reused_traces_sha256=summary["traces_sha256"]))
    return result
