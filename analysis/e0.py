"""Local E0 export. Preserve incomplete evidence without inventing measurements."""

import json
import math
from collections import defaultdict
from hashlib import sha256
from pathlib import PurePosixPath, PureWindowsPath

from .inputs import document, manifest, records, require, sha, strict_bit, string
from .design import (
    BALANCED,
    CURRENT,
    LEGACY,
    is_balanced,
    schedule,
    validate_merge,
    validate_config,
    validate_protocol,
)
from .systems import diagnostics
from . import ifeval
from .formal import (
    CORE,
    FULL,
    SELECTION,
    check_merge,
    evidence,
    check_evidence,
    source_join,
)
from . import banks, continuity, panels as panel_contract, pool
from .s1 import file_hash
from .records import (
    _read_with_pool,
    DOMAINS,
    END,
    GRID,
    STEPS,
    count,
    equal_number,
    number,
    run_id,
    validate_bank,
    validate_domains,
)

# Keep only scalar diagnostics. Never export prompts, generations or token logps.
FIELDS = (
    "schema",
    "stage",
    "seed",
    "k",
    "repeat",
    "beta",
    "bias_corrected",
    "model_id",
    "step",
    "reward_sum",
    "reward_count",
    "reward",
    "finite",
    "loss",
    "dapo_loss",
    "grad_norm",
    "active_tokens",
    "policy_lag",
    "generation_policy_step",
    "reuse",
)


def metrics(path, k=None, config=None, *, e352=False):
    """Sanitized scalar audit for v1 diagnostics or v2 metrics, before any joining."""
    seen, observed, missing = {}, [], defaultdict(list)
    duplicates = 0
    for row in records(path):
        step = row.get("step")
        require(count(step, END) and step > 0, "missing or invalid update step")
        if e352:
            require(
                step == len(observed) + 1, "e352 requires a contiguous consumed prefix"
            )
        digest = sha256(json.dumps(row, sort_keys=True).encode()).digest()
        if step in seen:
            require(seen[step] == digest, f"conflicting duplicate update {step}")
            duplicates += 1
            continue
        seen[step] = digest
        for name in FIELDS:
            if row.get(name) is None:
                missing[name].append(step)
                continue
            value = row[name]
            if name in ("finite", "repeat", "bias_corrected"):
                ok = type(value) is bool
            elif name in ("schema", "stage"):
                ok = string(value)
            elif name == "model_id":
                ok = sha(value)
            elif name in ("seed", "k"):
                ok = type(value) is int
            elif name in ("reward_count", "active_tokens", "reuse"):
                ok = type(value) is int and value > 0
            elif name in ("policy_lag", "generation_policy_step"):
                ok = type(value) is int and value >= 0
            else:
                ok = number(value)
            require(ok, f"step {step}: invalid {name}")
        if config is not None:
            if "s1_source_id" in config and "s1_source_id" in row:
                require(
                    row["s1_source_id"] == config["s1_source_id"],
                    "training update S1 source ID mismatch",
                )
            expected = {
                f: config[f]
                for f in ("stage", "seed", "k", "beta", "model_id", "repeat")
            }
            expected.update(
                schema="cascade-train-v2.1",
                bias_corrected=config["stage"] == "I2",
                reward_count=8 * config["batch"],
            )
            for field, value in expected.items():
                require(
                    row.get(field) in (None, value),
                    f"step {step}: inconsistent {field}",
                )
        wins, n = row.get("reward_sum"), row.get("reward_count")
        if n is not None:
            require(n % 8 == 0, f"step {step}: expected groups of eight")
        if wins is not None:
            require(
                wins >= 0 and int(wins) == wins and (n is None or wins <= n),
                f"step {step}: invalid binary reward_sum",
            )
        if row.get("reward") is not None:
            require(0 <= row["reward"] <= 1, f"step {step}: invalid reward")
            if n is not None and wins is not None:
                require(
                    math.isclose(row["reward"], wins / n, abs_tol=1e-7),
                    f"step {step}: inconsistent reward",
                )
        if k is not None:
            lag = (step - 1) % k
            for field, expected in (
                ("policy_lag", lag),
                ("generation_policy_step", step - 1 - lag),
                ("reuse", lag + 1 if config and config["repeat"] else 1),
            ):
                require(
                    row.get(field) in (None, expected),
                    f"step {step}: incompatible {field}",
                )
        observation = {name: row[name] for name in FIELDS if row.get(name) is not None}
        if config is not None:
            observation.update(diagnostics(row))
        if e352 and all(field in row for field in ("generation_policy_step", "repeat")):
            observation.update(pool.group_fields(row))
        observed.append(observation)
    return {
        "observations": sorted(observed, key=lambda x: x["step"]),
        "duplicates": duplicates,
        "missing_fields": {f: sorted(v) for f, v in missing.items()},
        "missing_steps": sorted(set(range(1, END + 1)) - seen.keys()),
    }


def diagnostic(path):
    return {
        "kind": "DIAGNOSTIC_ONLY",
        "schema": "cascade-metrics-audit-1",
        "input_sha256": sha256(path.read_bytes()).hexdigest(),
        "not_supplied": ["run metadata", "S1", "IFEval", "MATH-500", "forward KL"],
        **metrics(path),
    }


def need(obj, *names):
    require(isinstance(obj, dict), "expected object")
    missing = [f for f in names if obj.get(f) is None]
    if missing:
        raise KeyError(", ".join(missing))


def identity(summary, source, adapter, shared, schema):
    need(summary, "schema")
    need(source, "model_id", "model")
    require(
        summary["schema"] == schema
        and string(source["model"])
        and sha(source["model_id"]),
        "invalid policy metadata",
    )
    require(
        shared.setdefault("model_id", source["model_id"]) == source["model_id"],
        "model ID mismatch",
    )
    if shared.get("formal"):
        source_join(source, shared["s1_source_id"])
        source_join(summary, shared["s1_source_id"], required=False)
    if "adapter_id" not in summary:
        raise KeyError("adapter_id")
    digest = summary["adapter_id"]
    require(digest is None if adapter is None else sha(digest), "invalid adapter ID")
    require(
        shared.setdefault(("adapter", adapter), digest) == digest, "adapter ID mismatch"
    )


def execution_record(directory, config):
    """Join the producer's latest attempt to its append-only history and run."""
    terminal = document(directory / "execution.json")
    events = list(records(directory / "events.jsonl"))
    if "s1_source_id" in config:
        require(
            all(
                e.get("s1_source_id", config["s1_source_id"]) == config["s1_source_id"]
                for e in events
            ),
            "execution S1 source ID mismatch",
        )
    if not events:
        raise KeyError("execution events")
    require(
        json.dumps(events[-1], sort_keys=True) == json.dumps(terminal, sort_keys=True),
        "execution.json differs from last event",
    )
    need(terminal, "adapter_root", "steps")
    root = terminal["adapter_root"]
    require(string(root), "invalid adapter_root")
    path = PurePosixPath(root) if root.startswith("/") else PureWindowsPath(root)
    require(
        path.is_absolute() and str(path) == root and ".." not in path.parts,
        "invalid original adapter root",
    )
    require(terminal["steps"] == END, "unexpected I1/I2 step budget")
    fields = ("stage", "seed", "k", "model_id", "data_sha256")
    start = None
    for event in events:
        need(event, "schema", "adapter_root", "steps", "started_ns", "status", *fields)
        require(
            event["schema"] == "cascade-execution-v2.1"
            and event["adapter_root"] == root
            and all(
                type(event[f]) is type(config[f]) and event[f] == config[f]
                for f in fields
            )
            and count(event["steps"], END)
            and event["steps"] > 0
            and type(event["started_ns"]) is int,
            "execution identity mismatch",
        )
        if "resume" not in event or "job_id" not in event:
            raise KeyError("resume or job_id")
        if event["resume"] is not None:
            require(
                event["resume"]
                in {
                    str(path / f"checkpoint-{t}") for t in range(1, event["steps"] + 1)
                },
                "resume checkpoint outside run",
            )
        status = event["status"]
        if status == "incomplete":
            require(
                "ended_ns" not in event and "error_type" not in event,
                "invalid start event",
            )
            start = event
            continue
        need(event, "ended_ns")
        require(
            status in ("complete", "crashed", "nonfinite")
            and start is not None
            and all(event.get(f) == v for f, v in start.items() if f != "status")
            and type(event["ended_ns"]) is int
            and event["ended_ns"] >= event["started_ns"],
            "invalid terminal event or attempt mismatch",
        )
        require(
            "error_type" not in event
            if status == "complete"
            else string(event.get("error_type")),
            "inconsistent terminal error",
        )
        start = None
    # Wall time over recorded attempts only. An unfinished attempt has no known duration.
    ended = [e for e in events if "ended_ns" in e]
    wall = (
        sum(e["ended_ns"] - e["started_ns"] for e in ended) / 1e9
        if len(ended) * 2 == len(events)
        else None
    )
    return terminal, path, min(e["started_ns"] for e in events), wall


def checkpoint_adapter(directory, root, step, config, shared):
    name = f"checkpoint-{step}"
    record = document(directory / name / "checkpoint.json")
    if shared.get("formal"):
        source_join(record, shared["s1_source_id"], required=False)
    need(record, "step", "model_id", "adapter_id", "adapter")
    expected = str(root / name)
    require(
        type(record["step"]) is int
        and record["step"] == step
        and record["model_id"] == config["model_id"]
        and record["adapter"] == expected
        and sha(record["adapter_id"]),
        f"{name}: checkpoint mapping mismatch",
    )
    shared["adapter", expected] = record["adapter_id"]
    return expected


def evaluation(directory, adapter, shared, *, stage="S1", gate=False):
    summary = document(directory / "summary.json")
    identity(summary, summary, adapter, shared, "cascade-eval-v2.1")
    need(
        summary, "model", "metrics", "temperature", "enable_thinking", "max_new_tokens"
    )
    require(
        "adapter" in summary and summary["adapter"] == adapter,
        "evaluation model/adapter mismatch",
    )
    require(
        equal_number(summary["temperature"], 0)
        and summary["enable_thinking"] is False
        and summary["max_new_tokens"] == 2048,
        "expected greedy non-thinking 2048-token evaluation",
    )
    formal = shared.get("formal")
    profile = {}
    panels = CORE
    if formal:
        if ifeval.ID in shared or ifeval.ID in summary or ifeval.REPLAY in summary:
            ifeval.receipt(summary, shared.get(ifeval.ID), directory=directory)
        binding = {k: summary[k] for k in SELECTION if k in summary}
        # Pre-e401 archived summaries have no attempt fields at all.
        require(
            (not binding and stage != "P1")
            or (adapter is not None and all(sha(binding.get(k)) for k in SELECTION)),
            "invalid evaluation snapshot binding",
        )
        scope = panel_contract.check_header(
            summary, summary["metrics"], summary.get("step"), stage, gate=gate
        )
        if scope == "full":
            panels = FULL
        elif scope == "s1_gate":
            panels = {"ifeval": CORE["ifeval"]}
        roster = panel_contract.Roster(panels)
    scores = {name: {} for name in panels}
    instruction_wins, instruction_count = defaultdict(int), defaultdict(int)
    for row in records(directory / "traces.jsonl"):
        need(row, "benchmark")
        name = row["benchmark"]
        require(string(name), "invalid benchmark")
        if name not in panels:
            require(not formal and name in FULL, "unknown or undeclared benchmark")
            continue
        if formal:
            source_join(row, shared["s1_source_id"])
            if name == "ifeval" and (ifeval.ID in shared or ifeval.ID in row):
                answer, bits = ifeval.check_row(row, shared.get(ifeval.ID))
                if row["key"] in ifeval.KEYS:
                    profile[str(row["key"])] = ifeval.strict_options(
                        row["key"], answer, bits
                    )
            elif ifeval.ID in row:
                ifeval.bind(row, shared.get(ifeval.ID))
            require(
                {k: row[k] for k in SELECTION if k in row} == binding,
                "evaluation trace differs from selected attempt or snapshot",
            )
            roster.add(name, row)
        need(row, "id", "correct")
        if "response" in row:
            raw = row["response"]
            require(isinstance(raw, str), "invalid raw response")
            _, marker, tail = raw.rpartition("</think>")
            require(
                row.get("answer") == (tail.strip() if marker else raw),
                "scored answer differs from final response",
            )
        key = row["id"]
        require(
            string(key) and key not in scores[name], f"{name}: invalid or duplicate ID"
        )
        if name in ("ifeval", "ifbench"):
            need(row, "key", "instruction_correct")
            require(
                (type(row["key"]) is int or (name == "ifbench" and string(row["key"])))
                and str(row["key"]) == key,
                f"{name} id/key mismatch",
            )
            scores[name][key] = strict_bit(row, checks_required=True)
            checks = row["instruction_correct"]
            if "instruction_ids" in row:
                require(
                    isinstance(row["instruction_ids"], list)
                    and len(row["instruction_ids"]) == len(checks),
                    "instruction count mismatch",
                )
            instruction_wins[name] += sum(checks)
            instruction_count[name] += len(checks)
        else:
            require(type(row["correct"]) is bool, f"invalid {name} decision")
            scores[name][key] = int(row["correct"])
    verified = {}
    for name, size in panels.items():
        need(summary["metrics"], name)
        metric = summary["metrics"][name]
        need(metric, "dataset_sha256", "correct", "n", "accuracy")
        found = scores[name]
        if len(found) < size:
            raise KeyError(f"{name}: {size - len(found)} prompt records missing")
        if name in ("ifeval", "ifbench") and "instruction_strict_accuracy" in metric:
            require(
                equal_number(
                    metric["instruction_strict_accuracy"],
                    instruction_wins[name] / instruction_count[name],
                ),
                "strict instruction accuracy mismatch",
            )
        require(
            sha(metric["dataset_sha256"])
            and len(found) == size
            and count(metric["n"], size)
            and metric["n"] == size
            and count(metric["correct"], size)
            and sum(found.values()) == metric["correct"]
            and equal_number(metric["accuracy"], metric["correct"] / size),
            f"{name}: trace vs summary counts or fractional accuracy mismatch",
        )
        join = (metric["dataset_sha256"], set(found), summary.get("chat_template"))
        require(
            shared.setdefault(name, join) == join,
            f"{name}: dataset, IDs or template changed",
        )
        if formal:
            source_join(metric, shared["s1_source_id"], required=False)
            ifeval.check_mentions(shared.get(ifeval.ID), metric)
            roster.check(name, metric)
            if name in ("ifeval", "ifbench"):
                require(
                    "instruction_strict_accuracy" in metric,
                    "missing strict instruction accuracy",
                )
            verified[name] = dict(
                n=len(found),
                correct=sum(found.values()),
                dataset_sha256=metric["dataset_sha256"],
                ids_sha256=pool.digest(sorted(found)),
            )
    if formal:
        if ifeval.ID in shared:
            require(
                instruction_count["ifeval"] == ifeval.INSTRUCTIONS,
                "IFEval instruction coverage differs from replay",
            )
        require(
            file_hash(directory / "traces.jsonl") == summary["traces_sha256"],
            "evaluation traces hash mismatch",
        )
        panel = summary.get("panel")
        source_join(panel, shared["s1_source_id"], required=False)
        ifeval.check_mentions(shared.get(ifeval.ID), panel)
        accuracies = [row["correct"] / row["n"] for row in verified.values()]
        require(
            equal_number(panel.get("mean_accuracy"), sum(accuracies) / len(accuracies))
            and equal_number(panel.get("worst_accuracy"), min(accuracies)),
            "panel aggregate differs from verified benchmarks",
        )
    return {
        **(
            {"eval_evidence": dict(evidence(summary), benchmarks=verified)}
            if formal
            else {}
        ),
        **(
            {"math_correct": sum(scores["math500"].values())}
            if "math500" in scores
            else {}
        ),
        **({ifeval.PROFILE: profile} if profile else {}),
        "if_correct": sum(scores["ifeval"].values()),
        "if_pass": scores["ifeval"],
    }


def gate_result(point, merge, files):
    from .b0 import rescore

    require(
        files.ifeval_base and files.ifeval_originals,
        "S1 gate requires e456 base and original 76450 traces",
    )
    base = {}
    report = rescore(
        files.ifeval_base, files.ifeval_originals, files.ifeval_protocol, base_pair=base
    )
    require(
        report["model_id"] == merge["source_id"]
        and point["eval_evidence"]["model_id"] == merge["model_id"],
        "wrong S1 gate model or base",
    )
    return dict(
        kind="EXPERIMENT",
        schema="cascade-s1-gate-e456-1",
        ifeval_protocol_id=report[ifeval.ID],
        model_id=merge["model_id"],
        s1_source_id=merge["s1_source_id"],
        base_traces_sha256=report["traces_sha256"],
        s1_traces_sha256=point["eval_evidence"]["traces_sha256"],
        **ifeval.gate(base, point),
    )


def s1_gate(path, merge_path, files):
    """The single-task S1 check cannot substitute for a full S1 main panel."""
    require(
        path.name == "summary.json" and files and not files.archive,
        "missing current S1 evidence",
    )
    merge = document(merge_path)
    validate_merge(merge, merge.get("model_id"))
    check_merge(merge, s1_files=files, roots=(path.parent, merge_path.parent))
    shared = dict(
        formal=True,
        s1_source_id=merge["s1_source_id"],
        model_id=merge["model_id"],
        ifeval_protocol_id=ifeval.frozen(files.ifeval_protocol, path.parent),
    )
    try:
        point = evaluation(path.parent, None, shared, gate=True)
    except KeyError as exc:
        raise ValueError("incomplete S1 gate evaluation") from exc
    return gate_result(point, merge, files)


def forward_kl(directory, adapter, shared, *, sparse=False):
    summary = document(directory / "summary.json")
    need(summary, "estimator", "reference", "metrics")
    require(
        summary["estimator"] == "exact"
        and "current_adapter" in summary
        and summary["current_adapter"] == adapter,
        "KL estimator/adapter mismatch",
    )
    ref = summary["reference"]
    identity(summary, ref, adapter, shared, "cascade-kl-v2.1")
    need(
        ref,
        "model",
        "responses_sha256",
        "schema_version",
        "num_prompts_per_domain",
        "responses_per_prompt",
        "enable_thinking",
        "temperature",
        "top_p",
        "top_k",
    )
    validate_bank(ref)
    metrics = summary["metrics"]
    domains = (
        DOMAINS[:1]
        if sparse and isinstance(metrics, dict) and "if" not in metrics
        else DOMAINS
    )
    need(metrics, *domains)
    for domain in domains:
        if shared.get("formal") and domain in metrics:
            source_join(metrics[domain], shared["s1_source_id"], required=False)
        need(
            metrics[domain],
            "forward_kl_nats_sum",
            "n_active_tokens",
            "n_responses",
            "forward_kl_nats_per_active_token",
            "forward_kl_nats_per_response",
        )
    counts = validate_domains(metrics, self_score=adapter is None, sparse=sparse)
    proof = {}
    if shared.get("formal"):
        source_join(summary, shared["s1_source_id"])
        ifeval.check_mentions(shared.get(ifeval.ID), summary, ref, *metrics.values())
        require(
            summary.get("formal") is True and summary.get("roles") == banks.ROLES,
            "diagnostic or invalid KL score roles",
        )
        proof = evidence(summary, ref)
        require(
            summary.get("scope") == ("dual" if "if" in metrics else "i1_savings"),
            "KL scope differs from scored domains",
        )
        proof["domain_proofs"] = banks.score_proofs(
            directory / "traces.jsonl", ref, metrics, baseline=adapter is None
        )
    reference, expected = shared.setdefault("reference", (ref, counts))
    require(
        reference == ref
        and all(n is None or n == m for n, m in zip(counts, expected, strict=True)),
        "KL bank or domain token count changed",
    )
    return {
        **({"kl_evidence": proof} if shared.get("formal") else {}),
        "kl_sum": metrics["math"]["forward_kl_nats_sum"],
        "active_tokens": counts[0],
        "forward_kl": {d: metrics[d] for d in domains},
    }


def run_config(path, shared, grid=GRID, plan=None):
    config = document(path)
    if shared.get("formal"):
        source_join(config, shared["s1_source_id"])
        ifeval.check_mentions(shared.get(ifeval.ID), config)
    need(
        config,
        "stage",
        "seed",
        "k",
        "protocol",
        "domain",
        "batch",
        "repeat",
        "full",
        "beta",
        "model_id",
        "model_sha256",
        "data_sha256",
    )
    key = config["stage"], config["k"], config["seed"]
    require(
        type(key[1]) is int and type(key[2]) is int and key in grid,
        f"unexpected run {key}",
    )
    require(
        (
            (config["protocol"] == "2.1" and not is_balanced(plan))
            or (
                config["protocol"] == "2.2"
                and plan is not None
                and "protocol_id" in config
            )
        )
        and shared.setdefault("run_version", config["protocol"]) == config["protocol"]
        and config["domain"] == "math"
        and config["repeat"] is (key[0] == "R")
        and config["full"] is False
        and type(config["batch"]) is int
        and config["batch"] > 0
        and number(config["beta"])
        and config["beta"] == (0.05 if key[0] == "I2" else 0),
        f"{key}: incompatible training configuration",
    )
    if plan:
        need(config, "learning_rate")
        validate_config(plan, config)
        if "reference_model_id" in config:
            require(
                config["reference_model_id"] == plan["s1_gate_model_id"],
                "reference model mismatch",
            )
    fingerprint = config["model_sha256"]
    require(
        isinstance(fingerprint, dict)
        and fingerprint
        and all(sha(v) for v in fingerprint.values()),
        "missing model fingerprint",
    )
    digest = sha256(
        json.dumps(fingerprint, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    require(
        digest == config["model_id"] == shared.setdefault("model_id", digest),
        "model ID mismatch",
    )
    training = config["data_sha256"], config["batch"]
    require(
        sha(training[0]) and shared.setdefault("training", training) == training,
        "training dataset or batch changed",
    )
    return key, config


def convert(path, *, s1_files=None):
    spec = manifest(path, "cascade-e0-1")
    issues, shared, seen, roots, paths = [], {}, set(), set(), set()
    out = {"kind": spec["kind"], "runs": [], "kl_domains": list(DOMAINS)}

    shared["formal"] = spec["kind"] == "EXPERIMENT"
    plan = spec.get("plan")
    amended = False
    grid = GRID
    if (
        any(key in spec for key in ("plan", "protocol", "protocol_id"))
        or shared["formal"]
    ):
        grid = schedule(plan)
        out["plan"] = plan
        shared["model_id"] = plan["s1_gate_model_id"]
        if (
            shared["formal"]
            or is_balanced(plan)
            or "protocol" in spec
            or "protocol_id" in spec
        ):
            require(string(spec.get("protocol")), "expected local protocol JSON")
            protocol = document(path.parent / spec["protocol"])
            validate_protocol(
                plan, protocol, spec.get("protocol_id"), kind=spec["kind"]
            )
            out.update(protocol_id=spec["protocol_id"], stage2_protocol=protocol)
            amended = "math_pool" in protocol
            if amended:
                pool.check_pool(protocol["math_pool"], spec)
                if "pool_history" in spec:
                    require(string(spec["pool_history"]), "expected e352 history path")
                    out["pool_history"] = document(path.parent / spec["pool_history"])
        require(string(spec.get("merge")), "missing path to S1 merge.json")
        merge_path = path.parent / spec["merge"]
        merge = document(merge_path)
        validate_merge(merge, shared["model_id"])
        out["merge"] = {
            f: merge[f]
            for f in (
                "model_id",
                "premerge_to_reload_max_abs",
                "premerge_to_reload_mean_abs",
            )
        }

        if shared["formal"]:
            check_merge(
                merge, s1_files=s1_files, roots=(path.parent, merge_path.parent)
            )
            shared["s1_source_id"] = merge["s1_source_id"]
            if not s1_files.archive and s1_files.ifeval_protocol is not None:
                expected = ifeval.frozen(s1_files.ifeval_protocol, path.parent)
                shared[ifeval.ID] = out[ifeval.ID] = expected
            ifeval.check_mentions(
                shared.get(ifeval.ID), spec, plan, out["stage2_protocol"]
            )
            source_join(out["stage2_protocol"], shared["s1_source_id"])
            for extra in (spec, plan):
                source_join(extra, shared["s1_source_id"], required=False)
            out["merge"].update(
                {
                    f: merge[f]
                    for f in (
                        "source_id",
                        "merged_to_reload_max_abs",
                        "repeat_max_abs",
                        "diagnostic_only",
                        "s1_source",
                        "s1_source_id",
                        "adapter_sha256",
                    )
                }
            )

    require(
        amended or ("pool_history" not in spec and "math_pool" not in spec),
        "e352 evidence without frozen math_pool",
    )

    def checkpoint(entry, adapter, label, require_kl, stage="S1"):
        require(isinstance(entry, dict), f"{label}: invalid checkpoint")
        if shared["formal"]:
            source_join(entry, shared["s1_source_id"], required=False)
            ifeval.check_mentions(shared.get(ifeval.ID), entry)
        point = {}
        for field, reader in (("evaluation", evaluation), ("kl", forward_kl)):
            if field == "kl" and not require_kl and field not in entry:
                continue
            if not string(entry.get(field)):
                issues.append(f"{label}: missing {field} directory")
                continue
            if adapter == "":
                continue
            try:
                opts = {"stage": stage} if field == "evaluation" else {}
                if (
                    field == "kl"
                    and require_kl
                    and plan
                    and plan["if_cadence"] == "sparse"
                ):
                    opts["sparse"] = entry.get("step", 0) % 48 != 0
                point.update(
                    reader(path.parent / entry[field], adapter, shared, **opts)
                )
            except (KeyError, FileNotFoundError) as exc:
                issues.append(f"{label} {field}: missing {exc}")
            except ValueError as exc:
                raise ValueError(f"{label} {field}: {exc}") from exc
        if adapter and ("adapter", adapter) in shared:
            point["adapter_id"] = shared["adapter", adapter]
        if (
            shared["formal"]
            and "reference" in shared
            and "eval_evidence" in point
            and (not require_kl or "kl_evidence" in point)
        ):
            check_evidence(
                point,
                entry.get("step", 0),
                shared["reference"][0],
                allow_savings=require_kl
                and adapter is not None
                and plan["if_cadence"] == "sparse",
                require_kl=require_kl,
                stage=stage,
            )
        return point

    s1 = spec.get("s1", {})
    require(
        isinstance(s1, dict) and count(s1.get("step", 0), 0), "expected S1 at step zero"
    )
    out["s1"] = checkpoint(s1, None, "S1", True)
    if "model_id" in shared:
        out["s1_id"] = shared["model_id"]
        if plan:
            out["s1"]["model_id"] = shared["model_id"]
    if "reference" in shared:
        out["kl_reference"] = shared["reference"][0]
        out["cache_id"] = shared["reference"][0]["responses_sha256"]
        if shared["formal"] and ("reference_dir" in spec or "holdout_files" in spec):
            require(
                string(spec.get("reference_dir")), "expected local KL reference_dir"
            )
            holdouts = spec.get("holdout_files")
            if "holdout_files" in spec:
                require(
                    isinstance(holdouts, dict)
                    and holdouts.keys() == banks.HOLDOUTS.keys()
                    and all(string(v) for v in holdouts.values()),
                    "invalid KL holdout_files",
                )
                holdouts = {k: path.parent / v for k, v in holdouts.items()}
            banks.verify_archive(
                path.parent / spec["reference_dir"], out["kl_reference"], holdouts
            )
    runs = spec.get("runs", [])
    require(isinstance(runs, list), "expected runs array")
    if not runs:
        issues.append("missing runs")
    for i, raw in enumerate(runs):
        require(isinstance(raw, dict), "invalid run")
        if not string(raw.get("training")):
            issues.append(f"run {i}: missing training directory")
            continue
        directory = (path.parent / raw["training"]).resolve()
        source = directory / "metrics.jsonl"
        require(source.resolve() not in paths, f"run {i}: reused metrics file")
        paths.add(source.resolve())
        try:
            key, config = run_config(directory / "run.json", shared, grid, plan)
        except (KeyError, FileNotFoundError) as exc:
            issues.append(f"run {i}: missing training metadata {exc}")
            if source.is_file():
                out.setdefault("unjoined", []).append(metrics(source))
            else:
                issues.append(f"run {i}: missing metrics file")
            continue
        require(key not in seen, f"duplicate run {key}")
        if amended:
            pool.check_pool(config.get("math_pool"), raw, config)
            require(
                config.get("kind", spec["kind"]) == spec["kind"],
                "e352 run kind mismatch",
            )
        else:
            require("math_pool" not in config, "e352 run with archived protocol")
        seen.add(key)
        if shared["formal"]:
            if s1_files.archive:
                continuity.historical(config)
            else:
                continuity.single_process(directory)
        stage, k, seed = key
        name = run_id(*key)
        arm = {
            f: config[f] for f in ("stage", "k", "seed", "beta", "data_sha256", "batch")
        }
        arm.update(updates=[], evals=[])
        if shared["formal"]:
            source_join(raw, shared["s1_source_id"], required=False)
            ifeval.check_mentions(shared.get(ifeval.ID), raw)
            arm["s1_source_id"] = config["s1_source_id"]
        if amended:
            arm.update(
                math_pool=config["math_pool"],
                run_sha256=sha256((directory / "run.json").read_bytes()).hexdigest(),
            )
        if plan:
            if is_balanced(plan):
                arm.update(
                    reference_model_id=config["reference_model_id"],
                    repeat=config["repeat"],
                )
            if shared["formal"] or is_balanced(plan) or "protocol_id" in config:
                require(
                    "protocol_id" in out
                    and config.get("protocol_id") == out["protocol_id"],
                    "run protocol ID mismatch",
                )
                arm["protocol_id"] = config["protocol_id"]
            arm.update(
                learning_rate=config["learning_rate"], model_id=config["model_id"]
            )
        out["runs"].append(arm)
        for field in ("s1_id", "cache_id"):
            if field in out:
                arm[field] = out[field]
        try:
            terminal, root, started, wall = execution_record(directory, config)
            if plan:
                require(
                    started > plan["frozen_at_ns"], "plan frozen after first attempt"
                )
                arm.update(started_ns=started, wall_seconds=wall)
        except (KeyError, FileNotFoundError) as exc:
            issues.append(f"{name}: missing execution evidence {exc}")
            root = None
        else:
            for field in ("adapter_root", "status"):
                require(
                    field not in raw or raw[field] == terminal[field],
                    f"{name}: manifest contradicts execution {field}",
                )
            require(root not in roots, f"{name}: reused adapter root")
            roots.add(root)
            arm.update(status=terminal["status"], execution=terminal)
        if not source.is_file():
            issues.append(f"{name}: missing metrics file")
        else:
            audit = metrics(source, k, config, e352=amended)
            if amended:
                rows = audit["observations"]
                if rows and all("prompt_ids" in row for row in rows):
                    actual = pool.digest([i for row in rows for i in row["prompt_ids"]])
                    for source_record in (raw, config):
                        require(
                            source_record.get("order_sha256", actual) == actual,
                            "wrong consumed order digest",
                        )
                    arm["order_sha256"] = actual
            if audit["missing_fields"]:
                issues.append(
                    f"{name}: missing training fields {sorted(audit['missing_fields'])}"
                )
            if audit["missing_steps"] and arm.get("status") == "complete":
                issues.append(
                    f"{name}: missing training steps {audit['missing_steps']}"
                )
            arm["training_audit"] = audit
            for row in audit["observations"]:
                update = {"step": row["step"]}
                if "reward_count" in row:
                    update["responses"] = row["reward_count"]
                if "reward_sum" in row:
                    update["reward_sum"] = int(row["reward_sum"])
                if "finite" in row:
                    update["finite"] = row["finite"]
                if "bias_corrected" in row:
                    arm["bias_corrected"] = row["bias_corrected"]
                arm["updates"].append(update)
            if stage == "I2" and "bias_corrected" not in arm:
                issues.append(f"{name}: missing bias correction evidence")
        entries = raw.get("evals", [])
        require(isinstance(entries, list), "expected evals array")
        steps = set()
        for entry in entries:
            step = entry.get("step") if isinstance(entry, dict) else None
            require(
                type(step) is int and step in STEPS[1:] and step not in steps,
                f"{name}: invalid or duplicate checkpoint",
            )
            steps.add(step)
            if root is None:
                continue
            try:
                adapter = checkpoint_adapter(directory, root, step, config, shared)
            except (KeyError, FileNotFoundError) as exc:
                issues.append(f"{name} step {step}: missing checkpoint evidence {exc}")
                continue
            point = checkpoint(
                entry, adapter, f"{name} step {step}", stage == "I1", stage
            )
            arm["evals"].append({"step": step, **point})
        missing = sorted(set(STEPS[1:]) - steps)
        if missing and arm.get("status") == "complete":
            issues.append(f"{name}: missing evaluations {missing}")
    out["missing_arms"] = [run_id(*key) for key in grid if key not in seen]
    if shared["formal"]:
        if s1_files.archive:
            continuity.historical(out)
            out["kind"] = "HISTORICAL"
        else:
            require(
                amended and runs and len(out["runs"]) == len(runs),
                "required e401 training metadata missing",
            )
            require(ifeval.ID in out, "e401 runs require frozen e440 IFEval protocol")
            require(
                "eval_evidence" in out["s1"], "missing S1 evaluation for the e456 gate"
            )
            out["s1_gate"] = gate_result(out["s1"], out["merge"], s1_files)
            require(out["s1_gate"]["passed"], "S1 gain below the 28-prompt gate")
            out["continuity"] = continuity.verify(path, spec, out, s1_files)
    if issues:
        out.update(schema="cascade-e0-partial-1", issues=issues)
    else:
        out["schema"] = (
            pool.EXPORT
            if amended
            else BALANCED
            if is_balanced(plan)
            else CURRENT
            if plan
            else LEGACY
        )
        if plan:
            _read_with_pool(
                out, s1_files=s1_files
            )  # Check sparse brackets and normalized joins.
    return out
