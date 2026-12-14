"""Join an existing primary report to the same verified export, read only."""

import tarfile
import zlib

from pilot06_analysis.common import canonical, match, read
from pilot06_analysis.report import analyze

from .diagnostics import intersections, timing_only, training
from .prefix import recover, stream_hashes, validate_light_copy, light_table
from .transitions import Rejected, contrast, load_panel, part, points, require


# Retired identities from 490542f:pilot06_fresh/__init__.py.
OLD_PLAN = "4c94328ca03efc6ae7a3468e5745eeb7b975455dee34d8bc1f8a029c335f268b"
OLD_SOURCE = "d1513bef5c0988873de9beafb4013e3181a0d7a0615c9926e76502b620dc194a"


def replay(root, primary, synthetic):
    supplied = read(primary)
    require(
        supplied.get("schema") == "pilot06-analysis-v1"
        and supplied.get("synthetic") is synthetic
        and supplied.get("mode") in ("study", "gate"),
        "wrong primary report or mode",
    )
    checked = analyze(root, synthetic=synthetic, gate_only=supplied["mode"] == "gate")
    # The independent cost ledger is neither a scientific input nor a companion output.
    for report in (supplied, checked):
        for run in report["runs"].values():
            run.pop("cost_usd", None)
    require(
        canonical(checked) == canonical(supplied),
        "primary report does not match verified export",
    )
    require("gate" in checked, "base or S1 verification unavailable")
    if checked["mode"] == "gate" or not checked["gate"]["passed"]:
        require(
            not any(
                p
                for tree in ("runs", "eval", "evidence/runs", "evidence/eval")
                for p in (root / tree).glob("I1-*")
            ),
            "unexpected I1 evidence",
        )
    return checked


def new_source(root, plan, primary, comparison):
    """The base is the newly scored panel. The earlier machine is never a panel."""
    require(comparison is not None, "new base comparison required")
    gate = primary["gate"]
    pid = plan["protocol_id"]
    require(pid != OLD_PLAN and gate["s1_source_id"] != OLD_SOURCE, "retired source")
    base = primary["runs"]["base"]["evaluations"][0]
    receipt = read(comparison)
    match(
        receipt, dict(passed=True, protocol_id=pid, traces_sha256=base["traces_sha256"])
    )
    require(
        canonical(receipt["new"]) == canonical(base["correct"])
        and canonical(receipt["n"]) == canonical(base["n"]),
        "wrong new base counts",
    )
    merged = read(root / "merged/merge.json")
    binding = read(root / "evidence/e535-source.json")
    match(
        binding,
        dict(
            amendment="e535c",
            original_protocol_id=OLD_PLAN,
            protocol_id=pid,
            imported_timing_only=False,
            old_formal_work_imported=False,
            s1_source_id=gate["s1_source_id"],
            smoke=plan["smoke"],
            kl_context=8192,
            max_new_tokens=2048,
            weights_sha256=merged["model_sha256"]["model.safetensors"],
        ),
    )
    for name, run in primary["runs"].items():
        for point in run["evaluations"]:
            if point["verified"]:
                path = (
                    root
                    / "evidence/eval"
                    / name
                    / f"{point['step']:03d}"
                    / "panel-device.json"
                )
                require(read(path)["name"] == binding["gpu"], "different panel device")


def checkpoint(root, name, point, scorer):
    step = point["step"]
    panel = load_panel(root / "eval" / name / f"{step:03d}", point, scorer)
    kl = None
    if name != "base":
        kl = {
            domain: {
                field: point["kl"][domain][field]
                for field in (
                    "n_active_tokens",
                    "n_responses",
                    "forward_kl_nats_sum",
                    "forward_kl_nats_per_active_token",
                )
            }
            for domain in ("math", "if")
        }
    return panel, dict(
        step=step,
        correct=point["correct"],
        n=point["n"],
        greedy=panel.measurements,
        kl=kl,
        if_correct=sum(panel.IF.values()),
        math_correct=sum(panel.math.values()),
    )


def arm_reason(root, name, primary):
    """Emit controlled categories only. Absence does not establish the cause."""
    run = primary["runs"].get(name)
    if run is None:
        return "gate_only" if primary["gate"]["passed"] else "gate_failed"
    if run["complete"]:
        return None
    if any(
        i["component"] == name and i["reason"] == "not started in this export"
        for i in primary["issues"]
    ):
        return "not_started_in_export"
    if run.get("training_verified"):
        return "missing_or_unverified_panel"
    term = root / "runs" / name / "terminal.json"
    if term.is_file() and run.get("attempt_id"):
        t = read(term)
        if (
            t.get("protocol_id") == primary["protocol_id"]
            and t.get("attempt_id") == run["attempt_id"]
        ):
            if t.get("status") == "algorithm_outcome":
                return "reported_algorithm_outcome"
            if t.get("returncode") not in (0, None):
                return "reported_training_failure"
            if t.get("status") == "unresolved":
                return "reported_unresolved"
    return "missing_or_unverified_training"


def optional_prefix(root, primary, comparison, full, light, out):
    """Invalid supplemental evidence must not erase verified single-arm data."""
    full_requested = any(x is not None for x in full)
    light_requested = any(x is not None for x in light)
    if not (full_requested or light_requested):
        return None, None
    key = "prefix_check" if full_requested else "light_diagnostic"
    try:
        require(
            not (full_requested and light_requested),
            "full and light modes cannot be combined",
        )
        if full_requested:
            return recover(root, primary, *full), None
        directory, report, archive, anchor = light
        require(all(light), "missing independently pinned light evidence")
        hashes = stream_hashes(archive, anchor)
        validate_light_copy(directory, hashes)
        earlier = replay(directory, report, primary["synthetic"])
        if not primary["synthetic"]:
            new_source(
                directory, read(directory / "protocol.json"), earlier, comparison
            )
        validate_light_copy(directory, hashes)
        table = light_table(root, primary, earlier, hashes)
        out[key] = dict(
            status="diagnostic",
            diagnostic_only=True,
            actual_weights_verified=False,
            reason="light_snapshot_no_weight_bytes",
            pairs=[],
        )
        return None, {p["seed"]: p for p in table["pairs"]}
    except (
        ValueError,
        OSError,
        KeyError,
        TypeError,
        AttributeError,
        ArithmeticError,
        IndexError,
        tarfile.TarError,
        EOFError,
        zlib.error,
        RecursionError,
    ) as exc:
        reason = (
            str(exc)
            if isinstance(exc, Rejected)
            else "missing or malformed prefix evidence"
        )
        out[key] = dict(
            status="rejected",
            reason=reason,
            diagnostic_only=True,
            actual_weights_verified=False,
        )
        return None, None


def build(
    root,
    primary_path,
    *,
    synthetic=False,
    comparison=None,
    prefix_main=None,
    prefix_archive=None,
    prefix_sha256=None,
    light_root=None,
    light_main=None,
    light_archive=None,
    light_sha256=None,
):
    primary = replay(root, primary_path, synthetic)
    plan = read(root / "protocol.json")
    require(plan["protocol_id"] == primary["protocol_id"], "changed protocol")
    if not synthetic:
        new_source(root, plan, primary, comparison)
    scorer = primary["ifeval_protocol_id"]
    runs = primary["runs"]
    gate = primary["gate"]
    out = dict(
        schema="pilot06-companion-v1",
        kind="SYNTHETIC" if synthetic else "OFFLINE",
        status="diagnostic",
        primary_status=primary["status"],
        sources=dict(
            plan="b654fc9:docs/plan/PLAN.md",
            primary="818ef03:pilot06_analysis/report.py + effects.py",
            contracts="490542f:pilot06/workflow.py + pilot06_tier/stage.py",
            identity="protocol.json + evidence/freeze.json + merged/merge.json",
            evaluations="490542f:cascade/evaluate.py -> eval/{cell}/{step}/traces.jsonl + summary.json",
            kl="490542f:pilot06/scoring.py -> eval/{cell}/{step}/kl.json + bank/reference.json",
            training="490542f:cascade/train.py + lag_metrics.py -> runs/{cell}/metrics.jsonl + reward_samples.jsonl",
            timing="490542f:pilot06/training.py -> smoke/{cell}/metrics.jsonl",
        ),
        protocol_id=primary["protocol_id"],
        ifeval_protocol_id=scorer,
        schedule=primary.get("schedule", "full"),
        eval_steps=primary["eval_steps"],
        gate_passed=gate["passed"],
        base_to_s1={
            field: gate[field]
            for field in ("transitions", "gain_count", "n", "sensitivity")
        },
        arms={},
        pairs=[],
        timing_only=timing_only(root, plan),
    )
    refs = {}
    for name, key in (("base", "base_traces_sha256"), ("S1", "s1_traces_sha256")):
        point = runs[name]["evaluations"][0]
        require(point["traces_sha256"] == gate[key], "gate panel mismatch")
        refs[name], out[name] = checkpoint(root, name, point, scorer)
    base, s1 = refs["base"], refs["S1"]
    out["S1"]["training"] = training(root / "runs/S1", 1, 96)
    source = "effects" if "effects" in primary else "partial_effects"
    table = primary.get(source)
    recovered, light = optional_prefix(
        root,
        primary,
        comparison,
        (prefix_main, prefix_archive, prefix_sha256),
        (light_root, light_main, light_archive, light_sha256),
        out,
    )
    out["weight_evidence"] = "primary_inventory_only"
    if recovered:
        table = recovered
        source = (
            "verified_prior_partial_effects"
            if prefix_main
            else "reconstructed_frozen_effects"
        )
        out["weight_evidence"] = (
            "prefix_full_stream" if not synthetic else "SYNTHETIC_prefix_stream"
        )
    published = {}
    if table:
        require(
            table["if_ids"] == list(s1.IF) and table["math_ids"] == list(s1.math),
            "primary ID order mismatch",
        )
        published = {p["seed"]: p for p in table["pairs"]}
    for issue in primary["issues"]:
        require(
            issue["component"].split("/")[0] in primary["execution_order"]
            and issue["reason"] != "gap before started cell"
            and not issue["reason"].startswith("unplanned"),
            "unplanned cell, gap or different prompt order",
        )
    orders = {}
    for seed in primary["seeds"]:
        arms, endpoints = {}, {}
        for k in (4, 1):
            name = f"I1-k{k}-s{seed}"
            run = runs.get(name, {})
            reason = arm_reason(root, name, primary)
            entry = out["arms"][name] = dict(
                seed=seed,
                k=k,
                reason=reason,
                diagnostic_only=seed not in published or bool(recovered),
                endpoint=None,
                training=None,
                checkpoints={},
            )
            if run.get("training_verified"):
                entry["training"] = training(
                    root / "runs" / name, k, 144, orders=orders
                )
            verified = {
                p["step"]: p for p in run.get("evaluations", []) if p["verified"]
            }
            for step in primary["eval_steps"][1:]:
                label = f"{step:03d}"
                entry["checkpoints"][label] = None
                if step in verified:
                    p, summary = checkpoint(root, name, verified[step], scorer)
                    entry["checkpoints"][label] = summary
                    if step == 144 and reason is None:
                        endpoints[k] = p
                        row = part(base, s1, p)
                        totals = verified[step]["correct"]
                        require(
                            row["if_loss"]
                            == points(out["S1"]["if_correct"] - totals["ifeval"], 541)
                            and row["math_gain"]
                            == points(
                                totals["math500"] - out["S1"]["math_correct"], 500
                            ),
                            "arm net conflicts with verified totals",
                        )
                        entry["endpoint"] = arms[k] = row
        pair = dict(
            seed=seed,
            diagnostic_only=seed not in published or bool(recovered),
            contrast=None,
            basis=None,
            reason="half_pair" if arms else "no_complete_arms",
        )
        if len(arms) == 2:
            require(
                seed in published or primary["status"] == "diagnostic",
                "missing published pair",
            )
            if seed in published:
                pair.update(
                    contrast=contrast(arms, endpoints, base, s1, published[seed]),
                    primary_if_difference_sensitivity_counts=published[seed][
                        "if_difference_sensitivity"
                    ],
                    basis=source,
                    reason=None,
                )
            else:
                pair["reason"] = "suppressed_by_primary_no_verified_prefix"
                if light and seed in light:
                    out["light_diagnostic"]["pairs"].append(
                        dict(
                            seed=seed,
                            diagnostic_only=True,
                            contrast=contrast(arms, endpoints, base, s1, light[seed]),
                        )
                    )
        else:
            require(seed not in published, "published incomplete pair")
        out["pairs"].append(pair)
    out["logged_cross_seed_overlap"] = intersections(orders, primary["seeds"])
    if len(published) == len(primary["seeds"]) and primary["status"] == "complete":
        out["status"] = "complete"
    if out["status"] == "complete" and "prefix_check" in out:
        out["status"] = "rejected"
    return out
