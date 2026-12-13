"""Offline P1 decisions and fail-closed validation of a frozen Stage-2 protocol.

No scheduler, optimizer, model download or sweep entry points live here.
"""
import json
import os
import re
from time import time_ns
from decimal import Decimal, ROUND_FLOOR

from cascade.provenance import content_id, model_fingerprint, require_stage1
from cascade.math_pool import check_pool, descriptor

STAGE2 = ("P1", "I1", "I2", "R")
CUTS = ("R", "endpoints_5_to_4", "I2_second_pair", "k2", "B0_sampled")
INITIAL_LR = 1e-5
BALANCED = {"design": "balanced", "cut_level": 0, "i1_seeds": [1, 2, 3, 4, 5],
            "i1_seeds_per_k": 5, "i1_counts": [5, 5, 5, 5], "i2_count": 2, "r_count": 2}


def check(valid, reason):
    if not valid:
        raise ValueError(reason)


def p1_gate(runs, lr, budget_ok):
    """Summarize the four predeclared P1 cells. No settings are changed."""
    check(lr in (5e-6, INITIAL_LR, 2e-5), "Unexpected shared LR")
    check(all(type(r["seed"]) is int and type(r["k"]) is int for r in runs), "Noninteger P1 cell")
    cells = {(r["k"], r["seed"]): r for r in runs}
    check(len(cells) == len(runs) == 4 and
          set(cells) == {(k, s) for k in (1, 8) for s in (101, 102)}, "Require four unique P1 cells")
    check(all(r["lr"] == lr and r["step"] == 48 for r in runs), "Inconsistent LR or P1 endpoint")
    if any(r["k"] == 8 and r["collapse"] is True for r in runs):
        return {"action": "pause_rerun_all", "proposed_lr": 5e-6} if lr == INITIAL_LR else {"action": "pause"}
    if not all(r["complete"] is True and r["collapse"] is False for r in runs):
        return {"action": "pause"}
    gains = {k: sum(Decimal(str(cells[k, s]["gain_pp"])) for s in (101, 102)) / 2 for k in (1, 8)}
    check(all(g.is_finite() and -100 <= g <= 100 for g in gains.values()), "Invalid gain")
    if max(gains.values()) < 3 and lr == INITIAL_LR and all(
            r["healthy_entropy"] is True and r["healthy_ratios"] is True for r in runs):
        return {"action": "pause_rerun_all", "proposed_lr": 2e-5}
    if min(gains.values()) < 3 or budget_ok is not True:
        return {"action": "pause"}
    bound = min(gains.values()).quantize(Decimal(".1"), rounding=ROUND_FLOOR)
    return {"action": "eligible_for_review", "G_P1": float(bound),
            "grid_pp": [float(bound * i / 5) for i in range(1, 6)]}


def check_balanced(p):
    if "math_pool" in p:
        check_pool(p)
    # Compare canonical JSON to distinguish booleans and floats from integer counts.
    check(content_id({key: p.get(key) for key in BALANCED}) == content_id(BALANCED),
          "Require the full five-seed balanced design")
    check("protocol_id" not in p and p.get("if_cadence") in ("full", "sparse")
          and type(p.get("frozen_at_ns")) is int and 0 < p["frozen_at_ns"] <= time_ns(),
          "Invalid protocol identity, cadence or freeze timestamp")
    check(re.fullmatch("[0-9a-f]{64}", p["stage1_id"]) and type(p["batch"]) is int
          and p["batch"] in (8, 16) and p["budget_ok"] is True, "Invalid stage 1, batch or budget")
    check(all(type(r["gain_pp"]) in (int, float) and -100 <= r["gain_pp"] <= 100
              and type(r["step"]) is int for r in p["p1"]), "Invalid P1 row")
    if p["shared_lr"] != INITIAL_LR:
        check(p1_gate(p["initial_p1"], INITIAL_LR, True).get("proposed_lr") == p["shared_lr"],
              "Unapproved P1 shared LR")
    gate = p1_gate(p["p1"], p["shared_lr"], p["budget_ok"])
    check(gate["action"] == "eligible_for_review" and gate["grid_pp"] == p["grid_pp"],
          "Failed P1 or inconsistent grid")


def freeze_pilot(path, *, phase, stage1_id, stage1_model, evaluation_plan,
                 shared_lr=INITIAL_LR, initial_p1=None):
    """Independent pre-run configuration. No future pilot result or gain grid."""
    from cascade.continuity import DEFINITION, publish
    check(phase in ("G0", "P1") and evaluation_plan, "Pilot phase and evaluation plan required")
    require_stage1(stage1_model, stage1_id, step=0)
    p = dict(phase=phase, stage1_id=stage1_id, s1_source_id=os.environ["CASCADE_S1_SOURCE_ID"],
             batch=8, shared_lr=shared_lr, cut_level=0, math_pool=descriptor(), continuity="e401",
             evaluation_plan=evaluation_plan, training_definition=DEFINITION, frozen_at_ns=time_ns())
    if shared_lr != INITIAL_LR:
        check(phase == "P1" and p1_gate(initial_p1, INITIAL_LR, True).get("proposed_lr") == shared_lr,
              "Changed pilot learning rate")
        p["initial_p1"] = initial_p1
    return publish(path, p)


def freeze_balanced(path, *, stage1_id, batch, shared_lr, budget_ok, p1, if_cadence,
                    initial_p1=None, synthetic=False, stage1_model=None, training_definition=None,
                    evaluation_plan=None):
    """Write once after G1. Keep the ID external so every protocol field is hashed."""
    gate = p1_gate(p1, shared_lr, budget_ok)
    check(gate["action"] == "eligible_for_review", "Cannot freeze before G1")
    p = dict(BALANCED, stage1_id=stage1_id, batch=batch, shared_lr=shared_lr, budget_ok=budget_ok,
             p1=p1, grid_pp=gate["grid_pp"], if_cadence=if_cadence, math_pool=descriptor())
    if initial_p1 is not None:
        p["initial_p1"] = initial_p1
    if synthetic:
        p["kind"] = "SYNTHETIC"
    else:
        require_stage1(stage1_model, stage1_id, step=0)
        p["s1_source_id"] = os.environ["CASCADE_S1_SOURCE_ID"]
        from cascade.pilot_evidence import verify
        p["p1_evidence"] = verify(stage1_id, p["s1_source_id"], shared_lr, p1)
        if training_definition is None:
            from cascade.continuity import DEFINITION
            training_definition = DEFINITION
        if evaluation_plan is None:
            evaluation_plan = dict(contract="launch-contract", math_cadence=16, if_cadence=if_cadence)
        check(training_definition and evaluation_plan, "Freeze training and evaluation plans")
        p.update(continuity="e401", training_definition=training_definition, evaluation_plan=evaluation_plan)
    p["frozen_at_ns"] = time_ns()
    check_balanced(p)
    payload = json.dumps(p, sort_keys=True, separators=(",", ":"), allow_nan=False)
    with path.open("xb") as out:
        out.write(payload.encode())
    return content_id(p)


def design(protocol):
    """Only G0/S1 capacity evidence may reduce the number of pairs."""
    cut = protocol["cut_level"]
    check(type(cut) is int and 0 <= cut <= len(CUTS), "Invalid cut level")
    if protocol.get("design") == "balanced" or "i1_seeds_per_k" in protocol or "i1_seeds" in protocol:
        check_balanced(protocol)
        return {"I1": {k: 5 for k in (1, 2, 4, 8)}, "I2": {8: 2}, "R": {8: 2}, "P1": {1: 2, 8: 2}}
    if cut >= 2:
        check(protocol.get("five_pairs_miss_dec18") is True and protocol.get("capacity_evidence"),
              "Require measured timing and concurrency before dropping the fifth pair")
    endpoints = 4 if cut >= 2 else 5
    return {"I1": {1: endpoints, 2: 0 if cut >= 4 else 3, 4: 3, 8: endpoints},
            "I2": {8: 1 if cut >= 3 else 2}, "R": {8: 0 if cut else 2}, "P1": {1: 2, 8: 2}}


def validate_stage2(args, fingerprint=None):
    """Validate the research freeze before CUDA initialization."""
    check(not getattr(args, "resume", False) and os.getenv("RESUME", "0") == "0", "Cannot resume Stage 2")
    check(args.stage in STAGE2, "Not a Stage-2 run")
    if fingerprint is None:
        fingerprint = model_fingerprint(args.model)
    require_stage1(args.model, args.stage1_id, fingerprint=fingerprint)
    check(args.protocol and args.protocol_id, "Require an independently frozen protocol and ID")
    p = json.loads(args.protocol.read_text(encoding="utf-8"))
    check(p.get("kind", "EXPERIMENT") == "EXPERIMENT", "Synthetic protocol cannot train")
    check(p.get("s1_source_id") == os.environ["CASCADE_S1_SOURCE_ID"], "Protocol S1 source mismatch")
    if p.get("design") == "balanced":
        check(args.stage != "P1" and type(p.get("frozen_at_ns")) is int and p["frozen_at_ns"] < time_ns(),
              "Only downstream runs may use an earlier balanced freeze")
    check(type(args.k) is int and type(args.seed) is int, "Noninteger training cell")
    check(content_id(p) == args.protocol_id and p["stage1_id"] == args.stage1_id, "Protocol ID mismatch")
    check(p["batch"] == args.batch and args.batch in (8, 16), "Stage-2 b must be frozen at 8 or 16")
    check(args.learning_rate == p["shared_lr"], "One common learning rate required")
    if p["shared_lr"] != INITIAL_LR:
        decision = p1_gate(p["initial_p1"], INITIAL_LR, True)
        check(decision.get("proposed_lr") == p["shared_lr"], "Unapproved P1 shared LR")
    if args.stage != "P1":
        if p.get("continuity") == "e401":
            from cascade.pilot_evidence import bound
            bound(p)
        decision = p1_gate(p["p1"], p["shared_lr"], p["budget_ok"])
        check(decision["action"] == "eligible_for_review" and decision["grid_pp"] == p["grid_pp"],
              "G1 failed or gain grid differs from frozen P1 evidence")
    limit = design(p)[args.stage].get(args.k, 0)
    first = 101 if args.stage == "P1" else 1
    check(first <= args.seed < first + limit, "Cell outside approved run matrix")
    check(args.domain == "math" and args.steps == (48 if args.stage == "P1" else 144)
          and args.save_steps == 8 and args.length == 2048 and not args.full
          and args.repeat == (args.stage == "R") and args.beta == (.05 if args.stage == "I2" else 0),
          "Stage-2 protocol settings mismatch")
    return p
