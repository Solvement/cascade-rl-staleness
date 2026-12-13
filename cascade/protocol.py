"""Offline P1 decisions and fail-closed validation of a frozen Stage-2 protocol.

No scheduler, optimizer, model download or sweep entry points live here.
"""
import json
from decimal import Decimal, ROUND_FLOOR

from cascade.provenance import content_id, model_fingerprint, require_stage1

STAGE2 = ("P1", "I1", "I2", "R")
CUTS = ("R", "endpoints_5_to_4", "I2_second_pair", "k2", "B0_sampled")
INITIAL_LR = 1e-5


def check(valid, reason):
    if not valid:
        raise ValueError(reason)


def p1_gate(runs, lr, budget_ok):
    """Summarize the four predeclared P1 cells. No settings are changed."""
    check(lr in (5e-6, INITIAL_LR, 2e-5), "Unexpected shared LR")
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


def design(protocol):
    """Only G0/S1 capacity evidence may reduce the number of pairs."""
    cut = protocol["cut_level"]
    check(type(cut) is int and 0 <= cut <= len(CUTS), "Invalid cut level")
    if cut >= 2:
        check(protocol.get("five_pairs_miss_dec18") is True and protocol.get("capacity_evidence"),
              "Require measured timing and concurrency before dropping the fifth pair")
    endpoints = 4 if cut >= 2 else 5
    return {"I1": {1: endpoints, 2: 0 if cut >= 4 else 3, 4: 3, 8: endpoints},
            "I2": {8: 1 if cut >= 3 else 2}, "R": {8: 0 if cut else 2}, "P1": {1: 2, 8: 2}}


def validate_stage2(args, fingerprint=None):
    """Called before CUDA initialization and again on every resume."""
    check(args.stage in STAGE2, "Not a Stage-2 run")
    if fingerprint is None:
        fingerprint = model_fingerprint(args.model)
    require_stage1(args.model, args.stage1_id, fingerprint=fingerprint)
    check(args.protocol and args.protocol_id, "Require an independently frozen protocol and ID")
    p = json.loads(args.protocol.read_text(encoding="utf-8"))
    check(content_id(p) == args.protocol_id and p["stage1_id"] == args.stage1_id, "Protocol ID mismatch")
    check(p["batch"] == args.batch and args.batch in (8, 16), "Stage-2 b must be frozen at 8 or 16")
    check(args.learning_rate == p["shared_lr"], "One common learning rate required")
    if p["shared_lr"] != INITIAL_LR:
        decision = p1_gate(p["initial_p1"], INITIAL_LR, True)
        check(decision.get("proposed_lr") == p["shared_lr"], "Unapproved P1 shared LR")
    if args.stage != "P1":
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
