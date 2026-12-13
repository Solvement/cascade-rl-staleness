"""Pre-outcome I1/I2/R schedules and frozen P1 levels. Never infer design from data."""

from decimal import Decimal
from hashlib import sha256
import json
import math
from time import time_ns

from .inputs import require, sha
from .pool import check_pool
from .prediction import KS, SEEDS, BALANCED_SEEDS

CORE = [("I1", k, s) for k in KS for s in SEEDS]
GRID = CORE + [("I2", 8, s) for s in (1, 2)]
LEGACY = "cascade-v2.1-1"
CURRENT = "cascade-v2.2-1"
BALANCED = "cascade-balanced-1"
BALANCED_REPORT = "cascade-report-balanced-1"
COUNTS = {
    "balanced": [5, 5, 5, 5],
    "standard": [5, 3, 3, 5],
    "capacity": [4, 3, 3, 4],
    "final_cut": [4, 0, 3, 4],
}


def is_balanced(plan):
    return isinstance(plan, dict) and plan.get("design") == "balanced"


def balanced_matrix(data, *, protocol=False):
    """Check the declared matrix independently of observed runs and the digest."""
    return (
        is_balanced(data)
        and data.get("i1_counts") == COUNTS["balanced"]
        and all(type(n) is int for n in data["i1_counts"])
        and data.get("i1_seeds") == list(BALANCED_SEEDS)
        and all(type(s) is int for s in data["i1_seeds"])
        and all(
            type(data.get(f)) is int and data[f] == 2 for f in ("i2_count", "r_count")
        )
        and all(
            (not protocol and field not in data)
            or (type(data.get(field)) is int and data[field] == expected)
            for field, expected in (
                ("cut_level", 0),
                ("i1_seeds_per_k", len(BALANCED_SEEDS)),
            )
        )
    )


def archived_matrix(data):
    return (
        isinstance(data, dict)
        and not is_balanced(data)
        and "i1_seeds" not in data
        and "i1_seeds_per_k" not in data
    )


def core_keys(plan):
    """Never reduce the H2 set to the rows present in an input."""
    seeds = BALANCED_SEEDS if is_balanced(plan) else SEEDS
    return [("I1", k, s) for k in KS for s in seeds]


def levels_from_p1(means):
    require(
        isinstance(means, dict)
        and set(means) == {"1", "8"}
        and all(type(v) in (int, float) and 3 <= v <= 100 for v in means.values()),
        "expected both P1 step-48 means >= 3 pp",
    )
    tenths = int(Decimal(str(min(means.values()))) * 10)
    return [tenths * i / 50 for i in range(1, 6)]


def schedule(plan):
    require(isinstance(plan, dict), "explicit frozen plan required")
    mode = plan.get("design")
    counts = plan.get("i1_counts")
    n = plan.get("i2_count")
    require(
        isinstance(mode, str)
        and mode in COUNTS
        and counts == COUNTS[mode]
        and all(type(v) is int for v in counts)
        and type(n) is int
        and n in (1, 2)
        and (mode != "final_cut" or n == 1),
        "invalid planned grid",
    )
    if is_balanced(plan):
        require(
            balanced_matrix(plan),
            "balanced design requires five common seeds and two pairs each for R and I2",
        )
    else:
        require(
            archived_matrix(plan) and "r_count" not in plan,
            "balanced grid fields on archived plan",
        )
    require(
        plan.get("learning_rate") in (1e-5, 5e-6, 2e-5)
        and type(plan.get("batch")) is int
        and plan["batch"] in (8, 16)
        and plan.get("if_cadence") in ("full", "sparse"),
        "invalid frozen LR, batch or cadence",
    )
    require(
        type(plan.get("frozen_at_ns")) is int
        and plan["frozen_at_ns"] > 0
        and sha(plan.get("s1_gate_model_id")),
        "missing freeze time or S1 gate ID",
    )
    require(
        plan.get("gain_levels_pp") == levels_from_p1(plan.get("p1_step48_means_pp"))
        and all(type(g) in (int, float) for g in plan["gain_levels_pp"]),
        "gain levels differ from frozen P1 grid",
    )
    grid = [
        ("I1", k, s)
        for k, size in zip(KS, counts, strict=True)
        for s in range(1, size + 1)
    ] + [("I2", 8, s) for s in range(1, n + 1)]
    if is_balanced(plan):
        grid.extend(("R", 8, s) for s in (1, 2))
    return grid


def validate_merge(merge, model):
    require(
        isinstance(merge, dict) and merge.get("model_id") == model and sha(model),
        "reloaded merged model ID mismatch",
    )
    maximum, avg = (
        merge.get("premerge_to_reload_" + field + "_abs") for field in ("max", "mean")
    )
    require(
        all(type(x) in (int, float) and math.isfinite(x) for x in (maximum, avg))
        and 0 <= avg <= maximum,
        "invalid premerge-to-reload drift",
    )


def validate_config(plan, raw):
    require(
        raw.get("learning_rate") == plan["learning_rate"]
        and type(raw.get("batch")) is int
        and raw["batch"] == plan["batch"],
        "changed frozen learning rate or batch",
    )
    require(
        raw.get("model_id") == plan["s1_gate_model_id"],
        "stage-2 start model ID mismatch",
    )
    if is_balanced(plan):
        require(
            raw.get("reference_model_id") == plan["s1_gate_model_id"]
            and raw.get("repeat") is (raw.get("stage") == "R"),
            "incorrect frozen reference or repetition mode",
        )
    if "stage1_id" in raw:
        require(raw["stage1_id"] == plan["s1_gate_model_id"], "stage1_id mismatch")


def validate_protocol(plan, p, digest, *, kind=None):
    """Check the independent producer decision and cell counts against the declared plan."""
    require(
        isinstance(p, dict)
        and "protocol_id" not in p
        and sha(digest)
        and sha256(
            json.dumps(p, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        == digest,
        "frozen protocol hash mismatch",
    )
    if "kind" in p:
        require(
            p["kind"] in ("SYNTHETIC", "EXPERIMENT")
            and (kind is None or p["kind"] == kind),
            "protocol kind differs from export",
        )
    if kind == "EXPERIMENT":
        require(sha(p.get("s1_source_id")), "missing frozen protocol S1 source ID")
    if "math_pool" in p or "math_pool" in plan:
        require(is_balanced(plan), "math_pool requires the balanced design")
        check_pool(p.get("math_pool"), plan, p)
    cut = p.get("cut_level")
    require(
        type(cut) is int
        and 0 <= cut <= 5
        and (
            cut < 2
            or (p.get("five_pairs_miss_dec18") is True and p.get("capacity_evidence"))
        ),
        "missing G0 cut evidence",
    )
    if is_balanced(plan):
        require(
            balanced_matrix(plan)
            and balanced_matrix(p, protocol=True)
            and type(p.get("frozen_at_ns")) is int
            and type(plan.get("frozen_at_ns")) is int
            and 0 < p["frozen_at_ns"] == plan["frozen_at_ns"] <= time_ns()
            and p.get("if_cadence") == plan["if_cadence"]
            and p["if_cadence"] in ("full", "sparse"),
            "expected balanced producer freeze without cuts",
        )
        design = "balanced"
    else:
        design = "standard" if cut < 2 else "capacity" if cut < 4 else "final_cut"
        require(
            archived_matrix(p)
            and ("design" not in p or p["design"] == design)
            and ("i1_counts" not in p or p["i1_counts"] == plan["i1_counts"]),
            "conflicting producer protocol on archived schedule",
        )
    require(
        plan["design"] == design
        and plan["i2_count"] == (2 if cut < 3 else 1)
        and p.get("stage1_id") == plan["s1_gate_model_id"]
        and type(p.get("batch")) is int
        and p["batch"] == plan["batch"]
        and p.get("shared_lr") == plan["learning_rate"]
        and p.get("budget_ok") is True
        and p.get("grid_pp") == plan["gain_levels_pp"]
        and all(type(g) in (int, float) for g in p["grid_pp"]),
        "protocol differs from frozen plan",
    )
    if "if_cadence" in p:
        require(p["if_cadence"] == plan["if_cadence"], "protocol cadence mismatch")
    pilot = p.get("p1")
    require(
        isinstance(pilot, list)
        and len(pilot) == 4
        and all(
            isinstance(r, dict)
            and type(r.get("k")) is int
            and type(r.get("seed")) is int
            and r.get("k") in (1, 8)
            and r.get("seed") in (101, 102)
            and type(r.get("step")) is int
            and r["step"] == 48
            and r.get("complete") is True
            and r.get("collapse") is False
            and r.get("lr") == plan["learning_rate"]
            and type(r.get("gain_pp")) in (int, float)
            and -100 <= r["gain_pp"] <= 100
            for r in pilot
        ),
        "invalid P1 evidence",
    )
    require(len({(r["k"], r["seed"]) for r in pilot}) == 4, "duplicate P1 cell")
    for k in (1, 8):
        avg = sum(Decimal(str(r["gain_pp"])) for r in pilot if r["k"] == k) / 2
        require(
            avg == Decimal(str(plan["p1_step48_means_pp"][str(k)])),
            "P1 arm mean mismatch",
        )
