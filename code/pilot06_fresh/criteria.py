"""Exact precommitted e533b/c/d/e criteria. No GPU or account access."""

import hashlib
import json
from math import isfinite
from . import OLD_COUNTS, OLD_PLAN

SIZES = dict(ifeval=541, math500=500, ifbench=300, gsm8k=1319, mmlu_redux=300)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def identity(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def verify_refreeze(old, new):
    def payload(plan):
        result = dict(plan)
        check(result.pop("protocol_id") == identity(result), "protocol digest mismatch")
        check(type(result["frozen_at_ns"]) is int, "invalid timestamp")
        result.pop("frozen_at_ns")
        return identity(result)

    check(
        old["protocol_id"] == OLD_PLAN
        and payload(old) == payload(new)
        and new["frozen_at_ns"] > old["frozen_at_ns"]
        and new["protocol_id"] != OLD_PLAN,
        "only a later time and a new digest are permitted",
    )


def compare(counts):
    check(
        counts.keys() == SIZES.keys()
        and all(
            type(counts[name]) is int and 0 <= counts[name] <= n
            for name, n in SIZES.items()
        ),
        "invalid counts",
    )
    delta = {name: counts[name] - old for name, old in OLD_COUNTS.items()}
    other = sum(d for name, d in delta.items() if name != "ifeval")
    caps = {name: max(2, (5 * n + 540) // 541) for name, n in SIZES.items()}
    return dict(
        old=OLD_COUNTS,
        new=counts,
        n=SIZES,
        signed_delta=delta,
        caps=caps,
        other_four_delta=other,
        passed=abs(other) * 541 <= 5 * 2419
        and all(abs(d) <= caps[name] for name, d in delta.items()),
    )


def adjust(est, first, elapsed):
    check(
        len(first) == 8
        and all(type(v) in (int, float) and isfinite(v) and v > 0 for v in first),
        "eight finite step times required",
    )
    mean = sum(first) / 8
    # Scale the training components only. No filtering or splice of the S1 run.
    scale = mean / 39.65 if mean > 39.65 * 1.25 else 1.0
    return (
        est.update(s1=elapsed, i1_k1=scale * est.i1_k1, i1_k4=scale * est.i1_k4),
        mean,
        scale,
    )
