"""Offline replay of the last A40 measurements or the five base-panel tables.

Only public JSON is consumed. No scoring, model loading or resource operations.
"""

import argparse
import json
import math
from pathlib import Path
import statistics
import sys


PROBES = ("S1", "I1-k1-s1", "I1-k4-s1")
# Public table label, number of prompts, reference passes, in frozen order.
TASKS = {
    "ifeval": ("IFEval (strict prompt)", 541, 316),
    "math500": ("MATH-500", 500, 271),
    "ifbench": ("IFBench", 300, 52),
    "gsm8k": ("GSM8K", 1319, 137),
    "mmlu_redux": ("MMLU-Redux (invalid: format mismatch)", 300, 0),
}
PLANS = (("3", 3, 8), ("2", 2, 8), ("sparse_2", 2, 1))
SELECT, LIMIT = 17.50, 19.50
EXPORT, BIND = 300, 90


def check(condition):
    if not condition:
        raise ValueError("inconsistent public measurements")


def fields(obj, expected):
    check(type(obj) is dict and obj.keys() == set(expected))


def integer(x, low=0, high=None):
    check(type(x) is int and low <= x and (high is None or x <= high))
    return x


def number(x, *, positive=False):
    check(type(x) in (int, float) and math.isfinite(x) and (x > 0 if positive else x >= 0))
    return x


def same(x, y):
    check(math.isclose(number(x), number(y), abs_tol=1e-9, rel_tol=0))


def unique(pairs):
    obj = dict(pairs)
    check(len(obj) == len(pairs))
    return obj


def invalid(_):
    raise ValueError("invalid JSON number")


def load(raw):
    return json.loads(raw, object_pairs_hook=unique, parse_constant=invalid)


def rate(count, n):
    return dict(count=count, n=n, fraction=count / n)


def probe(t, updates):
    series = (
        "step_elapsed_seconds",
        "peak_memory_bytes",
        "active_groups",
        "active_tokens",
        "clip_upper_count",
        "clip_lower_count",
        "clip_count",
        "ratio_upper_count",
        "ratio_lower_count",
        "is_cap_count",
        "is_capped_fraction",
        "length_truncated",
    )
    fields(t, (*series, "terminal_s", "observed_s"))
    for name in series:
        check(type(t[name]) is list and len(t[name]) == 8)
    for i in range(8):
        mixed = integer(t["active_groups"][i], 0, 8)
        truncated = integer(t["length_truncated"][i], 0, 64)
        integer(t["peak_memory_bytes"][i], 1)
        # All 64 completions are nonempty. A length stop consumes all 2048.
        n = integer(t["active_tokens"][i], 2048 * truncated + (64 - truncated), 64 * 2048)
        upper = integer(t["ratio_upper_count"][i], 0, n)
        lower = integer(t["ratio_lower_count"][i], 0, n - upper)
        up = integer(t["clip_upper_count"][i], 0, upper)
        down = integer(t["clip_lower_count"][i], 0, lower)
        check(integer(t["clip_count"][i]) == up + down)
        # With binary rewards, uniform groups give every token zero advantage.
        check(mixed > 0 or up + down == 0)
        cap = integer(t["is_cap_count"][i], 0, n)
        strict = number(t["is_capped_fraction"][i])
        check(strict <= 1 and strict <= cap / n + 1e-7)
    times = [number(x, positive=True) for x in t["step_elapsed_seconds"]]
    mean = statistics.mean(times)
    elapsed = max(number(t[k], positive=True) for k in ("observed_s", "terminal_s"))
    tokens = sum(t["active_tokens"])
    return dict(
        step_elapsed_seconds=times,
        mean_step_s=mean,
        median_step_s=statistics.median(times),
        peak_allocated_gib=max(t["peak_memory_bytes"]) / 2**30,
        mixed_groups=rate(sum(t["active_groups"]), 64),
        steps_with_mixed=rate(sum(x > 0 for x in t["active_groups"]), 8),
        directional_clip=rate(sum(t["clip_count"]), tokens),
        clip_upper_count=sum(t["clip_upper_count"]),
        clip_lower_count=sum(t["clip_lower_count"]),
        ratio_outside=rate(sum(t["ratio_upper_count"]) + sum(t["ratio_lower_count"]), tokens),
        length_truncated=rate(sum(t["length_truncated"]), 512),
        is_cap=rate(sum(t["is_cap_count"]), tokens),
        is_capped_fraction=sum(n * f for n, f in zip(t["active_tokens"], t["is_capped_fraction"]))
        / tokens,
        projected_training_s=updates * mean + max(0, elapsed - 8 * mean),
    )


def evaluation(e):
    # Each cost comes from 16 timed items. Only the core tasks recur at midpoints.
    loads = ("eval_load_seconds", "bank_load_seconds", "kl_load_seconds")
    fields(e, (*loads, "total_seconds", "observed_s", "sample_n", "tasks", "bank", "kl"))
    check(integer(e["sample_n"]) == 16)
    measured = sum(number(e[k]) for k in loads)
    for family in ("tasks", "bank", "kl"):
        fields(e[family], TASKS if family == "tasks" else ("math", "if"))
        measured += sum(number(s, positive=True) for s in e[family].values())
    elapsed = max(number(e[k], positive=True) for k in ("total_seconds", "observed_s"))
    extra = max(0, elapsed - measured)
    setup = extra + e["eval_load_seconds"]
    times = {k: e["tasks"][k] * size / 16 for k, (_, size, _) in TASKS.items()}
    return dict(
        full=setup + sum(times.values()),
        middle=setup + times["ifeval"] + times["math500"],
        bank=extra + e["bank_load_seconds"] + 64 * sum(e["bank"].values()),
        kl=e["kl_load_seconds"] + 64 * sum(e["kl"].values()),
    )


def choose(costs):
    return next((key for key, _, _ in PLANS if costs[key] <= SELECT), None)


def admission(spent, hourly, predicted_s, close_s):
    """One prospective action. The close reserve is charged once, outside 1.25."""
    total = (
        number(spent)
        + number(hourly, positive=True)
        * (1.25 * number(predicted_s, positive=True) + number(close_s, positive=True))
        / 3600
    )
    return dict(buffered_usd=total, allowed=spent < LIMIT and total <= LIMIT)


def timing(data):
    fields(
        data,
        (
            "schema",
            "kind",
            "training",
            "evaluation",
            "meter",
            "selection",
            "base_admission",
            "recorded",
        ),
    )
    check(data["schema"] == "final-a40-timing-v1" and data["kind"] == "TIMING")
    fields(data["training"], PROBES)
    rows = {k: probe(data["training"][k], 96 if k == "S1" else 144) for k in PROBES}
    ev = evaluation(data["evaluation"])
    meter, design = data["meter"], data["selection"]
    fields(
        meter,
        ("gpu_usd_h", "total_disk_gb", "disk_usd_gb_month", "prior_usd", "extra_usd"),
    )
    fields(
        design,
        (
            "hour_boundary_usd",
            "selection_usd",
            "transfer_s",
            "hourly_with_disk_usd",
            "already_counted_usd",
            "projected_usd",
            "selected",
        ),
    )
    fields(design["projected_usd"], (key for key, _, _ in PLANS))
    same(design["selection_usd"], SELECT)
    history = number(meter["prior_usd"]) + number(meter["extra_usd"])
    hourly = number(meter["gpu_usd_h"], positive=True) + (
        integer(meter["total_disk_gb"], 1) * number(meter["disk_usd_gb_month"], positive=True) / 672
    )
    same(hourly, design["hourly_with_disk_usd"])
    # Both entries use the same meter. Check internal consistency only.
    same(history + hourly, design["hour_boundary_usd"])
    counted = number(design["already_counted_usd"])
    first_s = (counted - history) * 3600 / hourly
    check(first_s >= 3600 - 1e-6)
    transfer = number(design["transfer_s"], positive=True)
    math_s = sum(rows[name]["projected_training_s"] for name in PROBES[1:])
    plans = {}
    for key, pairs, mid in PLANS:
        arms = 2 * pairs
        parts = dict(
            s1=rows["S1"]["projected_training_s"],
            merge=240,
            probe=400,
            i1=math_s * pairs,
            bank=ev["bank"],
            five_task=(2 + arms) * ev["full"],
            two_task=mid * arms * ev["middle"],
            kl=(1 + arms * (mid + 1)) * ev["kl"],
            exports=(1 + arms) * EXPORT,
            close=max(9000, transfer * (15 + 36 * pairs) / 3 * 1.1),
        )
        remaining = sum(parts.values())
        # The selection includes a separate baseline transfer and binding.
        hours = (first_s + remaining + EXPORT + BIND) / 3600
        usd = history + hourly * hours
        same(usd, design["projected_usd"][key])
        plans[key] = dict(
            components_s=dict(parts, base_export=EXPORT, bind=BIND),
            remaining_s_before_extras=remaining,
            hours=hours,
            usd=usd,
        )
    choice = choose({k: v["usd"] for k, v in plans.items()})
    check(choice == design["selected"] == "sparse_2")

    # The base remeasurement was the only admission. Derive its meter reading
    # from R, independent of the later log clock and the buffered price B.
    a = data["base_admission"]
    fields(
        a,
        (
            "remaining_plan_usd",
            "projected_spend_to_date_usd",
            "buffered_usd",
            "allowed",
        ),
    )
    selected = plans[choice]
    spent = number(a["remaining_plan_usd"]) - hourly * selected["remaining_s_before_extras"] / 3600
    logged = number(a["projected_spend_to_date_usd"])
    check(counted <= spent <= logged + 1e-9)
    predicted = ev["full"] + EXPORT
    close = selected["components_s"]["close"]
    decision = admission(spent, hourly, predicted, close)
    same(a["buffered_usd"], decision["buffered_usd"])
    check(a["allowed"] is decision["allowed"] is True)
    recorded = data["recorded"]
    fields(
        recorded,
        ("training_admissions", "base_gate_passed", "interrupted", "stop_requested"),
    )
    check(
        integer(recorded["training_admissions"]) == 0
        and recorded["base_gate_passed"] is False
        and recorded["interrupted"] is True
        and recorded["stop_requested"] is True
    )
    return dict(
        kind="TIMING",
        training=rows,
        evaluation_s=ev,
        forecast=dict(
            prior_and_extra_usd=history,
            hourly_usd=hourly,
            inferred_initial_s=first_s,
            plans=plans,
            selection_usd=SELECT,
            selected=choice,
        ),
        base_admission=dict(
            **decision,
            recorded_buffered_usd=a["buffered_usd"],
            limit_usd=LIMIT,
            inferred_spent_usd=spent,
            logged_spend_usd=logged,
            predicted_s=predicted,
            close_s=close,
        ),
        recorded=dict(
            training_admissions=0,
            base_gate_passed=False,
            interrupted=True,
            stop_requested=True,
        ),
        shutdown_confirmed=None,
        invoice_usd=None,
    )


def cross_gpu(data):
    """Consume only task counts. Never copy descriptive metadata to the report."""
    tasks = data["tasks"]
    fields(tasks, (label for label, _, _ in TASKS.values()))
    results = {}
    for key, (label, n, old) in TASKS.items():
        t = tasks[label]
        fields(t, ("n", "a5000_pass", "a40_pass", "net", "limit", "cells"))
        cells = t["cells"]
        fields(cells, ("00", "01", "10", "11"))
        a, b, c, d = (integer(cells[x], 0, n) for x in ("00", "01", "10", "11"))
        check(integer(t["n"]) == a + b + c + d == n)
        check(integer(t["a5000_pass"]) == c + d == old)
        new = b + d
        check(integer(t["a40_pass"]) == new)
        delta = new - old
        check(integer(t["net"], -n, n) == delta == b - c)
        cap = max(2, (5 * n + 540) // 541)
        check(integer(t["limit"]) == cap)
        results[key] = dict(
            n=n,
            cells={"00": a, "01": b, "10": c, "11": d},
            a5000_pass=old,
            a40_pass=new,
            net=delta,
            gains=b,
            losses=c,
            flips=b + c,
            limit=cap,
            passed=abs(delta) <= cap,
        )
    other = sum(row["net"] for key, row in results.items() if key != "ifeval")
    pooled_ok = abs(other) * 541 <= 5 * 2419
    passed = pooled_ok and all(row["passed"] for row in results.values())
    return dict(
        tasks=results,
        other_four=dict(n=2419, net=other, limit=5 * 2419 // 541, passed=pooled_ok),
        passed=passed,
        required_action="base_gate_cleared" if passed else "stop_before_S1",
        mmlu_redux_format_valid=False,
        shutdown_confirmed=None,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--summary", type=Path, help="public timing-final-a40.json")
    mode.add_argument("--cross-gpu", type=Path, help="existing public cross-gpu-base.json")
    args = parser.parse_args(argv)
    try:
        data = load((args.summary or args.cross_gpu).read_bytes())
        result = timing(data) if args.summary else cross_gpu(data)
        output = json.dumps(result, allow_nan=False, indent=2, sort_keys=True)
    except (OSError, ValueError, ArithmeticError, KeyError, TypeError, RecursionError):
        print("Invalid or inconsistent public input.", file=sys.stderr)
        return 2
    print(output)
    return 1 if args.cross_gpu and not result["passed"] else 0


if __name__ == "__main__":
    sys.exit(main())
