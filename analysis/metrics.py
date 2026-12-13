"""Chronological matching, paired seed inference and conditional prompt inference."""

from fractions import Fraction
from math import isclose, isfinite, sqrt
from statistics import mean, stdev

import numpy as np
from scipy.special import nctdtr, stdtr, stdtrit

IF_N = 541
MATH_N = 500
BOOT_SEED = 20261211
REPS = 10_000


def collapse_step(rewards):
    """Exact fractions of binary successes. A gap makes subsequent history unknown."""
    peak = streak = 0
    for t in range(8, len(rewards) + 1):
        window = rewards[t - 8 : t]
        if None in window:
            break
        smooth = sum(window, Fraction()) / 8
        streak = streak + 1 if peak > 0 and 2 * smooth < peak else 0
        if streak == 20:
            return t
        peak = max(peak, smooth)
    return None


def crossing(points, target, *, last=False):
    """Points are chronological. Plateaus own only their upward entry edge."""
    if not isfinite(target) or target <= 0:
        raise ValueError("expected positive finite gain")
    result = None
    for left, right in zip(points, points[1:]):
        if left["step"] >= right["step"]:
            raise ValueError("steps must increase")
        a, b = left["gain"], right["gain"]
        if a < target <= b and (last or result is None):
            weight = (target - a) / (b - a)
            if isclose(weight, 0.5, rel_tol=0, abs_tol=1e-13):
                weight = 0.5
            result = {
                "target": target,
                "left": left,
                "right": right,
                "weight": weight,
                "nearest_step": left["step"] if weight <= 0.5 else right["step"],
            }
            for field in ("loss", "kl", "kl_if"):
                x, y = left.get(field), right.get(field)
                result[field] = (
                    None if x is None or y is None else (1 - weight) * x + weight * y
                )
    if result is None:
        raise ValueError("no upward crossing")
    return result


def interval_labels(lo, hi):
    direction = "reversal" if hi < 0 else "increase" if lo > 0 else "uncertain"
    bounded = lo > -3 and hi < 3
    beyond = lo > 3 or hi < -3
    decision = (
        "material_increase"
        if lo > 3
        else "bounded_small"
        if bounded and direction == "uncertain"
        else direction
    )
    return dict(
        direction=direction,
        magnitude="bounded" if bounded else "beyond_3" if beyond else "unresolved",
        bounded_small=bounded,
        beyond_margin=beyond,
        decision=decision,
    )


def seed_power(n):
    """Two-sided paired t design power for fixed alternative and SD scenarios."""
    df = n - 1
    critical = stdtrit(df, 0.975)
    result = []
    for sigma in (1.0, 1.5):
        for delta in (1.0, 2.0, 3.0):
            ncp = delta * sqrt(n) / sigma
            power = nctdtr(df, ncp, -critical) + nctdtr(df, -ncp, -critical)
            result.append(
                dict(sigma_d_pp=sigma, alternative_pp=delta, power=float(power))
            )
    return result


def paired_t(differences):
    n = len(differences)
    if n < 2 or not all(map(isfinite, differences)):
        raise ValueError("at least two finite paired differences required")
    avg = mean(differences)
    df = n - 1
    sd = stdev(differences)
    result = {"differences": differences, "mean": avg, "n": n, "df": df, "sd": sd}
    if sd <= 64 * np.finfo(float).eps * max(1, abs(avg)):
        return dict(
            result,
            status="degenerate",
            reason="zero seed variance within roundoff",
            direction="undefined",
            magnitude="unresolved",
            decision="degenerate",
            bounded_small=None,
            beyond_margin=None,
            ci95=None,
            t=None,
            p_value=None,
        )
    se = sd / sqrt(n)
    half = float(stdtrit(df, 0.975)) * se
    lo, hi = avg - half, avg + half
    return dict(
        result,
        status="available",
        ci95=[lo, hi],
        **interval_labels(lo, hi),
        t=avg / se,
        p_value=float(2 * stdtr(df, -abs(avg / se))),
    )


def transitions(before, after):
    """Binary paired changes on actual checkpoints only."""
    if before is None or after is None or before.keys() != after.keys():
        return None
    counts = {"00": 0, "01": 0, "10": 0, "11": 0}
    for key, value in before.items():
        counts[f"{value}{after[key]}"] += 1
    return counts


def prompt_differences(low, high, ids):
    """K8 minus K1 retention per ID in points. Shared S1 cancels before resampling."""

    def matched_scores(run):
        total = np.zeros(len(ids))
        for bracket in run["crossings"]:
            w = bracket["weight"]
            for side, mass in (("left", 1 - w), ("right", w)):
                scores = run["scores"][bracket[side]["step"]]
                if scores is None or scores.keys() != ids.keys():
                    raise ValueError("unknown prompt pairing")
                total += mass * np.array([scores[key] for key in sorted(ids)])
        return total / len(run["crossings"])

    return 100 * (matched_scores(high) - matched_scores(low))


def bootstrap(pairs, ids, *, reuse=None):
    """Fix MATH weights. Resample IF IDs synchronously across checkpoints within seed."""
    if ids is None or len(ids) != IF_N or len(pairs) not in (3, 4, 5):
        raise ValueError("expected all endpoint pairs and 541 shared prompt IDs")
    rng = np.random.Generator(np.random.PCG64(BOOT_SEED))
    draws = []
    for low, high in pairs:
        values = prompt_differences(low, high, ids)
        # Linear interpolation commutes with averaging over sampled IDs.
        index = rng.integers(IF_N, size=(REPS, IF_N))
        draws.append(values[index].mean(axis=1))
        if reuse is not None:
            # Save only multiplicities of the two affected IDs in these very draws.
            from .ifeval import KEYS

            counts = np.column_stack(
                [(index == sorted(ids).index(str(k))).sum(axis=1) for k in KEYS]
            )
            reuse.append((draws[-1], counts))

    def ci(x):
        return np.percentile(x, [2.5, 97.5], method="linear").tolist()

    return {
        "status": "eligible",
        "conditioning": "fixed_math_weights_within_seed",
        "replicates": REPS,
        "rng_seed": BOOT_SEED,
        "per_seed_ci95": [ci(x) for x in draws],
        "mean_ci95": ci(np.mean(draws, axis=0)),
    }
