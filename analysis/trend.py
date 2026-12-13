"""P5 exploratory retention slope and opposite-sign loss sensitivity."""

import math

import numpy as np
from scipy.special import stdtr, stdtrit

from .metrics import paired_t
from .prediction import KS, SEEDS


def fixed_effects(losses):
    seeds = sorted({s for k, s in losses})
    design = np.array(
        [[float(s == t) for t in seeds] + [math.log2(k)] for k, s in losses]
    )
    target = np.array(list(losses.values()))
    coefficients, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
    df = len(target) - int(rank)
    result = dict(
        response="mean_loss_pp",
        n=len(target),
        rank=int(rank),
        df=df,
        status="unavailable",
        slope=None,
        ci95=None,
        p_value=None,
    )
    if rank != design.shape[1] or df <= 0:
        return dict(result, reason="insufficient rank or residual degrees of freedom")
    slope = float(coefficients[-1])
    residual = target - design @ coefficients
    variance = residual @ residual / df
    se = math.sqrt(variance * np.linalg.inv(design.T @ design)[-1, -1])
    if se <= 64 * np.finfo(float).eps * max(1, abs(slope)):
        return dict(
            result,
            status="degenerate",
            slope=slope,
            reason="zero residual variance within roundoff",
        )
    half = float(stdtrit(df, 0.975)) * se
    return dict(
        result,
        status="available",
        slope=slope,
        se=se,
        ci95=[slope - half, slope + half],
        p_value=float(2 * stdtr(df, -abs(slope / se))),
    )


def trend(losses, *, seeds=SEEDS):
    """Call only on the complete designated design, including extra endpoint pairs."""
    slopes = []
    differences = []
    for seed in seeds:
        a, b, c, d = (-losses[k, seed] for k in KS)
        slopes.append((-3 * a - b + c + 3 * d) / 10)
        differences.append(d - c)
    test = paired_t(slopes)
    # The predeclared margin is for H1 only.
    summary = {
        key: test[key] for key in ("mean", "df", "sd", "ci95", "status", "p_value")
    }
    return dict(
        status="exploratory",
        seed_order=list(seeds),
        retention_slopes=slopes,
        retention_per_doubling=summary,
        retention_k8_minus_k4=paired_t(differences),
        loss_fixed_effects_sensitivity=fixed_effects(losses),
        interpretation="Linear contrast only. Neither monotonicity nor a plateau follows.",
    )
