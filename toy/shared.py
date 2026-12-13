"""Portable subset of cascade-analysis @ d4b6be002297e16b4f74bbfd1bd376b25a35f1cb.

Copied unchanged from analysis/metrics.py (collapse_step, crossing) and
analysis/prediction.py (fit_predict, errors, cv). The original h2 wrapper
hard-codes three seeds. Keep toy-specific data and inference in analyze.py.
"""
import math
from fractions import Fraction
from math import isclose, isfinite

import numpy as np

MODELS = ("mean", "kl", "kl_plus_log2k")
ROUND_OFF = 64 * np.finfo(float).eps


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
            for field in ("loss", "kl"):
                x, y = left[field], right[field]
                result[field] = (
                    None if x is None or y is None else (1 - weight) * x + weight * y
                )
    if result is None:
        raise ValueError("no upward crossing")
    return result


def fit_predict(features, target, test):
    """Center and scale using training rows alone, with an explicit intercept."""
    scale = features.std(axis=0)
    if (
        np.any(np.ptp(features, axis=0) == 0)
        or np.any(scale == 0)
        or np.ptp(target) == 0
    ):
        raise ValueError("zero training variance")
    center = features.mean(axis=0)

    def design(x):
        return np.column_stack((np.ones(len(x)), (x - center) / scale))

    train = design(features)
    coef, _, rank, _ = np.linalg.lstsq(train, target, rcond=None)
    if rank != train.shape[1]:
        raise ValueError("rank deficient design")
    return design(test) @ coef


def errors(y, predictions):
    return {name: float(np.mean((pred - y) ** 2)) for name, pred in predictions.items()}


def cv(rows, by):
    """Keep explicit train/test IDs, predictions, extrapolations and fold errors."""
    x = np.array([[r["x"], math.log2(r["k"])] for r in rows], dtype=float)
    y = np.array([r["y"] for r in rows], dtype=float)
    labels = np.array([r[by] for r in rows])
    ids = np.array([r["id"] for r in rows])
    folds = []
    sse = dict.fromkeys(MODELS, 0.0)
    for label in np.unique(labels):
        held = labels == label
        train, test = x[~held], x[held]
        lo, hi = train.min(axis=0), train.max(axis=0)
        outside = (test < lo) | (test > hi)
        fold = {
            "held_out": label.item(),
            "train": ids[~held].tolist(),
            "test": ids[held].tolist(),
            "x_range_train": [float(lo[0]), float(hi[0])],
            "extrapolate_x": ids[held][outside[:, 0]].tolist(),
            "extrapolate_log2k": ids[held][outside[:, 1]].tolist(),
        }
        folds.append(fold)
        pred = {"mean": np.full(held.sum(), y[~held].mean())}
        try:
            for size, name in enumerate(MODELS[1:], 1):
                pred[name] = fit_predict(train[:, :size], y[~held], test[:, :size])
        except (ValueError, np.linalg.LinAlgError) as exc:
            fold["error"] = str(exc)
        fold["predicted"] = {key: value.tolist() for key, value in pred.items()}
        fold["mse"] = errors(y[held], pred)
        for key, value in fold["mse"].items():
            sse[key] += value * len(test)
    if any("error" in fold for fold in folds):
        return {"folds": folds, "error": "undefined fold fit", "rmse": None}
    # Treat only floating-point roundoff on the outcome scale as exact recovery.
    tol = ROUND_OFF * max(1, np.abs(y).max())
    rmse = {key: math.sqrt(value / len(rows)) for key, value in sse.items()}
    rmse = {key: 0.0 if value <= tol else value for key, value in rmse.items()}
    reduction = rmse["kl"] - rmse["kl_plus_log2k"]
    return {
        "folds": folds,
        "rmse": rmse,
        "absolute_reduction": reduction,
        "relative_reduction": reduction / rmse["kl"] if rmse["kl"] else None,
    }
