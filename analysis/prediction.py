"""OLS and predictive checks on one row per I1 run."""

import math
import numpy as np

KS = (1, 2, 4, 8)
SEEDS = (1, 2, 3)
BALANCED_SEEDS = (1, 2, 3, 4, 5)
MODELS = ("mean", "kl", "kl_plus_log2k")
ROUND_OFF = 64 * np.finfo(float).eps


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
            "x_range_test": [float(test[:, 0].min()), float(test[:, 0].max())],
            "outside_kl": int(outside[:, 0].sum()),
            "disjoint_kl": bool(test[:, 0].max() < lo[0] or test[:, 0].min() > hi[0]),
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
        "outside_kl": sum(f["outside_kl"] for f in folds),
        "whole_groups_outside_kl": [
            f["held_out"] for f in folds if f["outside_kl"] == len(f["test"])
        ],
        "rmse": rmse,
        "absolute_reduction": reduction,
        "relative_reduction": reduction / rmse["kl"] if rmse["kl"] else None,
    }


def h2(rows, *, seeds=SEEDS):
    result = {"rows": rows, "status": "inconclusive"}
    if (
        seeds not in (SEEDS, BALANCED_SEEDS)
        or len(rows) != len(KS) * len(seeds)
        or len({r["id"] for r in rows}) != len(rows)
        or any(type(r["k"]) is not int or type(r["seed"]) is not int for r in rows)
        or {(r["k"], r["seed"]) for r in rows} != {(k, s) for k in KS for s in seeds}
        or (
            seeds == BALANCED_SEEDS
            and any(r["id"] != f"I1-k{r['k']}-s{r['seed']}" for r in rows)
        )
    ):
        return dict(result, reason="incomplete I1 grid")
    if any(
        r[key] is None or not math.isfinite(r[key]) for r in rows for key in ("x", "y")
    ):
        return dict(result, reason="missing or nonfinite predictor or target")
    x = np.array([[r["x"]] for r in rows], dtype=float)
    y = np.array([r["y"] for r in rows], dtype=float)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            pred = fit_predict(x, y, x)
            centered = x[:, 0] - x[:, 0].mean()
            slope = float(centered @ (y - y.mean()) / (centered @ centered))
            result["slope"] = slope
            result["slope_sign"] = int(np.sign(slope))
            ranges = {
                k: (
                    min(r["x"] for r in rows if r["k"] == k),
                    max(r["x"] for r in rows if r["k"] == k),
                )
                for k in KS
            }
            result["disjoint_kl_arms"] = [
                [a, b]
                for a in KS
                for b in KS
                if a < b
                and (ranges[a][1] < ranges[b][0] or ranges[b][1] < ranges[a][0])
            ]
            result["r2"] = float(1 - np.mean((y - pred) ** 2) / y.var())
            primary = result["leave_k_out"] = cv(rows, "k")
            sensitivity = result["leave_run_out"] = cv(rows, "id")
            result["withhold_common_curve"] = bool(
                result["disjoint_kl_arms"] or primary.get("whole_groups_outside_kl")
            )
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        return dict(result, reason=str(exc))
    if "error" in primary or "error" in sensitivity:
        return dict(result, reason="undefined fold fit")
    rmse = primary["rmse"]
    ratio = primary["relative_reduction"]
    checks = {
        "r2_at_least_0.60": result["r2"] >= 0.60
        or math.isclose(result["r2"], 0.60, rel_tol=ROUND_OFF),
        "beats_training_mean": rmse["kl"] < rmse["mean"]
        and not math.isclose(rmse["kl"], rmse["mean"], rel_tol=ROUND_OFF),
        "limited_k_improvement": (
            ratio <= 0.10 or math.isclose(ratio, 0.10, rel_tol=ROUND_OFF)
            if ratio is not None
            else primary["absolute_reduction"] <= 0
        ),
    }
    return dict(
        result,
        checks=checks,
        status="supported" if all(checks.values()) else "not_supported",
    )


def compare_domains(primary, secondary):
    """P6. One comparison on the same rows, folds and training means."""
    comparison = dict(
        primary="math", status="unavailable", winner=None, rmse_if_minus_math_pp=None
    )
    if any(
        r["status"] not in ("supported", "not_supported") for r in (primary, secondary)
    ):
        return dict(comparison, reason="inconclusive domain fit")

    def pairing(result):
        cv = result["leave_k_out"]
        return (
            [(r["id"], r["k"], r["seed"], r["y"]) for r in result["rows"]],
            [
                (f["held_out"], f["test"], f["train"], f["predicted"]["mean"])
                for f in cv["folds"]
            ],
            cv["rmse"]["mean"],
        )

    if pairing(primary) != pairing(secondary):
        raise ValueError("unpaired KL comparison")
    a, b = (r["leave_k_out"] for r in (primary, secondary))
    x, y = a["rmse"]["kl"], b["rmse"]["kl"]
    comparison.update(
        status="available",
        rmse_math_pp=x,
        rmse_if_pp=y,
        rmse_if_minus_math_pp=y - x,
        rmse_mean_pp=a["rmse"]["mean"],
    )
    if math.isclose(x, y, rel_tol=ROUND_OFF):
        return dict(comparison, decision="both_failed", reason="RMSE tie")
    best, other, domain = (
        (primary, secondary, "math") if x < y else (secondary, primary, "if")
    )
    if not best["checks"]["r2_at_least_0.60"]:
        reason = (
            "lower RMSE domain R2 below 0.60"
            if other["checks"]["r2_at_least_0.60"]
            else "both R2 below 0.60"
        )
        return dict(comparison, decision="both_failed", reason=reason)
    if not best["checks"]["beats_training_mean"]:
        return dict(
            comparison, decision="both_failed", reason="neither beats training mean"
        )
    return dict(comparison, decision="lower_rmse", winner=domain)
