"""Convert measured toy runs into v2.1 matching and prediction inputs."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from .shared import collapse_step, crossing, cv, fit_predict
from .train import ARMS, BATCH, EVERY, GROUP, SEEDS, STEPS

KS = (1, 2, 4, 8)
PRIMARY = tuple(f"k{k}" for k in KS)
IDS = range(1, SEEDS + 1)
DRAWS = np.random.default_rng(20261211).integers(SEEDS, size=(10000, SEEDS))


def estimate(x):
    x = np.asarray(x)
    low, high = np.percentile(x[DRAWS].mean(axis=1), [2.5, 97.5])
    return [float(x.mean()), float(low), float(high)]


def load(path):
    runs = {}

    def invalid(s):
        raise ValueError(f"Nonfinite input: {s}")

    with gzip.open(path, "rt", encoding="utf8") as src:
        meta = json.loads(next(src), parse_constant=invalid)
        for line in src:
            run = json.loads(line, parse_constant=invalid)
            key = run["arm"], run["seed"]
            if key in runs:
                raise ValueError(f"Duplicate run {key}")
            runs[key] = run
    if set(runs) != {(arm, s) for arm in ARMS for s in IDS}:
        raise ValueError("Missing or unexpected runs, withholding matching")
    return runs, meta


def prepare(runs):
    baseline = runs["k1", 1]["points"][0]
    data = {}
    stats = {}
    for arm, (k, repeat, _) in ARMS.items():
        rows = []
        collapses = {}
        insufficient = []
        for seed in IDS:
            run = runs[arm, seed]
            history = run["history"]
            points = run["points"]
            if (
                len(history) != STEPS
                or points[0] != baseline
                or [p["step"] for p in points]
                != [t for t in range(STEPS + 1) if t <= 16 or t % EVERY == 0]
            ):
                raise ValueError(f"Invalid schedule or reference at {arm}, {seed}")
            for i, h in enumerate(history):
                offset = i - i % k if repeat else i
                if (h["step"], h["lag"], h["first_id"]) != (
                    i + 1,
                    i % k,
                    offset * BATCH * GROUP,
                ):
                    raise ValueError(f"Wave mismatch at {arm}, {seed}, {i}")
            collapsed = collapse_step([r["reward"] for r in history])
            if collapsed:
                collapses[seed] = collapsed
            rows.extend(history)
            curve = data[arm, seed] = [
                dict(
                    step=p["step"],
                    gain=100 * (p["b"] - baseline["b"]),
                    loss=100 * (baseline["a"] - p["a"]),
                    kl=p["kl_sum"] / p["tokens"],
                )
                for p in points
            ]
            if max(p["gain"] for p in curve) < 3:
                insufficient.append(seed)
        stats[arm] = dict(
            collapses=collapses,
            insufficient=insufficient,
            clip=np.mean([r["clip"] for r in rows]),
            active=np.mean([r["active"] for r in rows]),
            lag=np.mean([r["lag"] for r in rows]),
            max_refresh_error=max(
                max(abs(r[f"ratio_{stat}"] - 1) for stat in ("min", "max"))
                for r in rows
                if not r["lag"]
            ),
            endpoint={
                key: np.mean([data[arm, s][-1][key] for s in IDS])
                for key in ("loss", "gain", "kl")
            },
        )
    return baseline, data, stats


def regress(rows):
    # One aligned (seed,k) row per run. Bootstrap whole seeds for slope intervals.
    x = np.array([[r["x"], np.log2(r["k"])] for r in rows])
    y = np.array([r["y"] for r in rows])
    primary = cv(rows, "k")
    sensitivity = cv(rows, "id")
    if "error" in primary or "error" in sensitivity:
        return {"status": "inconclusive"}
    fits = {}
    groups = np.arange(len(rows)).reshape(SEEDS, len(KS))
    for size, name in enumerate(("kl", "kl_plus_log2k"), 1):
        pred = fit_predict(x[:, :size], y, x[:, :size])
        design = np.column_stack((np.ones(len(y)), x[:, :size]))

        def coef(idx):
            return np.linalg.lstsq(design[idx], y[idx], rcond=None)[0]

        draws = np.array([coef(groups[d].ravel()) for d in DRAWS])
        fits[name] = dict(
            r2=1 - np.mean((pred - y) ** 2) / y.var(),
            coef=coef(slice(None)).tolist(),
            ci95=np.percentile(draws, [2.5, 97.5], axis=0).T.tolist(),
        )
    rms = primary["rmse"]
    reduction = primary["relative_reduction"]
    supported = (
        fits["kl"]["r2"] >= 0.6
        and rms["kl"] < rms["mean"]
        and (
            reduction <= 0.1
            if reduction is not None
            else primary["absolute_reduction"] <= 0
        )
    )
    return dict(
        status="supported" if supported else "not supported",
        fits=fits,
        rmse=rms,
        reduction=reduction,
        leave_run_out=sensitivity["rmse"],
        folds=[
            dict(
                held=f["held_out"],
                mse=f["mse"],
                outside_kl=len(f["extrapolate_x"]),
                outside_k=len(f["extrapolate_log2k"]),
            )
            for f in primary["folds"]
        ],
    )


def analyze(path, out):
    runs, report = load(path)
    baseline, data, stats = prepare(runs)
    report.update(s1=baseline, arms=stats)
    report["fixed_differences"] = {}
    for arm, base in [
        ("k8", "k1"),
        ("beta8", "k8"),
        ("repeat8", "k8"),
        ("repeat8", "k1"),
    ]:
        report["fixed_differences"][arm + "-" + base] = {
            key: estimate([data[arm, s][-1][key] - data[base, s][-1][key] for s in IDS])
            for key in ("gain", "loss")
        }
    if any(stats[a]["collapses"] or stats[a]["insufficient"] for a in PRIMARY):
        report["status"] = "Matching unavailable"
        return report
    top = min(max(p["gain"] for p in data[a, s]) for a in PRIMARY for s in IDS)
    grid = [top * i / 5 for i in range(1, 6)]
    grid[-1] = top
    report["grid"] = grid
    matches = []
    rows = []
    for s in IDS:
        for k in KS:
            curve = data[f"k{k}", s]
            first = [crossing(curve, t) for t in grid]
            last = [crossing(curve, t, last=True) for t in grid]
            row = dict(
                id=f"{s}-k{k}",
                seed=s,
                k=k,
                x=np.mean([p["kl"] for p in first]),
                y=np.mean([p["loss"] for p in first]),
            )
            rows.append(row)
            matches.append(dict(**row, first=first, last=last))
    losses = np.array([[p["loss"] for p in m["first"]] for m in matches]).reshape(
        SEEDS, 4, 5
    )
    last = np.array([np.mean([p["loss"] for p in m["last"]]) for m in matches]).reshape(
        SEEDS, 4
    )
    gaps = losses[:, 0:1, :] - losses
    for j, arm in enumerate(PRIMARY):
        stats[arm].update(
            loss=losses[:, j].mean(),
            retention_gap=estimate(gaps[:, j].mean(1)),
            by_level=[estimate(col) for col in gaps[:, j].T],
        )
    report["h1"] = (
        "supported" if stats["k8"]["retention_gap"][2] < 0 else "not supported"
    )
    report["last_retention_gap"] = estimate(last[:, 0] - last[:, 3])
    report["h2"] = regress(rows)
    artifact = json.dumps(matches, allow_nan=False, separators=(",", ":")).encode()
    (out / "crossings.json.gz").write_bytes(gzip.compress(artifact, mtime=0))
    from .plots import plots

    plots(out, report, rows, losses)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    result = analyze(args.log, args.out)
    payload = json.dumps(result, allow_nan=False, indent=2)
    (args.out / "summary.json").write_text(payload + "\n", encoding="utf8")
    print(payload)
