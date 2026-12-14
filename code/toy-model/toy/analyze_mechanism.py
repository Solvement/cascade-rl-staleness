"""Recompute the frozen mechanism contrasts from the independent CPU runs."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from .mechanism import BASE, NOCLIP, SCALED, EXTENDED, EXTENT, SEEDS, SETUPS, arms
from .train import BATCH, GROUP, STEPS, EVERY
from .shared import crossing, collapse_step

DRAWS = np.random.default_rng(20261211).integers(len(SEEDS), size=(10000, len(SEEDS)))
PANELS = {name: (name, BASE | NOCLIP, STEPS) for name in SETUPS}
PANELS.update(
    scaled=("original", BASE | SCALED, STEPS),
    k16=("original", BASE | {"k16": 16}, STEPS),
    extended=("extended", EXTENDED, EXTENT),
)
SUITES = SETUPS | {"extended": SETUPS["original"]}


def ci(values):
    """One value per paired seed, in the order of SEEDS."""
    x = np.array(values, dtype=float)
    if x.shape != (len(SEEDS),) or not np.isfinite(x).all():
        raise ValueError("Expected one finite observation per seed")
    lo, hi = np.percentile(x[DRAWS].mean(1), [2.5, 97.5])
    return [x.mean(), lo, hi]


def load(path, setups):
    def invalid(value):
        raise ValueError(f"Nonfinite value {value}")

    runs = {}
    starts = {}
    with gzip.open(path, "rt", encoding="utf8") as src:
        for line in src:
            r = json.loads(line, parse_constant=invalid)
            setup = r["setup"]
            if "arm" not in r:
                if setup in starts or (r["init"], r["conflict"]) != setups[setup]:
                    raise ValueError("Invalid setup")
                starts[setup] = r
                continue
            key = (setup, r["arm"], r["seed"])
            if key in runs:
                raise ValueError(f"Duplicate run {key}")
            runs[key] = r
    expected = {(s, a, n) for s in setups for a in arms(s) for n in SEEDS}
    if set(runs) != expected or set(starts) != set(setups):
        raise ValueError("Incomplete or unexpected grid")
    for (s, a, n), r in runs.items():
        initial = runs[s, "k1", SEEDS.start]["points"][0]
        starts[s]["s1"] = initial
        k = arms(s)[a]
        steps = EXTENT if s == "extended" else STEPS
        schedule = [i for i in range(steps + 1) if i <= 16 or i % EVERY == 0]
        if (
            len(r["history"]) != steps
            or initial != r["points"][0]
            or [p["step"] for p in r["points"]] != schedule
        ):
            raise ValueError(f"Schedule or S1 mismatch at {s}/{a}/{n}")
        for i, h in enumerate(r["history"]):
            if (
                (h["step"], h["lag"], h["first_id"])
                != (i + 1, i % k, i * BATCH * GROUP)
                or (i % k == 0 and h["abs_log_ratio"] > 1e-6)
                or (a in NOCLIP and h["clip"] != 0)
                or not 0 <= h["blocked"] <= h["clip"]
            ):
                raise ValueError(f"Invalid update at {s}/{a}/{n}/{i + 1}")
        if a == "free1":
            control = runs[s, "k1", n]
            if r["points"] != control["points"] or r["history"] != control["history"]:
                raise ValueError(f"Clipping changed a k=1 run at {s}/{n}")
    return runs, starts


def curve(r, steps):
    first = r["points"][0]
    return [
        dict(
            step=p["step"],
            gain=100 * (p["b"] - first["b"]),
            loss=100 * (first["a"] - p["a"]),
            kl=p["kl_sum"] / p["tokens"],
        )
        for p in r["points"]
        if p["step"] <= steps
    ]


def per_update(runs, setup, arm, steps, field):
    return np.array(
        [[h[field] for h in runs[setup, arm, s]["history"][:steps]] for s in SEEDS]
    )


def diagnostics(runs, setup, arm, steps, k):
    fields = {
        field: per_update(runs, setup, arm, steps, field)
        for field in ("delta", "abs_log_ratio", "blocked", "drift")
    }
    base = per_update(runs, setup, "k1", steps, "delta")
    diff = fields["delta"] - base
    stale = np.arange(steps) % k > 0
    result = {key: ci(x.mean(1)) for key, x in fields.items()}
    result["delta_vs_k1"] = ci(diff.mean(1))
    if k > 1:
        result["stale_delta_vs_k1"] = ci(diff[:, stale].mean(1))
    return result


def verdict(contrast):
    """Apply the frozen pointwise interval rules to the clipping comparison."""
    clipped_positive = contrast["clipped"][1] > 0
    _, lo, hi = contrast["unclipped"]
    removed = clipped_positive and (hi < 0 or (-0.20 <= lo and hi <= 0.20))
    contributes = contrast["interaction"][1] > 0
    less_drift = contrast["kl8_change"][2] < 0
    return dict(
        clipped_positive=bool(clipped_positive),
        removed=bool(removed),
        contributes=bool(contributes),
        less_matched_kl=bool(less_drift),
    )


def match(runs, setup, group, steps):
    """Each panel gets its own common support. No across-grid subtraction."""
    results = {}
    curves = {}
    collapsed = []
    for arm, k in group.items():
        results[arm] = diagnostics(runs, setup, arm, steps, k)
        for seed in SEEDS:
            r = runs[setup, arm, seed]
            curves[arm, seed] = curve(r, steps)
            stop = collapse_step([h["reward"] for h in r["history"][:steps]])
            if stop:
                collapsed.append([arm, seed, stop])
        for field in ("gain", "loss"):
            results[arm]["final_" + field] = ci(
                [curves[arm, s][-1][field] for s in SEEDS]
            )
        peaks = [max(p["gain"] for p in curves[arm, s]) for s in SEEDS]
        results[arm].update(
            peak_by_seed=peaks,
            mean_peak=ci(peaks),
            status="not matched" if min(peaks) < 3 else "eligible",
        )
    top = min(max(p["gain"] for p in c) for c in curves.values())
    report = dict(steps=steps, arms=results, collapsed=collapsed, top=top)
    if top < 3 or collapsed:
        return dict(report, status="withheld")
    grid = np.linspace(0, top, 6)[1:]
    report.update(status="complete", grid=grid.tolist())
    retention = {}
    kl = {}
    for arm in group:
        levels = [[crossing(curves[arm, s], target) for target in grid] for s in SEEDS]
        retention[arm] = -np.array([[p["loss"] for p in row] for row in levels]).mean(1)
        kl[arm] = np.array([[p["kl"] for p in row] for row in levels]).mean(1)
        results[arm].update(
            loss=ci(-retention[arm]),
            kl=ci(kl[arm]),
            retention_vs_k1=ci(retention[arm] - retention["k1"]),
        )
        if arm in SCALED:
            fixed = f"k{group[arm]}"
            results[arm]["retention_vs_fixed"] = ci(retention[arm] - retention[fixed])
        if arm in ("k16", "k32"):
            results[arm]["retention_vs_k8"] = ci(retention[arm] - retention["k8"])
    if "free8" in group:
        d = retention["k8"] - retention["k1"]
        free = retention["free8"] - retention["free1"]
        delta = per_update(runs, setup, "k8", steps, "delta") - per_update(
            runs, setup, "free8", steps, "delta"
        )
        report["clipping"] = dict(
            clipped=ci(d),
            unclipped=ci(free),
            interaction=ci(d - free),
            kl8_change=ci(kl["k8"] - kl["free8"]),
            delta8_change=ci(delta.mean(1)),
        )
        report["verdict"] = verdict(report["clipping"])
    return report


def lag_table(runs, path):
    """Each lag mean uses the same number of whole waves within an arm."""
    with path.open("w", encoding="utf8", newline="") as dest:
        w = csv.writer(dest, lineterminator="\n")
        w.writerow(
            ["setup", "arm", "steps", "lag"]
            + [
                f"{field}_{stat}"
                for field in ("delta", "abs_log_ratio", "delta_vs_k1")
                for stat in ("mean", "low", "high")
            ]
        )
        for setup in SUITES:
            for arm, k in arms(setup).items():
                steps = EXTENT if setup == "extended" else STEPS
                delta = per_update(runs, setup, arm, steps, "delta")
                ratio = per_update(runs, setup, arm, steps, "abs_log_ratio")
                diff = delta - per_update(runs, setup, "k1", steps, "delta")
                for lag in range(k):
                    values = [
                        v
                        for x in (delta, ratio, diff)
                        for v in ci(x[:, lag::k].mean(1))
                    ]
                    w.writerow([setup, arm, steps, lag, *[f"{v:.9g}" for v in values]])


def diagnostics_table(panels, path):
    def fmt(row):
        if row is None:
            return "—"
        point, lo, hi = row
        return f"{point:.5f} [{lo:.5f}, {hi:.5f}]"

    lines = [
        "# Optimizer steps and token ratios",
        "",
        "Each value averages updates within run and then 24 seeds. Brackets give",
        "paired-seed 95% bootstrap intervals. Step size is the L2 norm of the",
        "Adam parameter change. The token statistic averages the absolute log",
        "current-to-behavior ratio before the update. The last column restricts",
        "both arms to the indices with positive lag in the listed arm and",
        "subtracts k=1 step size. Negative values mean smaller stale steps.",
        "",
        "The [lag breakdown](lags.csv) gives means and intervals for each",
        "individual lag. The [full results](mechanism.json) also include",
        "distance from S1, clipped gradient fractions and per-seed peak gains.",
        "",
    ]
    for name, label in (
        ("original", "Original"),
        ("second", "New S1"),
        ("conflict", "Higher conflict"),
        ("extended", "Separate extension"),
    ):
        lines += [
            f"## {label}, {panels[name]['steps']} updates",
            "",
            "| Arm | Step size | Mean absolute log ratio | Stale step size minus k=1 |",
            "|---|---:|---:|---:|",
        ]
        for arm, k in arms(name).items():
            source = "scaled" if arm in SCALED else "k16" if arm == "k16" else name
            row = panels[source]["arms"][arm]
            suffix = ", no clip" if arm in NOCLIP else ", LR/k" if arm in SCALED else ""
            lines.append(
                f"| k={k}{suffix} | {fmt(row['delta'])} | {fmt(row['abs_log_ratio'])} | {fmt(row.get('stale_delta_vs_k1'))} |"
            )
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf8")


def analyze(log, extension, out):
    runs, starts = load(log, SETUPS)
    extra, extra_start = load(extension, {"extended": SETUPS["original"]})
    if extra_start["extended"]["s1"] != starts["original"]["s1"]:
        raise ValueError("Extension did not use the original S1")
    runs.update(extra)
    starts.update(extra_start)
    panels = {name: match(runs, *panel) for name, panel in PANELS.items()}
    out.mkdir(exist_ok=True, parents=True)
    lag_table(runs, out / "lags.csv")
    diagnostics_table(panels, out / "diagnostics.md")
    if all(p["status"] == "complete" for p in panels.values()):
        from .plots import mechanism_plot

        mechanism_plot(panels, out / "mechanism.png")
    (out / "mechanism.json").write_text(
        json.dumps(dict(starts=starts, panels=panels), allow_nan=False, indent=2)
        + "\n",
        encoding="utf8",
    )
    for name, p in panels.items():
        for arm, row in p["arms"].items():
            peaks = row["peak_by_seed"]
            print(
                name,
                arm,
                "max B gain mean, min, max",
                np.round([row["mean_peak"][0], min(peaks), max(peaks)], 4),
                row["status"],
            )
        print(name, p["status"], p["top"], p.get("clipping"))
        if p["status"] == "complete":
            for arm, row in p["arms"].items():
                print(
                    arm,
                    " ".join(
                        f"{field}={np.round(row[field], 5)}"
                        for field in (
                            "retention_vs_k1",
                            "retention_vs_fixed",
                            "retention_vs_k8",
                            "delta",
                            "abs_log_ratio",
                            "stale_delta_vs_k1",
                        )
                        if field in row
                    ),
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument("extension", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    analyze(args.log, args.extension, args.out)
