"""CPU-only I1 report for balanced and archived designs."""

import argparse
from pathlib import Path

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

from .inputs import document, require
from .prediction import KS, SEEDS, BALANCED_SEEDS
from .design import (
    GRID,
    schedule,
    BALANCED_REPORT,
    is_balanced,
    core_keys,
    validate_merge,
    validate_protocol,
)
from .formal import (
    check_evidence,
    check_merge,
    check_reference,
    source_join,
    require_matched_panels,
)
from .s1 import add_source_args, source_files
from .records import END, STEPS, run_id, checkpoint, validate_bank
from .report import analyze, match as rematch
from .metrics import transitions
from .synthetic import fixture

INK = "#142C3B"
BODY = "#40596A"
RULE = "#D7E2E6"
ALERT = "#A93618"
COLORS = {1: "#006D80", 2: "#557F32", 4: "#7754A3", 8: "#CC5027"}
SHAPES = {1: "o", 2: "s", 4: "D", 8: "^"}


def example(incomplete=False, *, current=False, balanced=False):
    """SYNTHETIC only. Spread the coordinates to make coincident points less likely."""
    current = current or balanced
    data = fixture("balanced" if balanced else "v22" if current else "k")
    for arm in data["runs"]:
        if balanced:
            continue  # Reproduce the CLI oracle exactly.
        seed, k = arm["seed"], arm["k"]
        for i, p in enumerate(arm["evals"], 1):
            p["kl_sum"] += i * seed * (k.bit_length() - 1) * 3
            if current:
                p["kl_sum"] = i * (40 * seed + 10 * (k.bit_length() - 1))
                m = p["forward_kl"]["math"]
                m.update(
                    forward_kl_nats_sum=p["kl_sum"],
                    forward_kl_nats_per_active_token=p["kl_sum"] / p["active_tokens"],
                    forward_kl_nats_per_response=p["kl_sum"] / 1024,
                )
            p["math_correct"] += (i * seed + k) % 5 - 2
    if incomplete:
        data["runs"] = [a for a in data["runs"] if (a["k"], a["seed"]) != (1, 2)]
        arm = next(a for a in data["runs"] if (a["k"], a["seed"]) == (8, 3))
        arm["status"] = "crashed"
        arm["updates"] = arm["updates"][:64]
        arm["evals"] = arm["evals"][:4]
        collapse = next(a for a in data["runs"] if (a["k"], a["seed"]) == (2, 2))
        for t in collapse["updates"][1:]:
            t["reward_sum"] = 0
    return analyze(data)


def display_data(report, *, s1_files=None):
    require(
        report.get("schema")
        in ("cascade-report-v2.1-1", "cascade-report-v2.2-1", BALANCED_REPORT)
        and report.get("kind") in ("EXPERIMENT", "HISTORICAL", "SYNTHETIC"),
        "expected labeled analysis report",
    )
    if report["kind"] != "SYNTHETIC":
        from . import continuity, ifeval

        if report["kind"] == "HISTORICAL":
            require(
                s1_files and s1_files.archive, "historical report requires --archive"
            )
            continuity.historical(report)
        check_merge(report.get("merge"), s1_files=s1_files)
        ifeval.check_export(report, s1_files)
        source_join(dict(report, kind="EXPERIMENT"), report["merge"]["s1_source_id"])
        source_join(report.get("plan"), report["s1_source_id"], required=False)
        source_join(report.get("stage2_protocol"), report["s1_source_id"])
        validate_protocol(
            report["plan"],
            report["stage2_protocol"],
            report.get("protocol_id"),
            kind="EXPERIMENT",
        )
        validate_merge(report["merge"], report.get("s1_id"))
        ref = report.get("kl_reference")
        require(isinstance(ref, dict), "missing formal S1 reference")
        validate_bank(ref)
        check_reference(ref, source_id=report["merge"]["s1_source_id"])
        check_evidence(report["s1"], 0, ref, allow_savings=False, require_kl=True)
        errors = []
        initial = checkpoint(report["s1"], 0, None, errors, True, True)
        require(not errors, "invalid report S1 observations")
        require(
            report["schema"] != "cascade-report-v2.1-1"
            and report["plan"]["s1_gate_model_id"] == report["s1_id"]
            and report["s1"]["model_id"] == report["s1_id"] == ref["model_id"]
            and report.get("cache_id") == ref.get("responses_sha256")
            and (
                "pool_audit" not in report
                or report["pool_audit"]["kind"] in ("OBSERVED", "EXPERIMENT")
            ),
            "invalid formal S1 report identity",
        )
    runs = {r["id"]: r for r in report["runs"]}
    require(len(runs) == len(report["runs"]), "duplicate report run")
    match = report["I1"]["matched"]
    matched = match["status"] == "available"
    cells = {}
    grid = (
        schedule(report.get("plan"))
        if report["schema"] != "cascade-report-v2.1-1"
        else GRID
    )
    require(
        set(runs) == {run_id(*key) for key in grid}, "report differs from declared plan"
    )
    if report["kind"] != "SYNTHETIC":
        for key in grid:
            run = runs[run_id(*key)]
            if run.get("present") is False:
                require(
                    run.get("complete") is False
                    and run.get("points") == []
                    and not run.get("raw_evals")
                    and "s1_source_id" not in run,
                    "missing report run carries observations",
                )
                continue
            source_join(run, report["s1_source_id"])
            require(
                run.get("present") is True
                and run.get("model_id") == report["s1_id"]
                and run.get("protocol_id") == report["protocol_id"]
                and isinstance(run.get("raw_evals"), list),
                "invalid report run evidence",
            )
            evaluations = {}
            for point in run["raw_evals"]:
                require(isinstance(point, dict), "invalid report checkpoint")
                step = point.get("step")
                require(
                    type(step) is int and step in STEPS[1:],
                    "invalid report checkpoint step",
                )
                check_evidence(
                    point,
                    step,
                    ref,
                    baseline=report["s1"],
                    stage=key[0],
                    allow_savings=key[0] == "I1"
                    and report["plan"]["if_cadence"] == "sparse",
                    require_kl=key[0] == "I1",
                )
                require(
                    step not in evaluations or evaluations[step] == point,
                    "conflicting report checkpoints",
                )
                evaluations[step] = point
            expected_points = [initial[0]]
            for step in sorted(evaluations):
                computed, scores = checkpoint(
                    evaluations[step],
                    step,
                    initial,
                    errors,
                    key[0] == "I1",
                    True,
                    key[0] == "I1" and report["plan"]["if_cadence"] == "sparse",
                )
                computed["transitions_from_s1"] = transitions(initial[1], scores)
                expected_points.append(computed)
            require(
                not errors and run["points"] == expected_points,
                "report points differ from verified scores",
            )
            require(
                set(evaluations) == {p["step"] for p in run["points"] if p["step"]}
                and (not run["complete"] or set(evaluations) == set(STEPS[1:])),
                "missing report checkpoint evidence",
            )
            if run["complete"] and key[0] != "R":
                require_matched_panels(
                    run["points"], evaluations, report["plan"]["gain_levels_pp"]
                )
        require(
            match
            == rematch(
                [runs[run_id(*key)] for key in grid if key[0] == "I1"],
                report["plan"]["gain_levels_pp"],
            ),
            "report matching differs from verified scores",
        )
    balanced = report["schema"] == BALANCED_REPORT
    require(
        balanced == is_balanced(report.get("plan")),
        "report schema differs from planned design",
    )
    if balanced:
        core = core_keys(report["plan"])
        expected = [(run_id(*key), key[1], key[2]) for key in core]
        require(
            report["I1"]["completion"]["expected"] == len(core)
            and report["H1"]["seed_order"] == list(BALANCED_SEEDS),
            "unexpected balanced report denominators",
        )
        if matched:
            require(
                report["I1"]["completion"]["complete"] == 20
                and report["H1"]["first"]["n"] == 5,
                "incomplete balanced report",
            )
            for fit in ("H2", "H2_if"):
                rows = report[fit].get("rows", [])
                require(
                    [(r["id"], r["k"], r["seed"]) for r in rows] == expected,
                    "wrong balanced H2 rows",
                )
    for stage, k, seed in grid:
        if stage == "I1":
            key = run_id("I1", k, seed)
            run = runs[key]
            points = {p["step"]: p for p in run["points"]}
            state = []
            if not run["present"]:
                state.append("Missing")
            else:
                if run["failed"]:
                    state.append("Failed")
                if run["collapse_step"] is not None:
                    state.append("Collapsed")
            require(
                not matched
                or (run["complete"] and not state and not run["insufficient_gain"]),
                "ineligible arm in matched report",
            )
            if matched:
                row = match["first"][key]
                curve = [(v["target"], v["loss"]) for v in row["crossings"]]
                loss, kl = row["mean_loss"], row["mean_kl"]
            else:
                # Preserve order and break lines at missing evaluations. No interpolation here.
                curve = [
                    (points.get(t, {}).get("gain"), points.get(t, {}).get("loss"))
                    for t in STEPS
                ]
                loss, kl = (
                    points.get(END, {}).get(f) if run["complete"] else None
                    for f in ("loss", "kl")
                )
                if run["insufficient_gain"] and not state:
                    state.append("Low gain")
            cells[seed, k] = dict(
                curve=curve, loss=loss, kl=kl, state=" / ".join(state)
            )
    if report["kind"] == "EXPERIMENT":
        continuity.replay(report, s1_files, report=True)
    return matched, cells


def figure(report, *, s1_files=None):
    matched, cells = display_data(report, s1_files=s1_files)
    synthetic = report["kind"] == "SYNTHETIC"
    seeds = sorted({s for s, k in cells})
    balanced = report["schema"] == BALANCED_REPORT
    current = balanced or report["schema"] == "cascade-report-v2.2-1"
    eligible = BALANCED_SEEDS if balanced else SEEDS
    fig = Figure(figsize=(14, 9), dpi=120, facecolor="white")
    FigureCanvasAgg(fig)

    def text(x, y, label, sz=11, color=INK, bold=False, align="left"):
        return fig.text(
            x,
            y,
            label,
            ha=align,
            va="center",
            fontsize=sz,
            color=color,
            weight="bold" if bold else "normal",
        )

    def bar(x, y, w, h, c):
        fig.add_artist(
            Rectangle((x, y), w, h, transform=fig.transFigure, color=c, lw=0, zorder=-1)
        )

    def legend(x, y, keys, dx):
        for i, k in enumerate(keys):
            pos = x + dx * i
            fig.add_artist(
                Line2D(
                    [pos],
                    [y],
                    transform=fig.transFigure,
                    color=COLORS[k],
                    marker=SHAPES[k],
                    markersize=7,
                    ls="none",
                )
            )
            text(pos + 0.011, y, f"k = {k}", 10, BODY)

    text(
        0.05,
        0.954,
        "CASCADE    /    I1     •     BALANCED    /    4 ARMS × 5 SEEDS"
        if balanced
        else "CASCADE    /    I1     •     RETENTION REPORT",
        10,
        COLORS[1],
        True,
    )
    text(0.05, 0.897, "Instruction following as math accuracy improves", 22, INK, True)
    text(
        0.05,
        0.851,
        "Loss is the drop in strict IFEval accuracy from S1. Higher values mean more forgetting.",
        12,
        BODY,
    )
    if synthetic:
        bar(0.748, 0.921, 0.202, 0.052, "#FDE9E1")
        text(0.849, 0.947, "SYNTHETIC   /   FIXTURE", 12, ALERT, True, "center")
    else:
        text(0.95, 0.947, report["kind"], 12, BODY, True, "right")
    bar(0.05, 0.814, 0.90, 0.0015, RULE)
    text(0.05, 0.778, "A    Paired gain and loss", 14, INK, True)
    legend(0.401, 0.778, (1, 8), 0.067)
    text(
        0.05,
        0.742,
        (
            "Frozen P1 levels, first upward crossings."
            if current
            else "Legacy observed gain grid, first upward crossings."
        )
        if matched
        else "Available checkpoints in step order, including partial runs.",
        10,
        BODY,
    )
    text(0.58, 0.778, "B    Math KL and loss", 14, INK, True)
    text(
        0.58,
        0.742,
        f"Each point is a matched mean from seeds 1–{eligible[-1]}."
        if matched
        else f"Step 144 for complete runs in seeds 1–{eligible[-1]}.",
        10,
        BODY,
    )

    stride = 0.453 / len(seeds)
    axes = [
        fig.add_axes([0.088 + stride * i, 0.44, stride - 0.018, 0.239])
        for i in range(len(seeds))
    ]
    scatter = fig.add_axes([0.62, 0.44, 0.323, 0.239])
    for ax in [*axes, scatter]:
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.spines["bottom"].set_color(RULE)
        ax.tick_params(axis="both", labelsize=9, colors=BODY, length=0, pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=RULE, linewidth=0.8)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ys = [0.0]
    for ax, seed in zip(axes, seeds):
        ax.set_title(f"Seed {seed}", color=BODY, fontsize=10, pad=7, weight="bold")
        for k in (1, 8):
            v = cells[seed, k]
            xs, values = zip(*v["curve"])
            ys.extend(y for y in values if y is not None)
            ax.plot(
                xs,
                values,
                ls="--" if v["state"] in ("Failed", "Collapsed") else "-",
                linewidth=1.85,
                color=COLORS[k],
                marker=SHAPES[k],
                markersize=5.5,
                markeredgecolor="white",
                markeredgewidth=0.65,
            )
        if matched:
            ticks = xs[::2] if len(seeds) > 3 else xs
            ax.set_xticks(ticks)
            ax.set_xticklabels([f"{x:g}" for x in ticks], fontsize=8)
        else:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=3 if len(seeds) > 3 else 4))
        ax.margins(x=0.08)
        if seed != 1:
            ax.tick_params(labelleft=False)
    axes[0].set_ylabel("IFEval loss (pp)", fontsize=10, color=BODY)
    text(
        0.303,
        0.377,
        "MATH-500 gain from S1 (percentage points)",
        10,
        BODY,
        align="center",
    )
    legend(0.66, 0.708, KS, 0.069)
    scatter_ys = [0.0]
    for (seed, k), v in cells.items():
        x, y = v["kl"], v["loss"]
        if seed not in eligible or None in (x, y):
            continue
        scatter_ys.append(y)
        ys.append(y)
        scatter.plot(
            x,
            y,
            ls="none",
            marker=SHAPES[k],
            color=COLORS[k],
            ms=5.5 if balanced else 8,
            markeredgecolor="white",
            markeredgewidth=0.7,
        )
        scatter.annotate(
            str(seed),
            (x, y),
            xytext=(-6 if balanced and k in (1, 4) else 6, 0),
            ha="right" if balanced and k in (1, 4) else "left",
            textcoords="offset points",
            va="center",
            color=COLORS[k],
            weight="bold",
            fontsize=8 if balanced else 9,
        )
    scatter.margins(x=0.1)
    scatter.xaxis.set_major_locator(MaxNLocator(nbins=5))
    if not scatter.has_data():
        scatter.text(
            0.5,
            0.5,
            "No eligible runs",
            ha="center",
            transform=scatter.transAxes,
            color=BODY,
        )
        scatter.set_xticks([])
    text(
        0.78,
        0.377,
        "Forward KL from S1 (nats per active token)",
        10,
        BODY,
        align="center",
    )
    scatter.set_ylabel("IFEval loss (pp)", fontsize=10, color=BODY)
    span = max(max(ys) - min(ys), 1.0)
    for ax in [*axes, scatter]:
        ax.set_ylim(min(ys) - 0.055 * span, max(ys) + 0.085 * span)
    if balanced and matched and scatter.has_data():
        height = max(max(scatter_ys) - min(scatter_ys), 1.0)
        scatter.set_ylim(
            min(scatter_ys) - 0.04 * height, max(scatter_ys) + 0.06 * height
        )

    text(0.05, 0.316, "C    Seed-level loss in percentage points", 14, INK, True)
    done = report["I1"]["completion"]["complete"]
    mode = "Matched means" if matched else "Step 144 only"
    if not report["I1"].get("four_arms_planned", True):
        mode += "   •   k = 2 cut"
    text(
        0.95,
        0.316,
        f"{mode}     /     {done} of {len(cells)} complete",
        11,
        BODY if matched else ALERT,
        True,
        "right",
    )
    bar(0.05, 0.246, 0.90, 0.043, "#E9F0F3")
    positions = [0.108, 0.243, 0.39, 0.54, 0.69, 0.862]
    for x, label in zip(
        positions, ["Seed", "k = 1", "k = 2", "k = 4", "k = 8", "R8 − R1"]
    ):
        text(x, 0.267, label, 10, BODY, True, "center")
    row_height = 0.141 / len(seeds)
    for i, seed in enumerate(seeds):
        y = 0.246 - (i + 0.5) * row_height
        text(positions[0], y, str(seed), 11, INK, True, "center")
        for x, k in zip(positions[1:], KS):
            if (seed, k) not in cells:
                text(x, y, "Not planned", 9, BODY, False, "center")
                continue
            v = cells[seed, k]
            loss, state = v["loss"], v["state"]
            label = f"{loss:.2f}" if loss is not None else "—"
            if state:
                label = state if loss is None else f"{label}  ({state})"
            text(x, y, label, 10, ALERT if state else INK, bool(state), "center")
        a, b = (cells[seed, k]["loss"] for k in (1, 8))
        delta = "—" if None in (a, b) else f"{a - b:+.2f}"
        text(positions[-1], y, delta, 11, INK, True, "center")
        bar(0.05, y - row_height / 2, 0.90, 0.001, RULE)
    if matched:
        t = report["H1"]["first"]
        note = f"Retention R8 − R1   {t['mean']:+.2f} pp"
        if t["ci95"] is None:
            note += "      •      Seed variance is zero within roundoff. Interval and p-value unavailable."
        else:
            lo, hi = t["ci95"]
            note += f"      •      95% t interval   [{lo:+.2f}, {hi:+.2f}] pp      •      {t['df'] + 1} seeds, {t['df']} df"
    else:
        note = "Matched analysis unavailable. Dashes indicate unavailable contrasts. Dashed lines show partial trajectories."
    text(0.05, 0.081, note, 10, INK if matched else ALERT, True)
    comparison = report.get("H2_comparison", {})
    if comparison.get("status") == "available":
        text(
            0.95,
            0.081,
            f"RMSE IF − math   {comparison['rmse_if_minus_math_pp']:+.2f} pp",
            10,
            BODY,
            True,
            "right",
        )
    source = (
        "SYNTHETIC   •   Simulated trajectories only. No experimental estimates."
        if synthetic
        else report["kind"] + "   •   Conditional on one merged S1."
    )
    if report["kind"] == "EXPERIMENT":
        source += f"   •   Snapshot {report['continuity']['head'][:12]}   •   IFEval {report['ifeval_protocol_id'][:12]}"
    text(0.05, 0.039, source, 10, ALERT if synthetic else BODY)
    text(
        0.95,
        0.039,
        "R8 − R1 > 0 favors k = 8    /    144 updates",
        9,
        BODY,
        align="right",
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_source_args(parser)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--demo", choices=["complete", "incomplete", "balanced", "balanced-incomplete"]
    )
    source.add_argument("--report", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        report = (
            example(
                args.demo.endswith("incomplete"),
                current=True,
                balanced=args.demo.startswith("balanced"),
            )
            if args.demo
            else document(args.report)
        )
        require(args.output.suffix.lower() == ".png", "expected a PNG path")
        with mpl.rc_context({"font.family": "DejaVu Sans", "axes.unicode_minus": True}):
            fig = figure(report, s1_files=source_files(args, args.report))
            with args.output.open("xb") as stream:
                fig.savefig(
                    stream,
                    format="png",
                    metadata={"Title": report["kind"] + " I1 analysis"},
                )
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
