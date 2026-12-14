"""Small, print-oriented figures for the toy report."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

COLORS = ["#2257A4", "#14877B", "#9964AB", "#CD4D19"]
MARKERS = ["o", "s", "^", "D"]


def mechanism_plot(panels, path):
    """Pair all estimates on the matching grid for their own comparison."""
    fig, axes = plt.subplots(1, 3, figsize=(10.3, 3.1), layout="constrained")

    def intervals(ax, rows, label, color, marker, offset=0):
        mean, lo, hi = np.array(rows).T
        ax.errorbar(
            np.arange(len(mean)) + offset,
            mean,
            yerr=[mean - lo, hi - mean],
            fmt=marker,
            color=color,
            capsize=3,
            ms=5,
            lw=1.4,
            label=label,
        )

    for ax, title in zip(
        axes, ("PPO clipping at k = 8", "Learning rate", "Longer rollout intervals")
    ):
        ax.set_title(
            title, loc="left", fontsize=11, weight="bold", pad=10, color="#182F42"
        )
        ax.grid(axis="y", color="#e1e6eb")
        ax.axhline(0, color="#44525B", lw=1, ls="--")
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.spines["bottom"].set_color("#ccd4d9")
        ax.tick_params(axis="both", length=0, labelsize=9, pad=6)
        ax.set_axisbelow(True)
        ax.margins(x=0.17, y=0.15)
    axes[0].set_ylabel("Task A retention vs k = 1 (pp)", fontsize=10)
    for j, (field, label) in enumerate(
        [("clipped", "ε = 0.2"), ("unclipped", "No clip")]
    ):
        intervals(
            axes[0],
            [panels[n]["clipping"][field] for n in ("original", "second", "conflict")],
            label,
            COLORS[j * 3],
            MARKERS[j * 3],
            0.2 * j - 0.1,
        )
    axes[0].set_xticks(range(3), ["Original", "New S1", "Conflict"])
    for j, (prefix, label) in enumerate([("k", "Fixed"), ("scaled", "Fixed / k")]):
        intervals(
            axes[1],
            [
                panels["scaled"]["arms"][prefix + str(k)]["retention_vs_k1"]
                for k in (2, 4, 8)
            ],
            label,
            COLORS[j],
            MARKERS[j],
            0.2 * j - 0.1,
        )
    axes[1].set_xticks(range(3), ["k = 2", "k = 4", "k = 8"])
    for j, (panel, k, label) in enumerate(
        [("k16", 16, "144 steps"), ("extended", 32, "160 steps")]
    ):
        intervals(
            axes[2],
            [panels[panel]["arms"][f"k{n}"]["retention_vs_k1"] for n in (8, k)],
            label,
            COLORS[j * 2],
            MARKERS[j * 2],
            2.3 * j,
        )
    axes[2].axvline(1.65, color="#ccd4d9", lw=1)
    axes[2].set_xticks([0, 1, 2.3, 3.3], ["k = 8", "16", "k = 8", "32"])
    for ax in axes:
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.12),
            frameon=False,
            fontsize=9,
            ncol=2,
            columnspacing=0.6,
            handletextpad=0.4,
        )
    fig.savefig(path, dpi=210)
    plt.close(fig)


def plots(out, report, rows, losses):
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#ccd4d9",
            "axes.axisbelow": True,
            "ytick.major.size": 0,
            "text.color": "#182F42",
            "axes.labelcolor": "#182F42",
            "legend.frameon": False,
        }
    )
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.5, 3.5), layout="constrained")
    gain = report["grid"]
    for ax in (left, right):
        ax.grid(axis="y", color="#E1E6EB")
        ax.set_xlabel("Task B gain (pp)")
        ax.set_xticks(gain, [f"{g:.1f}" for g in gain])
        ax.yaxis.set_major_locator(MaxNLocator(6))
    for j, k in enumerate((1, 2, 4, 8)):
        left.plot(
            gain,
            100 * report["s1"]["a"] - losses[:, j].mean(0),
            marker=MARKERS[j],
            ms=5,
            lw=1.6,
            color=COLORS[j],
            label=f"k = {k}",
        )
    left.legend(loc="lower left", ncol=2, fontsize=9)
    left.set_ylabel("Task A reward (%)")
    left.set_title("Retention at matched gain", loc="left", weight="bold")
    gap, lo, hi = np.array(report["arms"]["k8"]["by_level"]).T
    right.axhline(0, color="#44525B", lw=1, ls="--")
    right.plot(gain, gap, marker="D", ms=5, color=COLORS[3])
    right.fill_between(gain, lo, hi, color=COLORS[3], alpha=0.16, label="Paired 95% CI")
    right.set_title("Difference in retention", loc="left", weight="bold")
    right.set_ylabel("k = 8 minus k = 1 (pp)")
    right.legend(loc="best", fontsize=9)
    fig.savefig(out / "retention.png", dpi=210)
    plt.close(fig)
    if "fits" not in report["h2"]:
        return
    fig, ax = plt.subplots(figsize=(5.7, 3.65), layout="constrained")
    ax.grid(axis="y", color="#E1E6EB")
    for j, k in enumerate((1, 2, 4, 8)):
        x, y = np.array([[r["x"], r["y"]] for r in rows if r["k"] == k]).T
        ax.scatter(
            x,
            y,
            marker=MARKERS[j],
            s=28,
            color=COLORS[j],
            alpha=0.78,
            edgecolors="white",
            linewidths=0.4,
            label=f"k = {k}",
        )
    fit = report["h2"]["fits"]["kl"]
    a, b = fit["coef"]
    xs = [r["x"] for r in rows]
    grid = np.linspace(min(xs), max(xs))
    ax.plot(
        grid, a + b * grid, color="#132D43", lw=1.6, label=f"OLS   R² = {fit['r2']:.2f}"
    )
    ax.set_xlabel("Mean forward KL on Task A (nats per token)")
    ax.set_ylabel("Mean Task A loss (pp)")
    ax.set_title("Forgetting at matched gain", loc="left", weight="bold")
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize=9)
    fig.savefig(out / "kl.png", dpi=210)
    plt.close(fig)
