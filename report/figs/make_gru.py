"""Draw print-sized GRU figures from the two saved or recomputed analyses."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, BLUE, RUST, JADE = "#16334C", "#2257A4", "#B74719", "#07685F"
plt.rcParams.update({
    "font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.edgecolor": "#CBD5DA", "axes.axisbelow": True,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False,
})


def sweep(data, output):
    fig, ax = plt.subplots(figsize=(6.35, 1.94), layout="constrained")
    gain = data["grid"]
    mid, lo, hi = zip(*data["arms"]["k8"]["by_level"])
    ax.grid(axis="y", color="#DCE4E8")
    ax.axhline(0, color=INK, lw=0.9)
    ax.fill_between(gain, lo, hi, color=BLUE, alpha=0.15, label="Paired 95% interval")
    ax.plot(gain, mid, color=BLUE, marker="o", lw=1.7, ms=5)
    ax.set_xticks(gain, [f"{g:.2f}" for g in gain])
    ax.set_ylabel("A difference (pp)")
    ax.set_xlabel("Matched B gain (pp)")
    ax.set_ylim(-0.12, 2.02)
    ax.legend(loc="upper left")
    fig.savefig(output, dpi=240)
    plt.close(fig)


def clipping(data, output):
    fig, ax = plt.subplots(figsize=(6.35, 2.47), layout="constrained")
    rows = [data["panels"][name]["clipping"] for name in ("original", "second", "conflict")]
    ax.axvline(0, color=INK, lw=1)
    ax.grid(axis="x", color="#DCE4E8")
    for y in (0.5, 1.5):
        ax.axhline(y, color="#DCE4E8", lw=0.8)
    series = [("clipped", "Ratio clipping on", BLUE, "o"), ("unclipped", "Ratio clipping off", RUST, "s"),
              ("interaction", "Interaction", JADE, "D")]
    for off, (key, label, color, marker) in zip((0.23, 0, -0.23), series):
        values = [row[key] for row in rows]
        ax.errorbar([m for m, _, _ in values], [y + off for y in (2, 1, 0)],
                    xerr=[[m-l for m, l, h in values], [h-m for m, l, h in values]],
                    fmt=marker, capsize=3, color=color, ms=5, lw=1.5, label=label)
    ax.set_yticks([2, 1, 0], ["Original", "New S1", "Higher conflict"])
    ax.set_xlim(-0.36, 1.12)
    ax.set_ylim(-0.45, 2.45)
    ax.set_xlabel("Matched A retention contrast (pp)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, borderaxespad=0)
    fig.savefig(output, dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("mechanism", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    sweep(json.loads(args.summary.read_bytes()), args.out / "toy-refresh.png")
    clipping(json.loads(args.mechanism.read_bytes()), args.out / "toy-mechanism.png")
