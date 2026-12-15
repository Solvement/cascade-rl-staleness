"""Build Figure 4 from non-overlapping blocks of eight S1 updates."""
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

with Path(sys.argv[1]).open(encoding="ascii", newline="") as src:
    rows = list(csv.DictReader(src))
if [int(r["step"]) for r in rows] != list(range(1, 97)):
    raise ValueError("Expected one complete run of 96 steps")

ends = range(8, 97, 8)
fig, axes = plt.subplots(1, 2, figsize=(6.3, 1.57))
fig.subplots_adjust(left=.083, right=.99, bottom=.26, top=.8, wspace=.255)
for ax, col, title, color, ymax in zip(
    axes, ("rewarded", "truncated"), ("A   Earned training reward", "B   Reached generation limit"),
    ("#12645f", "#aa492c"), (1, .1)
):
    fractions = [sum(int(r[col]) for r in rows[end-8:end]) / 512 for end in ends]
    ax.plot(ends, fractions, color=color, linewidth=1.4, marker="o", markersize=3.4)
    ax.set_title(title, loc="left", fontsize=9.5, color="#16334c", weight="bold", pad=4)
    ax.set_ylim(0, ymax)
    ax.set_yticks([0, ymax/2, ymax])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xticks([8, 24, 48, 72, 96])
    ax.set_xlabel("Last update in block", fontsize=8, labelpad=1)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d6dfe3", lw=.65)
    ax.tick_params(axis="both", labelsize=8, length=0, pad=2)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#b5c8ca")
    if max(fractions) > ymax:
        raise ValueError("Figure scale would clip data")
fig.savefig(sys.argv[2], dpi=300, facecolor="white")
