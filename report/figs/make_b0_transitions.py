# Source: results/b0/b0-greedy-transitions.json (fixed letters t/v; greedy aggregate).
import json, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
d = json.load(open(sys.argv[1]))["transitions"]
keys = [("SFT_to_RLHF", "SFT$\\to$RLHF"), ("RLHF_to_IFRL", "RLHF$\\to$IF-RL"), ("IFRL_to_MathRL", "IF-RL$\\to$Math-RL")]
g = [d[k]["fixed_gains"] for k, _ in keys]; l = [d[k]["fixed_losses"] for k, _ in keys]
fig, ax = plt.subplots(figsize=(5.75, 2.04))
y = range(len(keys))
ax.barh(y, g, color="#3a7ca5", label="gained (fail$\\to$pass)")
ax.barh(y, [-v for v in l], color="#c8553d", label="lost (pass$\\to$fail)")
for i in y:
    ax.text(g[i] + 2, i, f"+{g[i]}", va="center", fontsize=9)
    ax.text(-l[i] - 2, i, f"$-${l[i]}", va="center", ha="right", fontsize=9)
    ax.text(212, i, f"net {g[i]-l[i]:+d}", va="center", fontsize=9)
ax.set_yticks(list(y)); ax.set_yticklabels([n for _, n in keys], fontsize=9)
ax.axvline(0, color="k", lw=0.6); ax.set_xlim(-110, 260); ax.invert_yaxis()
ax.set_xlabel("IFEval prompts (of 541)", fontsize=9); ax.tick_params(axis="x", labelsize=8.5)
ax.legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, 1.25), ncol=2, frameon=False)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(sys.argv[2], dpi=240)
print(g, l)
