"""Check public margins, the frozen repeat decision, and hypothetical two-pair power."""
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
from pilot06_fresh.criteria import compare, SIZES


def margins():
    data = json.loads((HERE / "b0/b0-greedy-transitions.json").read_bytes())
    stages = ("SFT", "RLHF", "IFRL", "MathRL")
    totals = [data["stages"][stage]["fixed_count"] for stage in stages]
    n = data["stage_denominator"]
    if n != 541 or totals != [353, 336, 492, 497]:
        raise ValueError("Unexpected 8B margins")
    print("8B greedy percentages", [round(100 * x / n, 3) for x in totals])
    for i, (a, b) in enumerate(zip(stages, stages[1:])):
        row = data["transitions"][a + "_to_" + b]
        gain, loss = row["fixed_gains"], row["fixed_losses"]
        cells = [n - totals[i] - gain, gain, loss, totals[i] - loss]
        if min(cells) < 0 or gain - loss != row["fixed_net"] or gain + cells[3] != totals[i + 1]:
            raise ValueError("Inconsistent transitions")
        print(a, b, "00/01/10/11", cells)


def repeat():
    rows = json.loads((HERE / "pilot-0.6B/cross-gpu-base.json").read_bytes())["tasks"]
    labels = {"ifeval": "IFEval (strict prompt)", "math500": "MATH-500", "ifbench": "IFBench",
              "gsm8k": "GSM8K", "mmlu_redux": "MMLU-Redux (invalid: format mismatch)"}
    if set(rows) != set(labels.values()):
        raise ValueError("Unexpected panels")
    counts = {name: rows[label]["a40_pass"] for name, label in labels.items()}
    result = compare(counts)
    for name, label in labels.items():
        row = rows[label]
        if (row["a5000_pass"], row["n"], row["net"], row["limit"]) != (
            result["old"][name], SIZES[name], result["signed_delta"][name], result["caps"][name]
        ):
            raise ValueError("Mismatch with the frozen comparison")
    if result["passed"] or not compare(dict(counts, ifeval=311))["passed"]:
        raise ValueError("Unexpected gate result")
    print("Observed decision: stop. Synthetic boundary (311): pass.")


def paired_design():
    # For df=1 the null critical value is the 97.5th percentile of a Cauchy.
    c = math.tan(0.475 * math.pi)
    step = 0.001
    grid = [(-10 + (i + 0.5) * step) for i in range(20000)]
    weights = [math.exp(-0.5 * z * z) * step / math.sqrt(2 * math.pi) for z in grid]

    def power(standardized_mean):
        shift = math.sqrt(2) * standardized_mean
        return math.fsum(w * math.erf(abs(z + shift) / (c * math.sqrt(2)))
                         for z, w in zip(grid, weights))

    lo, hi = 0.0, 20.0
    for _ in range(45):
        mid = (lo + hi) / 2
        if power(mid) < 0.80:
            lo = mid
        else:
            hi = mid
    print(f"Design only: c={c:.6f}, mean/SD={hi:.6f}, power at 7.323={power(7.323):.5f}")


if __name__ == "__main__":
    margins()
    repeat()
    paired_design()
