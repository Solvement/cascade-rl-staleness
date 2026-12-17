"""Small, reproducible table for both cached-feature CPU reruns."""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))


def compact(path):
    from evaluate import calculate, load_arrays

    report, _ = calculate(load_arrays(path))
    sweep = report["frontier"]["shared"]
    return {
        "seeds": report["seeds"],
        "g": report["g"],
        "g_strict": report["g_strict"],
        "thresholds": sweep["threshold_count"],
        "thresholds_passing_both": sweep["passes"]["AB"],
        "arms": {
            arm: {
                "A": round(data["old"]["accuracy"], 6),
                "B": round(data["new"]["accuracy"], 6),
                "loss_G": round(data["G"]["avg"], 6),
                "loss_strict": round(data["strict"]["avg"], 6),
                "pass_all": data.get("pass_all"),
            }
            for arm, data in report["arms"].items()
        },
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, default=HERE / "cpu", help="directory of score arrays")
    cli.add_argument("--verify", action="store_true", help="compare to archived CPU summary")
    args = cli.parse_args()
    result = {name: compact(args.input / f"{name}.npz") for name in ("visible", "hidden")}
    if args.verify:
        expected = json.loads((HERE / "cpu" / "summary.json").read_text(encoding="utf8"))
        if result != expected:
            raise ValueError("Scores differ from the CPU rerun. Check inputs and environment.")
        print("Verified both CPU summaries.")
    else:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
