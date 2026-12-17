"""Check the reference CPU training archive against the loss-control rerun."""
from pathlib import Path
import argparse
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from control.analyze import MODES, SEEDS, canonical, load  # noqa: E402
from evaluate import load_arrays, margin  # noqa: E402


def match_patterns(ref, control, mode):
    """Compare joint correctness patterns after dropping each task's source order."""
    ok = {k: margin(ref[k], ref["y"]) > 0 for k in ("base", "a", "plain")}
    masks = np.stack((~ok["base"].any(-1), ok["a"].all(-1), ok["plain"].all(-1)))
    for task, part in zip(("a", "b"), np.split(masks, 2, axis=-1)):
        subset = control[mode + "_" + task]
        bits = np.stack([subset[key] for key in ("neither", "pg", "pg_pg")])
        if not np.array_equal(canonical(part), canonical(bits)):
            raise ValueError(f"Pattern mismatch for {mode} task {task}")


def match_views(ref, mode, data, features):
    """Optional stronger check, while the private per-view order is still available."""
    from control import compare
    import torch

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train = compare.panel(data, "train")
    ids = sorted(compare.panel(data, "confirm"))
    rows = compare.predict(mode, features, train, ids)
    truth = compare.panel(data, "confirm_truth")
    positions = [i for task in ("a", "b") for i, k in enumerate(ids) if truth[k]["task"] == task]
    if [truth[ids[i]]["y"] for i in positions] != ref["y"].tolist():
        raise ValueError("Unexpected evaluation order.")
    n = 0
    for stage, key in (("base", ()), ("a", ("pg",)), ("plain", ("pg", "pg"))):
        scores = ref[stage]
        winners = np.argmax(scores, axis=-1)
        winners[(scores == scores.max(axis=-1, keepdims=True)).sum(-1) > 1] = -1
        for j, seed in enumerate(SEEDS):
            local = rows[key + (seed,) if key else "frozen"].numpy()[positions]
            if not np.array_equal(winners[j], local):
                raise ValueError(f"Decision mismatch for {mode}, {stage}, seed {seed}")
            n += local.size
            if stage == "base":
                break  # The frozen policy is shared across all three seeds.
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path.home() / "acquired-routing-work"
    parser.add_argument("--cpu", type=Path, default=HERE.parent / "train" / "cpu")
    parser.add_argument("--refit", action="store_true", help="Also retrain on the private caches.")
    parser.add_argument("--data", type=Path, default=root / "data")
    parser.add_argument("--features", type=Path, default=root / "features")
    args = parser.parse_args()
    control = load(HERE / "outcomes.npz")
    for mode in MODES:
        ref = load_arrays(args.cpu / (mode + ".npz"))
        match_patterns(ref, control, mode)
        print(mode, "all joint patterns match after sorting")
        if args.refit:
            n = match_views(ref, mode, args.data, args.features)
            print(mode, n, "paired individual template decisions match")


if __name__ == "__main__":
    main()
