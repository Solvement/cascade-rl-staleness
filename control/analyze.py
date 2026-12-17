"""Verify CPU control aggregates and reproduce paired intervals from anonymous bits."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from scores.paired import compare  # noqa: E402

MODES = ("visible", "hidden")
SEEDS = (101, 202, 303)
METHODS = ("pg", "ce")
KEYS = ("neither", "pg", "ce", "pg_pg", "pg_ce", "ce_pg", "ce_ce")


def canonical(bits):
    """Pool identical outcome patterns and remove any original ordering."""
    columns = bits.reshape(-1, bits.shape[-1])
    return bits[:, :, np.lexsort(columns[::-1])]


def load(path):
    names = {f"{m}_{t}" for m in MODES for t in ("a", "b")}
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != names or len(z.files) != len(names):
            raise ValueError("Unexpected arrays in control outcomes.")
        data = {}
        for name in names:
            bits = z[name]
            if bits.dtype != np.bool_ or bits.shape != (len(KEYS), 3, 800):
                raise ValueError("Expected seven binary outcomes, three seeds and 800 cases.")
            if not np.array_equal(canonical(bits), bits) or not (bits[0] == bits[0, 0]).all():
                raise ValueError("Check canonical ordering and the frozen endpoint.")
            data[name] = dict(zip(KEYS, bits))
        return data


def interval(x, y, cohort=None):
    stat = compare(x, y, cohort, draws=20_000)
    return {k: stat[k] for k in ("effect", "ci", "by_seed")}


def audit(arrays, reference):
    result = {}
    for mode in MODES:
        a, b = arrays[mode + "_a"], arrays[mode + "_b"]
        result[mode] = {}
        for first in METHODS:
            g = a["neither"] & a[first]
            if not g.any(axis=1).all():
                raise ValueError("No acquired cases for a seed.")
            ce, pg = first + "_ce", first + "_pg"
            for key in (ce, pg):
                arms = dict(a_at_a=a[first], b_at_a=b[first], a_at_b=a[key], b_at_b=b[key])
                counts = {name: v.sum(axis=1).tolist() for name, v in arms.items()}
                counts.update(g=g.sum(axis=1).tolist(), lost=(g & ~a[key]).sum(axis=1).tolist())
                runs = [dict(seed=s, **{name: vals[i] for name, vals in counts.items()})
                        for i, s in enumerate(SEEDS)]
                for row in runs:
                    row["g_loss"] = row["lost"] / row["g"]
                mean = {name: float(v.mean()) for name, v in arms.items()}
                mean["g_loss"] = sum(row["g_loss"] for row in runs) / 3
                if dict(mean=mean, runs=runs) != reference[mode][key]:
                    raise ValueError("Incorrect aggregate for " + mode + "/" + key)
            # Both continuations start with exactly the same first-stage decisions.
            result[mode][first] = {
                "A": interval(a[ce], a[pg]),
                "B": interval(b[ce], b[pg]),
                "G_loss": interval(~a[ce], ~a[pg], g),
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=HERE)
    parser.add_argument("--save", action="store_true", help="Write intervals instead of checking them.")
    args = parser.parse_args()
    arrays = load(args.directory / "outcomes.npz")
    reference = json.loads((args.directory / "results.json").read_bytes())
    stats = audit(arrays, reference)
    print("Second-stage CE minus PG, percentage points [95% conditional interval]")
    for mode, arms in stats.items():
        for first, row in arms.items():
            print(mode, first.upper() + " first", " ".join(
                f"{name} {100*v['effect']:+.2f} [{100*v['ci'][0]:+.2f}, {100*v['ci'][1]:+.2f}]"
                for name, v in row.items()))
    path = args.directory / "intervals.json"
    if args.save:
        path.write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n", encoding="utf8")
    elif stats != json.loads(path.read_bytes()):
        raise ValueError("Paired contrasts differ from saved intervals.")


if __name__ == "__main__":
    main()
