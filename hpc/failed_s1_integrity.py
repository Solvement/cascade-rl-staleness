"""Read-only artifact checks for 76343. Never a promotion or resume path."""
import argparse
import json
from pathlib import Path

from hpc.s1_inventory import inspect


def verify(run, sealed, base):
    return dict(inspect(run, sealed, base, "76343"), purpose="FAILED_DIAGNOSTIC_ONLY")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    args = parser.parse_args()
    sealed = Path("runs/76343-history-96")
    result = verify(Path("runs/v22-S1-k1-s100-b8"), sealed, args.base)
    with (sealed/"integrity.json").open("x") as out:
        json.dump(result, out, sort_keys=True, indent=2)
        out.write("\n")
