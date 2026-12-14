"""Read one exported e484 directory. Writes only the chosen new report file."""

import argparse
import json
from pathlib import Path
import sys

from .common import PILOT, Invalid
from .report import analyze


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, required=True, help="local pilot export root"
    )
    parser.add_argument("--gate", action="store_true", help="verify base and S1 only")
    parser.add_argument(
        "--synthetic", action="store_true", help="only labeled synthetic fixtures"
    )
    parser.add_argument("--costs", type=Path, help="external USD by_attempt JSON")
    parser.add_argument(
        "--output", type=Path, help="exclusive new JSON file, default stdout"
    )
    args = parser.parse_args()
    try:
        result = analyze(
            args.root,
            gate_only=args.gate,
            synthetic=args.synthetic,
            costs_path=args.costs,
        )
    except (
        OSError,
        KeyError,
        TypeError,
        AttributeError,
        IndexError,
        ValueError,
        OverflowError,
    ) as exc:
        reason = (
            str(exc)
            if isinstance(exc, Invalid)
            else "missing or malformed archive or costs"
        )
        result = dict(
            schema="pilot06-analysis-v1",
            pilot=PILOT,
            kind="SYNTHETIC" if args.synthetic else "DIAGNOSTIC",
            status="diagnostic",
            passed=None,
            issues=[dict(component="input", reason=reason)],
        )
    try:
        text = json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n"
        if args.output:
            with args.output.open("x", encoding="utf-8", newline="\n") as f:
                f.write(text)
        else:
            sys.stdout.write(text)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if result["status"] == "diagnostic" or args.gate and args.synthetic:
        return 2
    return int(result["status"] == "gate_failed")


if __name__ == "__main__":
    sys.exit(main())
