"""JSON CLI. The input kind must agree with the explicitly chosen source."""

import argparse
import json
from pathlib import Path
import sys

from .b0 import b0
from .e0 import convert, diagnostic
from .inputs import document
from .report import analyze
from .synthetic import fixture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--demo",
        choices=("kl", "k", "dual", "v22", "balanced"),
        help="analyze SYNTHETIC fixture",
    )
    source.add_argument(
        "--emit-fixture",
        choices=("kl", "k", "dual", "v22", "balanced"),
        help="print SYNTHETIC input",
    )
    source.add_argument("--synthetic-input", type=Path)
    source.add_argument("--experiment-input", type=Path)
    source.add_argument(
        "--e0-metrics", type=Path, help="audit one diagnostic metrics JSONL"
    )
    source.add_argument(
        "--e0", type=Path, help="convert an E0 manifest to analysis input"
    )
    source.add_argument(
        "--b0", type=Path, help="summarize a strict B0 campaign manifest"
    )
    parser.add_argument("--output", type=Path, help="new JSON file (default stdout)")
    args = parser.parse_args()
    try:
        if args.e0:
            result = convert(args.e0)
        elif args.e0_metrics:
            result = diagnostic(args.e0_metrics)
        elif args.b0:
            result = b0(args.b0)
        elif args.demo or args.emit_fixture:
            doc = fixture(args.demo or args.emit_fixture)
            result = doc if args.emit_fixture else analyze(doc)
        else:
            path = args.synthetic_input or args.experiment_input
            doc = document(path, keep_nonfinite=True)
            expected = "SYNTHETIC" if args.synthetic_input else "EXPERIMENT"
            if not isinstance(doc, dict) or doc.get("kind") != expected:
                raise ValueError(f"expected {expected} input")
            result = analyze(doc)
        # Show the source label even in a truncated preview of a large report.
        payload = json.dumps(
            {"kind": result["kind"], **result}, allow_nan=False, separators=(",", ":")
        )
        if args.output:
            with args.output.open("x", encoding="utf-8", newline="\n") as f:
                f.write(payload + "\n")
        else:
            sys.stdout.write(payload + "\n")
        if result.get("schema") == "cascade-e0-partial-1":
            sys.exit(1)
    except (OSError, ValueError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
