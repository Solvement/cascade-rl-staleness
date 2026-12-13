"""JSON CLI. The input kind must agree with the explicitly chosen source."""

import argparse
import json
from pathlib import Path
import sys

from .b0 import b0, rescore
from .e0 import convert, diagnostic, s1_gate
from .inputs import document
from .report import analyze
from .synthetic import fixture
from .pool_exchange import audit_file
from .s1 import add_source_args, source_files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_source_args(parser)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--demo",
        choices=("kl", "k", "dual", "v22", "balanced", "e352"),
        help="analyze SYNTHETIC fixture",
    )
    source.add_argument(
        "--emit-fixture",
        choices=("kl", "k", "dual", "v22", "balanced", "e352"),
        help="print SYNTHETIC input",
    )
    source.add_argument("--synthetic-input", type=Path)
    source.add_argument("--experiment-input", type=Path)
    source.add_argument(
        "--pilot-merge",
        type=Path,
        help="audit P1 continuity against a verified merge before the main freeze",
    )
    source.add_argument(
        "--pool-audit", type=Path, help="check de-identified e352 traces only"
    )
    source.add_argument(
        "--e0-metrics", type=Path, help="audit one diagnostic metrics JSONL"
    )
    source.add_argument(
        "--e0", type=Path, help="convert an E0 manifest to analysis input"
    )
    source.add_argument(
        "--b0", type=Path, help="summarize a strict B0 campaign manifest"
    )
    source.add_argument(
        "--ifeval-rescore",
        type=Path,
        help="check an e440 archive summary against originals",
    )
    source.add_argument(
        "--s1-gate", type=Path, help="merged S1 formal evaluation summary.json"
    )
    parser.add_argument(
        "--s1-merge", type=Path, help="verified S1 merge.json for --s1-gate"
    )
    parser.add_argument("--output", type=Path, help="new JSON file (default stdout)")
    args = parser.parse_args()
    try:
        if args.ifeval_rescore:
            if args.archive or not args.ifeval_originals:
                parser.error("e440 requires --ifeval-originals and no --archive")
            result = rescore(
                args.ifeval_rescore, args.ifeval_originals, args.ifeval_protocol
            )
        elif args.s1_gate:
            if args.archive or not args.s1_merge:
                parser.error(
                    "--s1-gate requires --s1-merge and current formal evidence"
                )
            result = s1_gate(
                args.s1_gate, args.s1_merge, source_files(args, args.s1_gate)
            )
        elif args.e0:
            result = convert(args.e0, s1_files=source_files(args, args.e0))
        elif args.pilot_merge:
            from .continuity import pilot_audit

            result = pilot_audit(args.pilot_merge, source_files(args, args.pilot_merge))
        elif args.pool_audit:
            result = audit_file(document(args.pool_audit))
        elif args.e0_metrics:
            result = diagnostic(args.e0_metrics)
        elif args.b0:
            result = b0(args.b0, protocol=args.ifeval_protocol, archive=args.archive)
        elif args.demo or args.emit_fixture:
            doc = fixture(args.demo or args.emit_fixture)
            result = doc if args.emit_fixture else analyze(doc)
        else:
            path = args.synthetic_input or args.experiment_input
            doc = document(path, keep_nonfinite=True)
            expected = "SYNTHETIC" if args.synthetic_input else "EXPERIMENT"
            if args.archive and args.experiment_input:
                expected = "HISTORICAL"
                if doc.get("kind") == "EXPERIMENT":
                    doc["kind"] = expected
            if not isinstance(doc, dict) or doc.get("kind") != expected:
                raise ValueError(f"expected {expected} input")
            result = analyze(doc, s1_files=source_files(args, args.experiment_input))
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
