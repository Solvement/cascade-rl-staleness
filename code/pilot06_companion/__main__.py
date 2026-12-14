"""Summarize verified local pilot exports without modifying the primary report."""

import argparse
import json
from pathlib import Path
import sys
import tarfile
import zlib

from .report import build
from .transitions import Rejected, require


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", required=True, type=Path, help="local exported results"
    )
    parser.add_argument(
        "--main", required=True, type=Path, help="existing pilot06 analysis JSON"
    )
    parser.add_argument(
        "--base-comparison",
        type=Path,
        help="new-machine receipt, required outside fixtures",
    )
    parser.add_argument(
        "--synthetic", action="store_true", help="only labelled synthetic exports"
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="new aggregate file outside the export, defaults to stdout",
    )
    parser.add_argument(
        "--prefix-main", type=Path, help="earlier verified partial main table"
    )
    parser.add_argument(
        "--prefix-archive",
        type=Path,
        help="independently pinned weight-inclusive tar.gz for earlier pairs",
    )
    parser.add_argument(
        "--prefix-sha256", help="independently frozen full archive byte SHA-256"
    )
    light = parser.add_argument_group(
        "Separate post-hoc light diagnostic, no weight verification"
    )
    light.add_argument("--light-root", type=Path, help="earlier received directory")
    light.add_argument(
        "--light-main", type=Path, help="corresponding earlier partial main table"
    )
    light.add_argument(
        "--light-archive", type=Path, help="independently pinned earlier light tar.gz"
    )
    light.add_argument(
        "--light-sha256", help="independently frozen light archive byte SHA-256"
    )
    args = parser.parse_args(argv)
    try:
        result = build(
            args.root,
            args.main,
            synthetic=args.synthetic,
            comparison=args.base_comparison,
            prefix_main=args.prefix_main,
            prefix_archive=args.prefix_archive,
            prefix_sha256=args.prefix_sha256,
            light_root=args.light_root,
            light_main=args.light_main,
            light_archive=args.light_archive,
            light_sha256=args.light_sha256,
        )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        AttributeError,
        ArithmeticError,
        EOFError,
        tarfile.TarError,
        zlib.error,
    ) as exc:
        reason = (
            str(exc)
            if isinstance(exc, Rejected)
            else "missing, invalid or inconsistent evidence"
        )
        result = dict(
            schema="pilot06-companion-v1",
            kind="SYNTHETIC" if args.synthetic else "OFFLINE",
            status="rejected",
            reason=reason,
        )
    try:
        data = (
            json.dumps(result, allow_nan=False, sort_keys=True, separators=(",", ":"))
            + "\n"
        )
        if args.output:
            require(
                not any(
                    folder and args.output.resolve().is_relative_to(folder.resolve())
                    for folder in (args.root, args.light_root)
                ),
                "inside export",
            )
            with args.output.open("x", encoding="utf8", newline="\n") as f:
                f.write(data)
        else:
            sys.stdout.write(data)
    except (OSError, ValueError):
        print("Cannot write new companion summary outside export.", file=sys.stderr)
        return 2
    return 0 if result["status"] == "complete" else 2


if __name__ == "__main__":
    sys.exit(main())
