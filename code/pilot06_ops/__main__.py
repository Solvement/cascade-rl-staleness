"""Private pilot package, quote and execution. No Pod provisioning."""

import argparse
import json
from pathlib import Path

from .bundle import pack
from .campaign import run
from .forecast import table


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("estimate")
    build = actions.add_parser("pack")
    build.add_argument("--pool", type=Path, required=True)
    live = actions.add_parser("run")
    live.add_argument("--config", type=Path, required=True)
    live.add_argument("--bundle", type=Path, required=True)
    for cmd in (build, live):
        cmd.add_argument("--analysis", type=Path, required=True)
        cmd.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.action == "estimate":
        result = table()
    elif args.action == "pack":
        result = pack(args.pool, args.analysis, args.output)
    else:
        result = run(
            args.config, args.bundle, args.analysis.resolve(), args.output.resolve()
        )
        print(result)
        return 0 if result == "complete" else 1
    print(json.dumps(result, allow_nan=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
