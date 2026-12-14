"""One foreground operation. No retry, requeue, scheduling or resume."""
import argparse
import json
import os
from pathlib import Path

from .inputs import ROOT, gpu, offline, prepare, require, runtime
from . import workflow as w


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--root", required=True, type=Path)
    commands = p.add_subparsers(dest="action", required=True)
    prep = commands.add_parser("prepare", allow_abbrev=False)
    for name in ("data", "pool", "assets", "model"):
        prep.add_argument("--"+name+"-dir", type=Path)
    for name in ("check", "merge", "bank", "probe"):
        commands.add_parser(name)
    freeze = commands.add_parser("freeze", allow_abbrev=False)
    freeze.add_argument("--pairs", required=True, type=int, choices=(2, 3))
    freeze.add_argument("--schedule", default="full", choices=("full", "sparse"))
    for cmd in ("smoke", "train", "evaluate"):
        command = commands.add_parser(cmd, allow_abbrev=False)
        stages = ["S1", "I1"] + {"smoke": ["eval"], "train": [], "evaluate": ["base"]}[cmd]
        command.add_argument("--stage", required=True, choices=stages)
        command.add_argument("--k", choices=(1, 4), type=int)
        if cmd != "smoke":
            command.add_argument("--seed", choices=(1, 2, 3), type=int)
        if cmd == "evaluate":
            command.add_argument("--step", type=int, choices=range(16, 145, 16))
    archive = commands.add_parser("archive")
    archive.add_argument("--output", type=Path, required=True)
    archive.add_argument("--weights", action="store_true")
    a = p.parse_args(argv)
    if a.action == "freeze" and a.schedule == "sparse" and a.pairs != 2:
        p.error("Sparse evaluation requires exactly two pairs")
    if getattr(a, "stage", None) == "I1":
        if a.k is None or (a.action != "smoke" and a.seed is None) or (a.action == "evaluate" and a.step is None):
            p.error("I1 requires --k, formal --seed and an evaluation --step")
    elif any(getattr(a, x, None) is not None for x in ("k", "seed", "step")):
        p.error("Only I1 accepts k, seed or step")
    return a


def main(argv=None):
    os.umask(0o077)
    a = parse(argv)
    root = a.root.resolve()
    if a.action == "archive":
        return w.archive(root, a.output, a.weights)
    runtime()
    import fcntl
    require(root != ROOT and not root.is_relative_to(ROOT/"cascade")
            and not root.is_relative_to(ROOT/"pilot06"), "Use a separate private run root")
    if a.action == "prepare":
        root.mkdir(parents=True, exist_ok=True)
    with (root/".pilot06.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if a.action == "prepare":
            return prepare(root, a)
        offline(root)
        info = w.check(root)
        if a.action == "check":
            return dict(info, device=gpu())
        if a.action == "freeze":
            return w.freeze(root, info, a.pairs, a.schedule)
        return w.dispatch(root, a, info, lock.fileno())


if __name__ == "__main__":
    print(json.dumps(main(), sort_keys=True, allow_nan=False))
