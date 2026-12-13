"""Independent paired stage-2 sweep for the mechanism follow-up."""

import argparse
import gzip
import json
from pathlib import Path
import time

import torch

from .train import LR, STEPS, bank, stage1, trajectory


SEEDS = range(201, 225)
SETUPS = {"original": (100, False), "second": (200, False), "conflict": (100, True)}
BASE = {f"k{k}": k for k in (1, 2, 4, 8)}
NOCLIP = {"free1": 1, "free8": 8}
SCALED = {f"scaled{k}": k for k in (2, 4, 8)}
EXTENDED = {"k1": 1, "k8": 8, "k32": 32}
EXTENT = 160


def arms(setup):
    if setup == "extended":
        return EXTENDED
    return BASE | NOCLIP | ({"k16": 16} | SCALED if setup == "original" else {})


def run_arm(ref, cache, setup, seed, name):
    k = arms(setup)[name]
    return trajectory(
        ref,
        cache,
        seed,
        name,
        k,
        steps=EXTENT if setup == "extended" else STEPS,
        conflict=setup == "conflict",
        diagnostics=True,
        eps=float("inf") if name in NOCLIP else 0.2,
        lr=LR / k if name in SCALED else LR,
    )


def sweep(dest, extended=False):
    start = time.perf_counter()
    setups = {"extended": SETUPS["original"]} if extended else SETUPS
    for setup, (init, conflict) in setups.items():
        ref, meta = stage1(init, conflict)
        cache = bank(ref)
        if dest:
            print(
                json.dumps(
                    dict(
                        setup=setup,
                        init=init,
                        conflict=conflict,
                        torch=str(torch.__version__),
                        **meta,
                    )
                ),
                file=dest,
            )
        for seed in SEEDS if dest else [101]:
            for name in arms(setup):
                run = run_arm(ref, cache, setup, seed, name)
                if dest:
                    print(
                        json.dumps(dict(setup=setup, **run), allow_nan=False), file=dest
                    )
                else:
                    ps = run["points"]
                    gain = 100 * (max(p["b"] for p in ps) - ps[0]["b"])
                    print(name, "pilot max gain", round(gain, 2))
                    if gain < 3:
                        raise RuntimeError("Pilot gain below 3 pp")
            print(setup, seed, round(time.perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--extended",
        action="store_true",
        help="run separate k=1,8,32 comparison at 160 steps",
    )
    parser.add_argument(
        "--sweep", type=Path, help="new gzip JSONL file (omit for pilot)"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.sweep:
        with gzip.open(args.sweep, "xt", encoding="utf8", compresslevel=5) as dest:
            sweep(dest, args.extended)
    else:
        sweep(None, args.extended)
