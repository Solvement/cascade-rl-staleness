"""Compare an isolated S1 replay against the uninterrupted run, with no raw text in the report."""
import argparse
import json
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from hpc.summarize import audit


def equal(left, right):
    if type(left) is not type(right):
        return False
    if isinstance(left, torch.Tensor):
        return left.dtype == right.dtype and torch.equal(left, right)
    if isinstance(left, np.ndarray):
        return left.dtype == right.dtype and np.array_equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(equal(left[k], right[k]) for k in left)
    if isinstance(left, (tuple, list)):
        return len(left) == len(right) and all(equal(a, b) for a, b in zip(left, right))
    return left == right


def prefix(root, name, limit):
    with (root / name).open(encoding="utf-8") as f:
        return [json.loads(line) for line in islice(f, limit)]


def compare(src, dst):
    def load(root, name):
        path = root / "checkpoint-16" / name
        if name.endswith(".safetensors"):
            return load_file(str(path))
        # Both inputs are private checkpoints from these two trusted runs.
        return torch.load(path, map_location="cpu", weights_only=name != "rng_state.pth")

    a, b = [prefix(r, "metrics.jsonl", n) for r, n in ((src, 16), (dst, 17))]
    x, y = [prefix(r, "reward_samples.jsonl", n) for r, n in ((src, 1024), (dst, 1025))]
    if len(a) != 16 or len(b) != 16 or len(x) != 1024 or len(y) != 1024:
        raise ValueError("Incomplete or duplicated trace")
    for rows, samples in ((a, x), (b, y)):
        audit(rows, 1, batch=8, samples=samples)
    event = json.loads((dst / "execution.json").read_bytes())
    if (event["status"] != "complete" or Path(event["resume"]).resolve() != (dst / "checkpoint-8").resolve()
            or event["steps"] != 16 or a[:8] != b[:8] or x[:512] != y[:512]):
        raise ValueError("Invalid replay origin")
    trace = {k: all(l[k] == r[k] for l, r in zip(a[8:], b[8:])) for k in
             ("groups", "step", "learning_rate", "policy_lag", "reuse", "dapo_tokens", "grad_norm",
              "reward_sum", "reward_count", "dapo_loss", "loss")}
    state = {name: equal(load(src, name), load(dst, name)) for name in
             ("adapter_model.safetensors", "scheduler.pt", "rng_state.pth", "cascade_rollout.pt", "optimizer.pt")}
    return dict(origin=8, endpoint=16, steps=8, trace=trace, state=state, same_samples=x == y,
                sample_mismatches=sum(l != r for l, r in zip(x, y)),
                exact=all(trace.values()) and all(state.values()) and x == y)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    args = parser.parse_args()
    result = compare(args.src, args.dst)
    print(json.dumps(result, sort_keys=True))
    report = args.dst / "comparison.json"
    if report.exists():
        if result != json.loads(report.read_bytes()):
            raise ValueError("Replay result changed")
    else:
        with report.open("x") as out:
            json.dump(result, out, sort_keys=True)
