"""The e352 exception is for one exact draw ledger and ordered input. No re-filtering."""
from hashlib import sha256
import json


def descriptor():
    return dict(revision="e352", eligible_count=1922, batch_prompts=8,
                filter_sha256="a59eb60951f9d9151c2437c99247e3d7b1d9162bfc1dc4a8e8ccea0852556e8a",
                pool_sha256="e607fd8dd450dd38d1a40609bee8603bc455e9e61010f616e2cc8bd92e906351")


SUMMARY = "28c22c1ebf568d431c06a4d1bcd30ee6becca2d9c57da6216178cb44c36f6972"
TRAIN = "446100da41fbda621a96d7f0af82616a00b6b5a4e4cb5bc80d14aaf6a8181172"
COMPLETE = 1922 // 64 * 64


def check_pool(p):
    expected = descriptor()
    if json.dumps(p.get("math_pool"), sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError("Require the exact e352 math_pool descriptor")
    for k, v in dict(expected, batch=8, data_sha256=expected["pool_sha256"]).items():
        if k in p and (type(p[k]) is not type(v) or p[k] != v):
            raise ValueError(f"Conflicting e352 field {k}")


def verify(data, *, batch, steps, revision):
    if (revision != "e352" or type(batch) is not int or batch != 8 or type(steps) is not int
            or steps not in (16, 48, 144) or steps * batch > COMPLETE or data.name != "math_filtered.jsonl"):
        raise ValueError("Unexpected e352 inputs or batch schedule")
    meta = descriptor()
    for path, expected in ((data, meta["pool_sha256"]),
                           (data.with_suffix(".decisions.jsonl"), meta["filter_sha256"]),
                           (data.with_suffix(".summary.json"), SUMMARY),
                           (data.parent / "math_train.jsonl", TRAIN)):
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"e352 hash mismatch for {path.name}")
    return meta


def check_run(args, p):
    if args.stage == "G0":
        if (args.steps != 16 or args.k not in (1, 8) or args.seed != 42 or args.repeat or args.beta
                or args.full or args.save_steps != 8 or args.length != 2048 or args.learning_rate != 1e-5):
            raise ValueError("Expected paired G0 endpoints at the frozen settings")
    else:
        check_pool(p)
        if args.stage != "P1" and p.get("design") != "balanced":
            raise ValueError("e352 requires the complete balanced protocol")
    return verify(args.data, batch=args.batch, steps=args.steps, revision=args.pool_revision)


def order(seed):
    """The first epoch, in zero-based positions of the hash-pinned JSONL."""
    import torch
    if type(seed) is not int:
        raise ValueError("Integer sampler seed required")
    return torch.randperm(1922, generator=torch.Generator().manual_seed(seed)).tolist()[:COMPLETE]


def prompts(indices, step, *, repeat=False):
    start = 8 * (step // 8 if repeat else step)
    return indices[start:start+8]
