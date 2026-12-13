"""e352 audit of de-identified, consumed prompt groups. Never open prompt text."""

from functools import lru_cache
from hashlib import sha256
from itertools import combinations, product
import json

import numpy as np

from .inputs import require, sha
from .prediction import BALANCED_SEEDS, KS

EXPORT = "cascade-balanced-e352-1"
EXCHANGE = "cascade-pool-e352-1"
N, B, WIDTH = 1922, 8, 8
BLOCK = B * max(KS)
USABLE = N // BLOCK * BLOCK
STEPS = {"G0": 16, "P1": 48, "I1": 144, "I2": 144, "R": 144}
# Byte digests from 85f9775:docs/g0/76348-draws.json, independently pinned.
POOL = {
    "revision": "e352",
    "eligible_count": N,
    "batch_prompts": B,
    "filter_sha256": "a59eb60951f9d9151c2437c99247e3d7b1d9162bfc1dc4a8e8ccea0852556e8a",
    "pool_sha256": "e607fd8dd450dd38d1a40609bee8603bc455e9e61010f616e2cc8bd92e906351",
}
PILOT = [("P1", k, s) for k in (1, 8) for s in (101, 102)]
MAIN = [("I1", k, s) for k in KS for s in BALANCED_SEEDS]
CONTROLS = [(stage, 8, s) for stage in ("I2", "R") for s in (1, 2)]
CELLS = PILOT + MAIN + CONTROLS


def digest(items):
    return sha256(
        json.dumps(items, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def check_pool(pool, *sources):
    """Even a rehashed protocol cannot choose a different cohort."""
    require(
        isinstance(pool, dict) and digest(pool) == digest(POOL),
        "invalid e352 math_pool or file digest",
    )
    aliases = {
        "data_sha256": "pool_sha256",
        "output_sha256": "pool_sha256",
        "decisions_sha256": "filter_sha256",
        "batch": "batch_prompts",
        **{k: k for k in POOL},
    }
    for source in sources:
        if "math_pool" in source:
            require(
                digest(source["math_pool"]) == digest(POOL), "math_pool disagreement"
            )
        for field, key in aliases.items():
            if field in source:
                require(
                    type(source[field]) is type(POOL[key])
                    and source[field] == POOL[key],
                    f"e352 {field} mismatch",
                )


@lru_cache(maxsize=16)
def permutation(seed):
    """Epoch 0 CPU randperm for this small pool, checked against the producer."""
    # The full pool is shuffled before dropping a two-row tail. RandomState
    # supplies MT19937 words. NumPy's own permutation uses a different shuffle.
    order = list(range(N))
    words = np.random.RandomState(seed).randint(0, 2**32, size=N - 1, dtype=np.uint32)
    for i, word in enumerate(words):
        j = i + int(word) % (N - i)
        order[i], order[j] = order[j], order[i]
    return tuple(order)


def field_int(obj, key, expected):
    require(type(obj.get(key)) is int and obj[key] == expected, f"bad pool {key}")


def group_fields(row):
    """Project only the logged group indices and exact group counts from E0."""
    fields = {
        key: row[key]
        for key in ("prompt_groups", "active_groups", "frac_reward_zero_std")
        if key in row
    }
    if "groups" not in row:
        return fields
    groups = row["groups"]
    require(
        isinstance(groups, list) and len(groups) == B, "expected eight prompt groups"
    )
    ids = []
    for i, group in enumerate(groups):
        require(isinstance(group, dict), "invalid E0 group")
        start = row["generation_policy_step"] if row["repeat"] else row["step"] - 1
        require(type(start) is int, "bad generation step")
        index = start * B + i
        field_int(group, "group_id", index)
        exposures = group.get("exposure_ids")
        require(
            exposures == list(range(index * WIDTH, (index + 1) * WIDTH))
            and all(type(x) is int for x in exposures),
            "bad E0 group exposures",
        )
        ids.append(group.get("prompt_id"))
    fields["prompt_ids"] = ids
    require(
        "prompt_ids" not in row or digest(row["prompt_ids"]) == digest(ids),
        "conflicting prompt IDs",
    )
    return fields


def key_of(run):
    require(isinstance(run, dict), "invalid pool run")
    key = (run.get("stage"), run.get("k"), run.get("seed"))
    stage, k, seed = key
    require(
        type(k) is int
        and type(seed) is int
        and (key in CELLS or (stage == "G0" and k in (1, 8) and seed == 42)),
        "invalid pool cell",
    )
    return key


def zero_counts(groups):
    # The denominator is measured fresh groups only. A missing numerator stays null.
    denominator = len(groups) * B
    known = bool(groups) and None not in groups
    zeros = denominator - sum(groups) if known else None
    return dict(
        zero_groups=zeros,
        generated_groups=denominator if groups else None,
        fraction=zeros / denominator if known else None,
    )


def trace(run, key):
    stage, k, seed = key
    repeat = stage == "R"
    terminal = run.get("status")
    require(
        terminal in ("complete", "crashed", "nonfinite", "incomplete"),
        "invalid pool status",
    )
    rows = run.get("observations", [])
    require(isinstance(rows, list) and len(rows) <= STEPS[stage], "invalid pool length")
    stream, fresh, missing = [], [], set()
    initial, later, consumed = [], [], []
    expected = permutation(seed)
    for i, row in enumerate(rows):
        require(isinstance(row, dict), "invalid pool observation")
        for field in ("stage", "k", "seed", "model_id", "kind"):
            if field in row:
                require(
                    type(row[field]) is type(run.get(field))
                    and row[field] == run[field],
                    "pool observation identity mismatch",
                )
        field_int(row, "step", i + 1)
        generated = i - i % k
        reuse = i % k + 1 if repeat else 1
        field_int(row, "generation_policy_step", generated)
        field_int(row, "reuse", reuse)
        ids = row.get("prompt_ids")
        if ids is None:
            missing.add("prompt_ids")
        else:
            require(
                isinstance(ids, list)
                and len(ids) == B
                and all(type(x) is int and 0 <= x < N for x in ids),
                "invalid pool prompt IDs",
            )
            start = (i // k if repeat else i) * B
            require(
                tuple(ids) == expected[start : start + B],
                f"{key} step {i + 1}: prompt order or repetition mismatch",
            )
            stream.extend(ids)
            if reuse == 1:
                fresh.extend(ids)
        active = row.get("active_groups")
        if "prompt_groups" in row:
            field_int(row, "prompt_groups", B)
        else:
            missing.add("prompt_groups")
        if active is None:
            missing.add("active_groups")
        else:
            require(type(active) is int and 0 <= active <= B, "invalid active_groups")
        if "frac_reward_zero_std" in row:
            frac = row["frac_reward_zero_std"]
            require(
                type(frac) in (float, int)
                and 0 <= frac <= 1
                and (active is None or frac == (B - active) / B),
                "inconsistent zero group fraction",
            )
        consumed.append(active if "prompt_groups" in row else None)
        if reuse == 1:
            (initial if generated == 0 else later).append(consumed[-1])
        elif active is not None and rows[generated].get("active_groups") is not None:
            require(
                active == rows[generated]["active_groups"],
                "R reused group counts changed",
            )
    if len(rows) != STEPS[stage] and terminal == "complete":
        missing.add("steps")
    if not rows:
        missing.add("observations")
    actual = stream if rows and "prompt_ids" not in missing else None
    stated = run.get("order_sha256")
    if stated is None:
        missing.add("order_sha256")
    else:
        require(
            sha(stated) and (actual is None or stated == digest(actual)),
            "bad order_sha256",
        )
    if actual is not None:
        require(len(set(fresh)) == len(fresh) <= USABLE, "duplicate fresh prompt")
    status = (
        "unknown"
        if missing
        else "complete"
        if terminal == "complete"
        else "failed_prefix"
    )
    summary = dict(
        status=status,
        terminal=terminal,
        reason=run.get("reason", terminal) if terminal != "complete" else None,
        expected_steps=STEPS[stage],
        observed_steps=len(rows),
        missing=sorted(missing),
        consumed_prompts=len(stream) if actual is not None else None,
        fresh_prompts=len(fresh) if actual is not None else None,
        order_sha256=digest(actual) if actual is not None else None,
        fresh_ids_sha256=digest(fresh) if actual is not None else None,
        initial=zero_counts(initial),
        updated=zero_counts(later),
        consumed=zero_counts(consumed),
    )
    return summary, fresh if actual is not None and stated is not None else None


def name(key):
    return "%s-k%d-s%d" % key


def audit(exchange):
    """Report intersections from actual streams. Never substitute a permutation."""
    require(
        isinstance(exchange, dict)
        and exchange.get("schema") == EXCHANGE
        and exchange.get("kind") in ("SYNTHETIC", "EXPERIMENT")
        and sha(exchange.get("model_id"))
        and isinstance(exchange.get("runs"), list),
        "invalid e352 exchange",
    )
    pool = exchange.get("math_pool")
    check_pool(pool, exchange)
    traces, streams = {}, {}
    for run in exchange["runs"]:
        key = key_of(run)
        require(key not in streams, "duplicate pool cell")
        require(
            run.get("model_id") == exchange["model_id"]
            and run.get("data_sha256") == pool["pool_sha256"]
            and run.get("kind", exchange["kind"]) == exchange["kind"],
            "pool model, kind or data mismatch",
        )
        check_pool(pool, run)
        traces[name(key)], streams[key] = trace(run, key)
    return summarize(exchange["kind"], exchange["model_id"], traces, streams)


def summarize(kind, model_id, traces, streams):
    missing = [name(key) for key in CELLS if key not in streams]
    if not any(key[:2] == ("G0", 8) for key in streams):
        missing.append("G0-k8")

    def paired(stage, seed):
        keys = [(stage, k, seed) for k in (KS if stage == "I1" else (1, 8))]
        parts = [streams.get(key) for key in keys]
        if None in parts:
            return None
        size = min(map(len, parts))
        common = parts[0][:size]
        require(all(part[:size] == common for part in parts), "unpaired prompt streams")
        if stage == "I1":
            for control in ("I2", "R"):
                part = streams.get((control, 8, seed))
                if part is not None:
                    n = min(size, len(part))
                    require(part[:n] == common[:n], "unpaired control stream")
        return common, all(traces[name(key)]["status"] == "complete" for key in keys)

    main = {s: paired("I1", s) for s in BALANCED_SEEDS}
    pilot = {s: paired("P1", s) for s in (101, 102)}

    def overlap(left, right, a, b):
        item = dict(seeds=[a, b], status="unknown", intersection=None)
        if left is not None and right is not None:
            x, y = left[0], right[0]
            item.update(
                status="complete" if left[1] and right[1] else "prefix",
                lengths=[len(x), len(y)],
                intersection=len(set(x) & set(y)),
            )
        return item

    complete = not missing and all(t["status"] == "complete" for t in traces.values())
    return dict(
        kind=kind,
        schema="cascade-pool-audit-e352-1",
        math_pool=POOL.copy(),
        status="complete" if complete else "incomplete",
        missing=missing,
        original_gate_passed=False,
        original_minimum=3000,
        batch_rule_amended=True,
        nominal=N,
        block_prompts=BLOCK,
        complete_prompts=USABLE,
        model_id=model_id,
        runs=traces,
        i1_intersections=[
            overlap(main[a], main[b], a, b) for a, b in combinations(main, 2)
        ],
        p1_i1_intersections=[
            overlap(pilot[a], main[b], a, b) for a, b in product(pilot, main)
        ],
    )
