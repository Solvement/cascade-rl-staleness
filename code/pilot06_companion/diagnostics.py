"""Training rows describe the update about to be made, not the saved policy."""

from itertools import combinations
from math import isclose

from pilot06_analysis.common import file_hash, lines, match, number, read

from .transitions import require


COUNTS = ("clip_upper", "clip_lower", "clip", "ratio_upper", "ratio_lower", "is_cap")
TOKEN_MEANS = (
    "clip_fraction",
    "is_cap_fraction",
    "entropy",
    "ppo_ratio_mean",
    "policy_abs_logp_gap",
    "sampling_abs_logp_gap",
    "is_correction_mean",
    "is_capped_fraction",
)
RESPONSE_MEANS = ("completions/mean_length", "completions/clipped_ratio")


def check_row(row):
    n = row.get("active_tokens")
    for field in ("active_tokens", "dapo_tokens"):
        x = row.get(field)
        require(
            x is None or type(x) is int and 0 < x <= 64 * 2048,
            "bad active-token denominator",
        )
    if row.get("dapo_tokens") is not None and n is not None:
        require(row["dapo_tokens"] == n, "conflicting token counts")
    for name in COUNTS:
        x = row.get(name + "_count")
        require(
            x is None or type(x) is int and 0 <= x <= (n or 64 * 2048),
            "invalid token side count",
        )
        fractions = [name + "_fraction"]
        if name == "clip":
            fractions.append("clip_ratio/region_mean")
        for key in fractions:
            f = row.get(key)
            if f is not None:
                require(number(f) and 0 <= f <= 1, "invalid token fraction")
                if x is not None and n is not None:
                    require(
                        isclose(x / n, f, rel_tol=1e-6, abs_tol=1e-8),
                        "count/fraction mismatch",
                    )
    for side in ("lower", "upper"):
        hit, raw = (
            row.get(prefix + "_" + side + "_count") for prefix in ("clip", "ratio")
        )
        if hit is not None and raw is not None:
            require(hit <= raw, "clip outside ratio tail")
    for prefix in ("clip", "ratio"):
        a, b = (row.get(prefix + "_" + side + "_count") for side in ("lower", "upper"))
        if a is not None and b is not None:
            require(a + b <= (n or 64 * 2048), "overlapping ratio tails")
            if prefix == "clip" and row.get("clip_count") is not None:
                require(a + b == row["clip_count"], "inconsistent clip count")
    for key in (*TOKEN_MEANS, *RESPONSE_MEANS):
        x = row.get(key)
        if x is None:
            continue
        require(number(x) and x >= 0, "invalid diagnostic mean")
        if key in ("completions/clipped_ratio", "is_capped_fraction"):
            require(x <= 1, "invalid response or IS fraction")
        if key == "is_correction_mean":
            require(x <= 3, "invalid capped weight")
        if key == "completions/mean_length":
            require(x <= 2048 and (n is None or x == n / 64), "invalid training length")


def aggregate(rows):
    """Require full field coverage per slice. A logged mean never becomes a count."""
    for row in rows:
        check_row(row)

    def missing(field):
        return sum(r.get(field) is None for r in rows)

    def total(field):
        return None if missing(field) else sum(r[field] for r in rows)

    n = total("active_tokens")
    missing_steps = {
        field: missing(field)
        for field in (
            "active_tokens",
            "dapo_tokens",
            *(name + "_count" for name in COUNTS),
            *TOKEN_MEANS,
            *RESPONSE_MEANS,
        )
        if missing(field)
    }
    counts = {name: total(name + "_count") for name in COUNTS}
    upper, lower = counts["ratio_upper"], counts["ratio_lower"]
    counts["ratio_outside"] = None if None in (upper, lower) else upper + lower
    return dict(
        steps=len(rows),
        active_tokens=n,
        responses=64 * len(rows),
        missing_steps=missing_steps,
        token_counts={
            name: dict(count=x, fraction=x / n if n and x is not None else None)
            for name, x in counts.items()
        },
        token_means={
            key: sum(r[key] * r["active_tokens"] for r in rows) / n
            if n and key not in missing_steps
            else None
            for key in TOKEN_MEANS
        },
        response_means={
            key: total(key) / len(rows) if key not in missing_steps else None
            for key in RESPONSE_MEANS
        },
    )


def training(directory, k, steps, timing=False, orders=None):
    term = read(directory / "terminal.json")
    trace = directory / "metrics.jsonl"
    require(
        file_hash(trace) == term["files"]["metrics.jsonl"], "unbound training metrics"
    )
    rows = list(lines(trace))
    require(len(rows) == steps, "wrong training length")
    for t, r in enumerate(rows, 1):
        expected = {
            key: term[key] for key in ("attempt_id", "stage", "seed", "k", "model_id")
        }
        match(
            r,
            dict(
                expected, step=t, policy_lag=(t - 1) % k, reward_count=64, finite=True
            ),
        )
        if timing:
            match(
                r, dict(kind="TIMING", protocol_id=term["protocol_id"]), optional=True
            )
    exposure = None
    if not timing:
        ids = [group["prompt_id"] for r in rows for group in r["groups"]]
        require(
            len(ids) == steps * 8
            and all(
                type(i) is int and 0 <= i < (1922 if steps == 144 else 14514)
                for i in ids
            ),
            "invalid training prompt coverage",
        )
        if orders is not None:
            orders[directory.name] = set(ids)
        exposure = dict(
            groups=len(ids),
            unique_prompt_ids=len(set(ids)),
            left_truncated_prompts=None,
            left_truncated_input_tokens=None,
        )
    return dict(
        logged_exposure=exposure,
        overall=aggregate(rows),
        by_lag={str(lag): aggregate(rows[lag::k]) for lag in range(k)},
        intervals=[
            dict(first=i + 1, last=i + 8, **aggregate(rows[i : i + 8]))
            for i in range(0, steps, 8)
        ],
    )


def intersections(orders, seeds):
    """Realized in the verified records only. No inference about backward passes."""
    rows = []
    for k in (1, 4):
        for n in range(2, len(seeds) + 1):
            for group in combinations(seeds, n):
                sets = [orders.get(f"I1-k{k}-s{s}") for s in group]
                known = None not in sets
                rows.append(
                    dict(
                        k=k,
                        seeds=list(group),
                        intersection=len(set.intersection(*sets)) if known else None,
                        union=len(set.union(*sets)) if known else None,
                    )
                )
    return rows


def timing_only(root, plan):
    """Only the separate, pre-freeze smoke receipts may identify timing data."""
    result = {}
    for name, stage, k, seed in (
        ("S1", "S1", 1, 100),
        ("I1-k4-s1", "I1", 4, 1),
        ("I1-k1-s1", "I1", 1, 1),
    ):
        directory = root / "smoke" / name
        if (
            name not in plan.get("smoke", {})
            or not (directory / "metrics.jsonl").is_file()
        ):
            result[name] = None
            continue
        term = read(directory / "terminal.json")
        match(
            term,
            dict(
                kind="TIMING",
                stage=stage,
                k=k,
                seed=seed,
                status="complete",
                returncode=0,
            ),
        )
        require(
            file_hash(directory / "terminal.json") == plan["smoke"][name]
            and term["protocol_id"] != plan["protocol_id"],
            "wrong timing receipt",
        )
        result[name] = training(directory, k, 8, timing=True)
    return result
