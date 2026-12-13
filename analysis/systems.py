"""M6 accounting on observed, deduplicated training updates only."""

from collections import defaultdict
from math import fsum, isfinite, isclose

from .inputs import require

SIDES = ("clip_upper", "clip_lower", "ratio_upper", "ratio_lower", "is_cap")
COUNTS = tuple(name + "_count" for name in SIDES)
FRACTIONS = (
    "clip_fraction",
    "clip_upper_fraction",
    "clip_lower_fraction",
    "is_capped_fraction",
    "ratio_upper_fraction",
    "ratio_lower_fraction",
    "is_cap_fraction",
)
OPTIONAL = FRACTIONS + ("generated_tokens", "generation_seconds")


def diagnostics(row):
    fields = {key: row[key] for key in OPTIONAL if row.get(key) is not None}
    for key, value in fields.items():
        require(
            type(value) in (int, float)
            and isfinite(value)
            and value >= 0
            and (key not in FRACTIONS or value <= 1)
            and (key != "generated_tokens" or type(value) is int),
            f"invalid {key}",
        )
    if "clip_count" in row or any(key in row for key in COUNTS):
        n = row.get("active_tokens")
        require(type(n) is int and n > 0, "missing active-token denominator")
        for key, name in zip(COUNTS, SIDES, strict=True):
            count = row.get(key)
            fraction = name + "_fraction"
            require(
                type(count) is int
                and 0 <= count <= n
                and fraction in fields
                and isclose(fields[fraction], count / n, abs_tol=1e-12, rel_tol=1e-10),
                f"invalid M6 {key}",
            )
            fields[key] = count
        require(
            fields["clip_upper_count"] <= fields["ratio_upper_count"]
            and fields["clip_lower_count"] <= fields["ratio_lower_count"]
            and fields["ratio_upper_count"] + fields["ratio_lower_count"] <= n,
            "inconsistent active-token sides",
        )
        if "clip_count" in row:
            require(
                type(row["clip_count"]) is int
                and row["clip_count"]
                == fields["clip_upper_count"] + fields["clip_lower_count"],
                "inconsistent clip count",
            )
            fields["clip_count"] = row["clip_count"]
    total, upper, lower = (fields.get(k) for k in FRACTIONS[:3])
    if None not in (total, upper, lower):
        require(
            isclose(upper + lower, total, rel_tol=1e-6, abs_tol=1e-8),
            "inconsistent clip sides",
        )
    return fields


def systems(rows, wall_seconds):
    """Keep missing fields null rather than changing the denominator within a lag."""
    if not rows:
        return dict(status="unavailable")
    groups = defaultdict(list)
    for row in rows:
        diagnostics(row)
        if (
            type(row.get("policy_lag")) is not int
            or type(row.get("active_tokens")) is not int
            or row["active_tokens"] <= 0
        ):
            return dict(status="unavailable")
        groups[row["policy_lag"]].append(row)

    def weighted(group):
        n = sum(row["active_tokens"] for row in group)
        result = {"active_tokens": n}
        for key in FRACTIONS:
            result[key] = (
                fsum(row["active_tokens"] * row[key] for row in group) / n
                if all(row.get(key) is not None for row in group)
                else None
            )
        for key, name in zip(COUNTS, SIDES, strict=True):
            if all(key in row for row in group):
                result[key] = sum(row[key] for row in group)
                result[name + "_fraction"] = result[key] / n
        if "clip_upper_count" in result and "clip_lower_count" in result:
            result["clip_count"] = (
                result["clip_upper_count"] + result["clip_lower_count"]
            )
            result["clip_fraction"] = result["clip_count"] / n
        if all("reward_sum" in row and "reward_count" in row for row in group):
            result["reward_sum"] = sum(row["reward_sum"] for row in group)
            result["reward_count"] = sum(row["reward_count"] for row in group)
        return result

    result = dict(
        status="observed_updates",
        n_steps=len(rows),
        overall=weighted(rows),
        by_lag={str(lag): weighted(group) for lag, group in sorted(groups.items())},
        generated_tokens=None,
        generation_seconds=None,
        generation_tokens_per_second=None,
        end_to_end_tokens_per_second=None,
    )
    if all(
        row.get("generation_seconds") is not None
        and row.get("generated_tokens") is not None
        for row in rows
    ):
        for row in rows:
            require(
                (row["policy_lag"] == 0 and row["generation_seconds"] > 0)
                or (
                    row["policy_lag"] > 0
                    and row["generated_tokens"] == row["generation_seconds"] == 0
                ),
                "fresh generation timing inconsistent with lag",
            )
        seconds = fsum(row["generation_seconds"] for row in rows)
        tokens = sum(row["generated_tokens"] for row in rows)
        result.update(
            generated_tokens=tokens,
            generation_seconds=seconds,
            generation_tokens_per_second=tokens / seconds if seconds else None,
            end_to_end_tokens_per_second=tokens / wall_seconds
            if wall_seconds
            else None,
        )
    return result
