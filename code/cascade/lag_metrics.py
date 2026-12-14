"""Active-token side counts. Aggregation consumes the final de-duplicated training trace."""
from collections import defaultdict

COUNTS = ("clip_upper", "clip_lower", "ratio_upper", "ratio_lower", "is_cap")


def counts(ratio, advantage, correction):
    if ratio.shape != advantage.shape or ratio.shape != correction.shape:
        raise ValueError("Tokenwise advantages and importance correction required")
    upper, lower = ratio > 1.2, ratio < 0.8
    return ((upper & (advantage > 0)).sum(), (lower & (advantage < 0)).sum(),
            upper.sum(), lower.sum(), (correction >= 3).sum())


def fields(totals, tokens):
    if tokens <= 0:
        raise ValueError("No active tokens")
    result = {}
    for name, n in zip(COUNTS, totals, strict=True):
        if not 0 <= n <= tokens or n != int(n):
            raise ValueError("Invalid side count")
        result[name + "_count"] = int(n)
        result[name + "_fraction"] = n / tokens
    combined = result["clip_upper_count"] + result["clip_lower_count"]
    if (combined > tokens or result["clip_upper_count"] > result["ratio_upper_count"]
            or result["clip_lower_count"] > result["ratio_lower_count"]
            or result["ratio_upper_count"] + result["ratio_lower_count"] > tokens):
        raise ValueError("Inconsistent active-token counts")
    result["clip_count"] = combined
    result["clip_fraction"] = combined / tokens
    return result


def by_lag(rows):
    seen, sums = {}, defaultdict(lambda: [0] * (len(COUNTS) + 1))
    rewards = defaultdict(lambda: [0, 0])
    for row in rows:
        step = row["step"]
        if step in seen:
            if row != seen[step]:
                raise ValueError("Conflicting resumed step")
            continue
        seen[step] = row
        lag = row["policy_lag"]
        values = sums[lag]
        if not 0 <= row["reward_sum"] <= row["reward_count"] or row["reward_count"] <= 0:
            raise ValueError("Invalid raw reward counts")
        rewards[lag][0] += row["reward_sum"]
        rewards[lag][1] += row["reward_count"]
        for i, name in enumerate(COUNTS):
            values[i] += row[name + "_count"]
        values[-1] += row["active_tokens"]
    if set(seen) != set(range(1, len(seen) + 1)):
        raise ValueError("Missing updates")
    return {lag: dict(active_tokens=v[-1], reward_sum=rewards[lag][0], reward_count=rewards[lag][1],
                      **fields(v[:-1], v[-1])) for lag, v in sums.items()}
