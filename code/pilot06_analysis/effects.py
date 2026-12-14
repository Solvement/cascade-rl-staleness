"""Paired e484 counts, with the same two characters used in every cell."""

from statistics import mean

from .common import check, clean, match, read
from .panels import FROZEN, spread


def subtract(a, b):
    return [x - y for x, y in zip(a, b, strict=True)]


def delta(a, b, task):
    scores, ref = a.scores[task], b.scores[task]
    check(list(scores) == list(ref), "incompatible paired prompt IDs")
    return [scores[key] - ref[key] for key in ref]


def gate(base, s1, path, plan, source):
    transitions = {key: 0 for key in ("00", "01", "10", "11")}
    for key, bit in base.scores["ifeval"].items():
        transitions[f"{bit}{s1.scores['ifeval'][key]}"] += 1
    net = transitions["01"] - transitions["10"]
    gains = subtract(s1.alternatives, base.alternatives)
    check(net == gains[FROZEN], "paired gate mismatch")
    primary = dict(
        base_correct=base.counts["ifeval"],
        s1_correct=s1.counts["ifeval"],
        gain_count=net,
        required_gain=28,
        n=541,
        passed=net >= 28,
    )
    receipt = read(path)
    clean(receipt)
    match(
        receipt,
        dict(
            primary,
            base_summary_id=base.summary_id,
            s1_summary_id=s1.summary_id,
            protocol_id=plan["protocol_id"],
            s1_source_id=source,
            ifeval_protocol_id=plan["ifeval_protocol_id"],
        ),
    )
    return dict(
        **primary,
        base_summary_id=base.summary_id,
        s1_summary_id=s1.summary_id,
        gain_pp=net * 100 / 541,
        transitions=transitions,
        base_traces_sha256=base.trace,
        s1_traces_sha256=s1.trace,
        sensitivity=dict(
            **spread(gains),
            passes=sum(x >= 28 for x in gains[:-1]),
            flips=sum((x >= 28) != (net >= 28) for x in gains[:-1]),
            literal_passed=gains[-1] >= 28,
        ),
    )


def points(count, n):
    return dict(count=count, n=n, pp=100 * count / n)


def effects(s1, endpoints, seeds):
    """Positive effect means greater IF loss at k=4. No gain matching or testing."""
    pairs = []
    variants = []
    for seed in seeds:
        arms = {}
        for k in (1, 4):
            end = endpoints[k, seed]
            loss = delta(s1, end, "ifeval")
            gain = delta(end, s1, "math500")
            arms[str(k)] = dict(
                if_loss=points(sum(loss), 541),
                math_gain=points(sum(gain), 500),
                if_loss_by_prompt=loss,
                math_gain_by_prompt=gain,
                if_loss_sensitivity=spread(subtract(s1.alternatives, end.alternatives)),
            )
        a, b = arms["1"], arms["4"]
        change = subtract(b["if_loss_by_prompt"], a["if_loss_by_prompt"])
        math = subtract(b["math_gain_by_prompt"], a["math_gain_by_prompt"])
        values = subtract(
            endpoints[1, seed].alternatives, endpoints[4, seed].alternatives
        )
        check(sum(change) == values[FROZEN], "paired endpoint mismatch")
        variants.append(values)
        pairs.append(
            dict(
                seed=seed,
                arms=arms,
                if_loss_k4_minus_k1=points(sum(change), 541),
                math_gain_k4_minus_k1=points(sum(math), 500),
                if_difference_by_prompt=change,
                math_difference_by_prompt=math,
                if_difference_sensitivity=spread(values),
            )
        )
    means = [mean(col) * 100 / 541 for col in zip(*variants, strict=True)]
    return dict(
        if_ids=list(s1.scores["ifeval"]),
        math_ids=list(s1.scores["math500"]),
        pairs=pairs,
        mean_if_loss_k4_minus_k1_pp=means[FROZEN],
        mean_if_loss_sensitivity_pp=spread(means),
        mean_math_gain_k4_minus_k1_pp=mean(
            p["math_gain_k4_minus_k1"]["pp"] for p in pairs
        ),
    )
