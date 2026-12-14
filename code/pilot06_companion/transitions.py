"""Join three fixed panels by prompt identity. Text stays inside the reader."""

from collections import Counter
from dataclasses import dataclass
from itertools import product
from math import sqrt

from pilot06_analysis.common import file_hash, lines


class Rejected(ValueError):
    """Only constant, non-sensitive messages are safe for the output."""


def require(ok, reason):
    if not ok:
        raise Rejected(reason)


def ratio(count, n):
    return dict(count=count, n=n, fraction=count / n if n else None)


def points(count, n):
    return dict(count=count, n=n, pp=100 * count / n if n else None)


PATTERNS = tuple(map("".join, product("01", repeat=3)))
FORMAT = (
    "length_constraints:",
    "punctuation:",
    "change_case:",
    "detectable_format:",
    "startend:",
    "combination:",
)


@dataclass(frozen=True)
class Panel:
    IF: dict
    math: dict
    flags: dict
    measurements: dict | None = None


def observed(row):
    tokens = row.get("response_tokens")
    require(
        tokens is None or type(tokens) is int and 0 <= tokens <= 2048,
        "response token count outside panel bounds",
    )
    reason = row.get("finish_reason")
    require(reason is None or isinstance(reason, str), "invalid finish flag")
    answer = row.get("answer")
    require(answer is None or isinstance(answer, str), "invalid answer type")
    return dict(
        response_tokens=tokens,
        finish_length=None if reason is None else reason == "length",
        at_token_cap=None if tokens is None else tokens == 2048,
        boxed=None if answer is None else r"\boxed{" in answer,
    )


def features(row, observed_fields):
    text, answer = row["response"], row["answer"]
    failed = [
        tag
        for tag, passed in zip(
            row["instruction_ids"], row["instruction_correct"], strict=True
        )
        if not passed
    ]
    return dict(
        **observed_fields,
        empty_after_think="</think>" in text and answer == "",
        unclosed_think="<think>" in text and "</think>" not in text,
        only_format_tags=bool(failed) and all(tag.startswith(FORMAT) for tag in failed),
    )


def panel_metrics(rows, task):
    def available(field):
        return [r[field] for r in rows if r[field] is not None]

    def rate(field):
        values = available(field)
        return ratio(sum(values) if values else None, len(values))

    lengths = available("response_tokens")
    result = dict(
        n=len(rows),
        tokens=sum(lengths) if lengths else None,
        n_lengths=len(lengths),
        mean_tokens=sum(lengths) / len(lengths) if lengths else None,
        finish_length=rate("finish_length"),
        at_token_cap=rate("at_token_cap"),
    )
    if task == "math500":
        result.update(boxed=rate("boxed"), lenient_accuracy=None)
    return result


def load_panel(directory, point, scoring_id):
    """The frozen verifier has already checked the roster, version and replay."""
    require(point["verified"] is True, "unverified panel")
    trace = directory / "traces.jsonl"
    scores = {"ifeval": {}, "math500": {}}
    flags = {}
    measures = {task: [] for task in point["n"]}
    for row in lines(trace):
        task = row["benchmark"]
        fields = observed(row)
        measures[task].append(fields)
        if task not in scores:
            continue
        key = row["id"]
        require(
            type(key) is str and key and key not in scores[task],
            "duplicate or missing prompt identifier",
        )
        require(type(row["correct"]) is bool, "non-boolean score")
        scores[task][key] = int(row["correct"])
        if task == "ifeval":
            require(
                type(row["key"]) is int
                and str(row["key"]) == key
                and row["ifeval_protocol_id"] == scoring_id,
                "wrong key or scoring version",
            )
            flags[key] = features(row, fields)
    require(file_hash(trace) == point["traces_sha256"], "changed panel traces")
    for task, n in (("ifeval", 541), ("math500", 500)):
        require(
            len(scores[task]) == point["n"][task] == n
            and sum(scores[task].values()) == point["correct"][task],
            "wrong panel coverage or total",
        )
    return Panel(
        scores["ifeval"],
        scores["math500"],
        flags,
        {task: panel_metrics(rows, task) for task, rows in measures.items()},
    )


def bins(base, s1, end):
    """010 and 110 are losses. The two denominators are fixed before I1."""
    require(
        len(base) == 541 and base.keys() == s1.keys() == end.keys(),
        "unmatched IF roster",
    )
    require(
        all(
            type(v) is int and v in (0, 1)
            for panel in (base, s1, end)
            for v in panel.values()
        ),
        "invalid IF bit",
    )
    counts = Counter(f"{base[q]}{s1[q]}{end[q]}" for q in base)
    lost = counts["010"] + counts["110"]
    gained = counts["001"] + counts["101"]
    n_pass = sum(s1.values())
    require(lost - gained == n_pass - sum(end.values()), "wrong net IF loss")
    groups = {}
    for pattern in ("010", "110"):
        n = counts[pattern] + counts[pattern[:2] + "1"]
        groups[pattern] = dict(
            all_prompts=ratio(counts[pattern], 541),
            loss=ratio(counts[pattern], n),
            retention=ratio(n - counts[pattern], n),
        )
    matrix = {p: counts["0" + p] + counts["1" + p] for p in ("00", "01", "10", "11")}
    return dict(
        n=541,
        patterns={p: counts[p] for p in PATTERNS},
        groups=groups,
        s1_to_end=matrix,
        n_discordant=lost + gained,
        conditional_mcnemar_null_scale_pp=100 * sqrt(lost + gained) / 541,
        flips={"01": ratio(gained, 541), "10": ratio(lost, 541)},
        retention=ratio(n_pass - lost, n_pass),
        if_loss=points(lost - gained, 541),
    )


def drop_features(s1, end):
    drops = [q for q in s1.IF if s1.IF[q] and not end.IF[q]]
    observed = Counter()
    hits = Counter()
    lengths = []
    for q in drops:
        row = end.flags[q]
        a, b = s1.flags[q]["response_tokens"], row["response_tokens"]
        if b is not None:
            lengths.append(b)
        double = None if not a or b is None else b >= 2 * a
        for name, value in dict(row, at_least_twice_s1=double).items():
            if name != "response_tokens" and value is not None:
                observed[name] += 1
                hits[name] += value
    return dict(
        n_drops=len(drops),
        mean_end_tokens=sum(lengths) / len(lengths) if lengths else None,
        n_lengths=len(lengths),
        flags={
            name: ratio(hits[name] if observed[name] else None, observed[name])
            for name in (
                "finish_length",
                "at_token_cap",
                "empty_after_think",
                "unclosed_think",
                "boxed",
                "only_format_tags",
                "at_least_twice_s1",
            )
        },
    )


def part(base, s1, end):
    require(
        len(s1.math) == 500 and base.math.keys() == s1.math.keys() == end.math.keys(),
        "unmatched MATH-500 roster",
    )
    require(
        all(
            type(x) is int and x in (0, 1)
            for p in (base, s1, end)
            for x in p.math.values()
        ),
        "invalid MATH-500 bit",
    )
    return dict(
        **bins(base.IF, s1.IF, end.IF),
        drop_diagnostics=drop_features(s1, end),
        math_gain=points(sum(end.math.values()) - sum(s1.math.values()), 500),
    )


def joint(left, right, keys):
    """Rows are k1, columns k4. The IF loss contrast is n10 minus n01."""
    cells = Counter(f"{left[q]}{right[q]}" for q in keys)
    n = sum(cells.values())
    d = cells["10"] + cells["01"]
    return dict(
        n=n,
        counts={p: cells[p] for p in ("00", "01", "10", "11")},
        n_discordant=d,
        conditional_mcnemar_null_scale_pp=100 * sqrt(d) / n if n else None,
    )


def paired_tables(base, s1, endpoints, arms):
    a, b = endpoints[1].IF, endpoints[4].IF
    rows = []
    for layer in ("all", "00", "01", "10", "11"):
        keys = [
            q for q in base.IF if layer == "all" or f"{base.IF[q]}{s1.IF[q]}" == layer
        ]
        row = dict(stratum=layer, arms={}, **joint(a, b, keys))
        counts, n = row["counts"], row["n"]
        for k, idx in ((1, 0), (4, 1)):
            passed = sum(v for p, v in counts.items() if p[idx] == "1")
            loss = sum(s1.IF[q] for q in keys) - passed
            values = dict(if_loss=points(loss, n))
            if layer == "all":
                require(
                    values["if_loss"] == arms[k]["if_loss"], "joint margin mismatch"
                )
            else:
                require(
                    passed == arms[k]["patterns"][layer + "1"]
                    and n - passed == arms[k]["patterns"][layer + "0"],
                    "inconsistent joint margins",
                )
                if layer[1] == "1":
                    values.update(retained=ratio(passed, n), lost=ratio(n - passed, n))
                else:
                    values.update(
                        end_pass=ratio(passed, n),
                        lost=ratio(0, 0),
                        retained=ratio(0, 0),
                    )
            row["arms"][str(k)] = values
        diff = counts["10"] - counts["01"]
        require(
            diff
            == row["arms"]["4"]["if_loss"]["count"]
            - row["arms"]["1"]["if_loss"]["count"],
            "joint stratum sign mismatch",
        )
        row["if_loss_k4_minus_k1"] = points(diff, n)
        rows.append(row)
    require(
        sum(row["n"] for row in rows[1:]) == 541
        and sum(row["if_loss_k4_minus_k1"]["count"] for row in rows[1:])
        == rows[0]["if_loss_k4_minus_k1"]["count"],
        "strata do not partition the paired contrast",
    )
    return rows


def contrast(arms, endpoints, base, s1, table):
    """Verify the frozen per-question arrays and both signs before pairing."""
    ids, math_ids = list(s1.IF), list(s1.math)
    loss = points(arms[4]["if_loss"]["count"] - arms[1]["if_loss"]["count"], 541)
    math = points(arms[4]["math_gain"]["count"] - arms[1]["math_gain"]["count"], 500)
    if_change = [endpoints[1].IF[q] - endpoints[4].IF[q] for q in ids]
    math_change = [endpoints[4].math[q] - endpoints[1].math[q] for q in math_ids]
    require(
        sum(if_change) == loss["count"] and sum(math_change) == math["count"],
        "inconsistent paired net",
    )
    paired = paired_tables(base, s1, endpoints, arms)
    m = joint(endpoints[1].math, endpoints[4].math, math_ids)
    f = paired[0]["counts"]
    require(
        f["10"] - f["01"] == loss["count"]
        and m["counts"]["01"] - m["counts"]["10"] == math["count"],
        "joint sign mismatch",
    )
    result = dict(
        if_loss_k4_minus_k1=loss,
        math_gain_k4_minus_k1=math,
        if_k1_to_k4=paired,
        math_k1_to_k4=m,
    )
    if table is None:
        return result
    for k in (1, 4):
        expected = table["arms"][str(k)]
        require(
            arms[k]["if_loss"] == expected["if_loss"]
            and arms[k]["math_gain"] == expected["math_gain"]
            and [s1.IF[q] - endpoints[k].IF[q] for q in ids]
            == expected["if_loss_by_prompt"]
            and [endpoints[k].math[q] - s1.math[q] for q in math_ids]
            == expected["math_gain_by_prompt"],
            "arm totals or item changes disagree with primary table",
        )
    require(
        loss == table["if_loss_k4_minus_k1"]
        and math == table["math_gain_k4_minus_k1"]
        and if_change == table["if_difference_by_prompt"]
        and math_change == table["math_difference_by_prompt"],
        "paired direction disagrees with primary table",
    )
    return result
