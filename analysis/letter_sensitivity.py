"""Conditional e440 diagnostics. Keep the primary grid, KL folds and bootstrap draws."""

from collections import Counter
from statistics import mean

import numpy as np

from . import ifeval
from .inputs import require
from .metrics import IF_N, paired_t

FROZEN = ifeval.FROZEN_INDEX
LABEL = "letter_sensitivity"


def spread(values):
    """The last element is the literal #/! diagnostic, never a 677th draw."""
    observed = [x for x in values[:-1] if x is not None]
    return dict(
        min=min(observed, default=None),
        max=max(observed, default=None),
        undefined=676 - len(observed),
        literal=values[-1],
    )


def labels(values):
    return dict(
        counts=dict(Counter(values[:-1])),
        changes=sum(x != values[FROZEN] for x in values[:-1]),
        literal=values[-1],
    )


def paired_summary(differences, *, test):
    columns = list(zip(*differences, strict=True))
    result = dict(
        by_pair_pp=[spread(row) for row in differences],
        mean_pp=spread([mean(row) for row in columns]),
    )
    if test:
        decisions = [paired_t(row) for row in columns]
        for field in ("direction", "magnitude", "decision"):
            result[field] = labels([x[field] for x in decisions])
        result["p_value"] = spread([x["p_value"] for x in decisions])
        result["ci95"] = {
            bound: spread([d["ci95"][i] if d["ci95"] else None for d in decisions])
            for i, bound in enumerate(("lower_pp", "upper_pp"))
        }
    return result


def prompt_intervals(draws, changes):
    """Only two strict bits can differ. Their multiplicities suffice for exact reweighting."""
    require(len(draws) == len(changes) > 0, "missing common bootstrap indices")
    # Evaluate identical paired bit changes just once. Bound temporary memory
    # independently of the number of possible joint outcomes.
    unique, inverse = np.unique(np.column_stack(changes), axis=0, return_inverse=True)
    intervals = []
    for start in range(0, len(unique), 16):
        batch = unique[start : start + 16]
        values = []
        for i, (actual, counts) in enumerate(draws):
            effects = batch[:, 2 * i : 2 * i + 2]
            values.append(actual + (effects @ counts.T) * (100 / IF_N))
        values.append(np.mean(values, axis=0))
        intervals.extend(
            np.percentile(
                np.stack(values, axis=1), [2.5, 97.5], axis=2, method="linear"
            ).transpose(1, 2, 0)
        )
    ci = np.asarray(intervals)[inverse.ravel()]

    def summary(x):
        return dict(
            lower_pp=spread(x[:, 0].tolist()),
            upper_pp=spread(x[:, 1].tolist()),
            direction=labels(
                [
                    "positive" if lo > 0 else "negative" if hi < 0 else "includes_zero"
                    for lo, hi in x
                ]
            ),
        )

    return dict(
        same_draws=True,
        per_seed_ci95=[summary(x) for x in ci.transpose(1, 0, 2)[:-1]],
        mean_ci95=summary(ci[:, -1]),
    )


def predictive(doc, first, losses):
    from .report import predictions

    fits = {}
    results = []
    for y in zip(*losses.values(), strict=True):
        if y not in fits:
            rows = {
                k: dict(first[k], mean_loss=v) for k, v in zip(losses, y, strict=True)
            }
            a, b, c = predictions(doc, dict(status="available", first=rows), True)
            fits[y] = (
                a["status"],
                b["status"],
                c.get("winner") or c.get("decision", "unavailable"),
                a.get("r2"),
                b.get("r2"),
                c.get("rmse_if_minus_math_pp"),
            )
        results.append(fits[y])
    math, other, winner, r2, if_r2, delta = zip(*results)
    return dict(
        math_status=labels(math),
        if_status=labels(other),
        comparison=labels(winner),
        math_r2=spread(r2),
        if_r2=spread(if_r2),
        rmse_if_minus_math_pp=spread(delta),
    )


def attach(doc, report, draws):
    """Annotate paired estimates only where both input observations exist."""
    baseline = doc["s1"]

    def shifts(point):
        ifeval.bind(point.get("eval_evidence"), ifeval.FORMAL_ID)
        require(
            point["if_pass"].keys() == baseline["if_pass"].keys(),
            "different sensitivity keys",
        )
        outcomes = ifeval.scenarios(point)
        return outcomes - outcomes[FROZEN]

    initial = shifts(baseline)
    changes = {}
    for run in report["runs"]:
        changes[run["id"], 0] = initial
        per_step = {}
        for point in run.get("raw_evals", []):
            shift = shifts(point)
            changes[run["id"], point["step"]] = shift
            per_step[str(point["step"])] = spread(
                (point["if_correct"] + shift.sum(axis=1)).tolist()
            )
        run[LABEL] = dict(if_correct=per_step)

    def fixed(pairs):
        complete = []
        for pair in pairs:
            for row in pair["rows"]:
                if row["if_change"] is None:
                    continue
                a, b = (changes[pair[k], row["step"]] for k in ("low", "high"))
                values = (row["if_change"] + 100 * (b - a).sum(axis=1) / IF_N).tolist()
                row[LABEL] = spread(values)
                if row["step"] == 144:
                    complete.append(values)
        return complete

    report[LABEL] = dict(
        diagnostic_only=True,
        combinations=676,
        primary="1122=t,1129=v",
        literal="1122=#,1129=!",
        ifeval_protocol_id=ifeval.FORMAL_ID,
    )
    for pairs in report.get("R", {}).get("fixed", {}).values():
        fixed(pairs)
    for name in ("I1", "I2"):
        section = report[name]
        endpoint = fixed(section["fixed"])
        if name == "I1" and len(endpoint) == len(section["fixed"]) and endpoint:
            target = report["H1"]["fixed_step_144"]
            target[LABEL] = paired_summary(endpoint, test="direction" in target)
        matched = section["matched"]
        if matched["status"] != "available":
            continue
        for rule in ("first", "last"):
            losses = {}
            weighted = {}
            by_level = {}
            for rid, row in matched[rule].items():
                brackets = row["crossings"]
                by_level[rid] = []
                acc = np.zeros_like(initial, dtype=float)
                for edge in brackets:
                    w = edge["weight"]
                    shift = (1 - w) * changes[rid, edge["left"]["step"]] + w * changes[
                        rid, edge["right"]["step"]
                    ]
                    by_level[rid].append(shift.sum(axis=1))
                    acc += shift
                weighted[rid] = acc / len(brackets)
                losses[rid] = (
                    row["mean_loss"]
                    + 100 * (initial - weighted[rid]).sum(axis=1) / IF_N
                ).tolist()
                row[LABEL] = dict(mean_loss_pp=spread(losses[rid]))
            differences = []
            delta = []
            for pair in section[rule + "_pairs"]:
                low, high = pair["low"], pair["high"]
                for level, a, b in zip(
                    pair["levels"], by_level[low], by_level[high], strict=True
                ):
                    level[LABEL] = dict(
                        retention_change_pp=spread(
                            (level["retention_change"] + 100 * (b - a) / IF_N).tolist()
                        )
                    )
                values = [a - b for a, b in zip(losses[low], losses[high], strict=True)]
                pair[LABEL] = dict(retention_change_pp=spread(values))
                differences.append(values)
                delta.append(weighted[high] - weighted[low])
            if name == "I1":
                report["H1"][rule][LABEL] = paired_summary(differences, test=True)
                if rule == "first":
                    report["H1"]["conditional_prompt"][LABEL] = prompt_intervals(
                        draws, delta
                    )
                    if section["four_arms_planned"]:
                        report["H2_comparison"][LABEL] = predictive(
                            doc, matched[rule], losses
                        )
