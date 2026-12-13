"""Construct the planned report. No implicit complete-case analysis."""

from statistics import mean

from .metrics import bootstrap, crossing, paired_t, transitions, seed_power
from .prediction import KS, SEEDS, BALANCED_SEEDS, h2, compare_domains
from .design import BALANCED_REPORT, core_keys, is_balanced
from .records import STEPS, read_with_pool, run_id
from .trend import trend


def fixed(low, high):
    """Descriptive high minus low, including available observations of failed runs."""
    a, b = ({p["step"]: p for p in run["points"]} for run in (low, high))
    rows = []
    for t in STEPS:
        row = {"step": t, "paired": t in a and t in b}
        for field in ("gain", "loss"):
            x, y = a.get(t, {}).get(field), b.get(t, {}).get(field)
            row[field] = None if None in (x, y) else y - x
        row["if_change"] = None if row["loss"] is None else -row["loss"]
        row["transitions"] = transitions(low["scores"].get(t), high["scores"].get(t))
        rows.append(row)
    return {
        "low": low["id"],
        "high": high["id"],
        "rows": rows,
        "both_complete": low["complete"] and high["complete"],
    }


def completion(group):
    n = sum(run["complete"] for run in group)
    return {
        "expected": len(group),
        "complete": n,
        "rate": n / len(group),
        "missing": [run["id"] for run in group if not run["present"]],
        "failed": [run["id"] for run in group if run["failed"] and run["present"]],
        "collapsed": [run["id"] for run in group if run["collapse_step"] is not None],
        "insufficient_gain": [run["id"] for run in group if run["insufficient_gain"]],
    }


def match(group, levels=None):
    """Primary v2.2 levels are an input. The observed grid is separately labeled."""
    if levels is None:
        width = (
            min((r["max_gain"] for r in group), default=None)
            if all(r["complete"] for r in group)
            else None
        )
        target = 3
        source = "observed_minimum_of_maxima"
        if width is not None and width >= 3:
            units = round(width * 5)
            levels = [units * i / 25 for i in range(1, 6)]
    else:
        source = "frozen_P1"
        width = target = levels[-1]
    blocked = [
        r["id"]
        for r in group
        if not r["complete"] or r.get("all_zero_rewards") or r["max_gain"] < target
    ]
    result = dict(grid=source, width=width, levels=levels)
    if blocked:
        return dict(result, status="unavailable", blocked=blocked)
    return dict(
        result,
        status="available",
        first=matched_runs(group, levels, False),
        last=matched_runs(group, levels, True),
    )


def matched_runs(group, levels, last):
    rows = {}
    for r in group:
        brackets = [crossing(r["points"], g, last=last) for g in levels]
        kl = [p["kl"] for p in brackets]
        kl_if = [p["kl_if"] for p in brackets]
        rows[r["id"]] = {
            "crossings": brackets,
            "mean_loss": mean(p["loss"] for p in brackets),
            "mean_kl": None if None in kl else mean(kl),
            "mean_kl_if": None if None in kl_if else mean(kl_if),
        }
    return rows


def matched_pair(low, high, rows):
    a, b = rows[low["id"]], rows[high["id"]]
    paired = []
    for left, right in zip(a["crossings"], b["crossings"]):
        u, v = left["nearest_step"], right["nearest_step"]
        paired.append(
            {
                "target": left["target"],
                "loss": right["loss"] - left["loss"],
                "retention_change": left["loss"] - right["loss"],
                "low_step": u,
                "high_step": v,
                "nearest_transitions": transitions(low["scores"][u], high["scores"][v]),
            }
        )
    return {
        "low": low["id"],
        "high": high["id"],
        "levels": paired,
        "mean_loss_difference": b["mean_loss"] - a["mean_loss"],
        "mean_retention_difference": a["mean_loss"] - b["mean_loss"],
    }


def comparisons(pairs, matched):
    result = {"fixed": [fixed(a, b) for a, b in pairs], "matched": matched}
    if matched["status"] == "available":
        for rule in ("first", "last"):
            result[rule + "_pairs"] = [
                matched_pair(a, b, matched[rule]) for a, b in pairs
            ]
    return result


def predictions(doc, matched, full):
    reason = None
    if not full:
        reason = "k=2 cut, four-fold verdict omitted"
    elif matched["status"] != "available":
        reason = "full matched I1 analysis unavailable"
    if reason:
        primary = dict(status="inconclusive", reason=reason)
        secondary = dict(status="unavailable", reason=reason)
    else:
        first = matched["first"]
        plan = doc.get("plan")
        seeds = BALANCED_SEEDS if is_balanced(plan) else SEEDS

        def rows(field):
            return [
                dict(
                    id=run_id(*key),
                    seed=key[2],
                    k=key[1],
                    x=first[run_id(*key)][field],
                    y=first[run_id(*key)]["mean_loss"],
                )
                for key in core_keys(plan)
            ]

        primary = h2(rows("mean_kl"), seeds=seeds)
        secondary = (
            h2(rows("mean_kl_if"), seeds=seeds)
            if "kl_domains" in doc
            else dict(status="unavailable", reason="legacy math-only input")
        )
    comparison = compare_domains(primary, secondary)
    if secondary["status"] == "unavailable":
        comparison["reason"] = secondary["reason"]
    return primary, secondary, comparison


def retention_test(values):
    result = paired_t(values)
    result["favors"] = {"increase": "k=8", "reversal": "k=1"}.get(
        result["direction"], "undetermined"
    )
    return result


def arm_table(runs):
    table = {}
    for k in KS:
        group = [r for (stage, arm, _), r in runs.items() if stage == "I1" and k == arm]
        rows = []
        for r in group:
            last = next((p for p in r["points"] if p["step"] == 144), {})
            rows.append(
                dict(
                    id=r["id"],
                    terminal=r.get("terminal"),
                    failed=r["failed"],
                    collapse_step=r["collapse_step"],
                    max_gain_pp=r["max_gain"],
                    gain_144_pp=last.get("gain"),
                    loss_144_pp=last.get("loss"),
                    wall_seconds=r.get("wall_seconds"),
                    insufficient_gain=r["insufficient_gain"],
                )
            )
        table[str(k)] = dict(
            planned=len(rows),
            complete=sum(r["complete"] for r in group),
            observed_144=sum(r["loss_144_pp"] is not None for r in rows),
            rows=rows,
        )
    return table


def sensitivity(doc, main, pairs, full):
    usable = [r for r in main if r["complete"]]
    omitted = [r["id"] for r in main if not r["complete"]]
    result = dict(
        interpretation="exploratory_complete_cases" if omitted else "descriptive_only",
        omitted=omitted,
        grid="observed_minimum_of_maxima",
    )
    if not usable:
        return dict(result, status="unavailable")
    matched = match(usable)
    result.update(matched)
    if matched["status"] == "available" and not omitted:
        rows = matched["first"]
        result["retention"] = retention_test(
            [rows[a["id"]]["mean_loss"] - rows[b["id"]]["mean_loss"] for a, b in pairs]
        )
        # No predictive verdict is carried over from the observed grid.
        if full:
            for label, fit in zip(("math", "if"), predictions(doc, matched, full)[:2]):
                result[label] = {
                    key: fit.get(key)
                    for key in ("leave_k_out", "leave_run_out", "r2", "reason")
                }
    return result


def analyze(doc, *, s1_files=None):
    return _summarize(doc, *read_with_pool(doc, s1_files=s1_files))


def _summarize(doc, runs, pool_audit):
    plan = doc.get("plan")
    levels = plan["gain_levels_pp"] if plan else None
    main = [r for key, r in runs.items() if key[0] == "I1"]
    penalty = [r for key, r in runs.items() if key[0] == "I2"]
    seeds = [s for stage, k, s in runs if stage == "I1" and k == 1]
    primary_pairs = [(runs["I1", 1, s], runs["I1", 8, s]) for s in seeds]
    i2_pairs = [
        (runs["I1", 8, s], runs["I2", 8, s]) for stage, k, s in runs if stage == "I2"
    ]
    balanced = is_balanced(plan)
    full = all(
        key in runs and runs[key]["id"] == run_id(*key) for key in core_keys(plan)
    )
    matched = match(main, levels)
    i1 = comparisons(primary_pairs, matched)
    i1["by_k"] = arm_table(runs)
    i1["four_arms_planned"] = full
    i1["planned_ids"] = [r["id"] for r in main]
    if plan:
        i1["sensitivity"] = sensitivity(doc, main, primary_pairs, full)
    i2 = comparisons(i2_pairs, match([r for pair in i2_pairs for r in pair], levels))
    i1["completion"], i2["completion"] = completion(main), completion(penalty)
    h1 = dict(
        status=matched["status"],
        seed_order=seeds,
        contrast="retention_k8_minus_k1_pp",
        positive_favors="k=8",
        design_power=seed_power(len(primary_pairs)),
    )
    diagnostic_draws = [] if doc["kind"] == "EXPERIMENT" else None
    if matched["status"] == "available":
        first = matched["first"]
        for rule in ("first", "last"):
            h1[rule] = retention_test(
                [p["mean_retention_difference"] for p in i1[rule + "_pairs"]]
            )
        boot_pairs = [
            [dict(first[r["id"]], scores=r["scores"]) for r in pair]
            for pair in primary_pairs
        ]
        h1["conditional_prompt"] = bootstrap(
            boot_pairs, doc["s1"]["if_pass"], reuse=diagnostic_draws
        )
        if full:
            h1["trend"] = trend(
                {
                    (k, s): first[r["id"]]["mean_loss"]
                    for (stage, k, s), r in runs.items()
                    if stage == "I1"
                },
                seeds=BALANCED_SEEDS if balanced else SEEDS,
            )
    else:
        h1["conditional_prompt"] = dict(
            status="unknown", reason="full matched I1 analysis unavailable"
        )
        if full:
            h1["trend"] = dict(
                status="unavailable", blocked=matched["blocked"], rank=None, df=None
            )
    endpoint = [p["rows"][-1]["if_change"] for p in i1["fixed"]]
    observed = [d for d in endpoint if d is not None]
    fixed_summary = dict(
        planned=len(endpoint),
        observed=len(observed),
        by_seed=endpoint,
        observed_mean=mean(observed) if observed else None,
    )
    if len(observed) == len(endpoint) and all(p["both_complete"] for p in i1["fixed"]):
        fixed_summary.update(retention_test(observed))
    else:
        fixed_summary["status"] = "descriptive_only"
    h1["fixed_step_144"] = fixed_summary
    predictive, secondary, comparison = predictions(doc, matched, full)
    report = {
        "schema": "cascade-report-v2.2-1" if plan else "cascade-report-v2.1-1",
        "protocol": "frozen_v2.2" if plan else "archived_v2.1_observed_grid",
        "plan": plan,
        "protocol_id": doc.get("protocol_id"),
        "merge": doc.get("merge"),
        "kl_domains": doc.get("kl_domains", ["math"]),
        "kl_reference": doc.get("kl_reference"),
        "kind": doc["kind"],
        "s1_id": doc["s1_id"],
        "cache_id": doc["cache_id"],
        "s1": doc["s1"],
        "runs": [{k: v for k, v in r.items() if k != "scores"} for r in runs.values()],
        "I1": i1,
        "H1": h1,
        "H2": predictive,
        "H2_if": secondary,
        "H2_comparison": comparison,
        "I2": i2,
    }
    if doc["kind"] in ("EXPERIMENT", "HISTORICAL"):
        report["s1_source_id"] = doc["merge"]["s1_source_id"]
        report["stage2_protocol"] = doc["stage2_protocol"]
    if doc["kind"] == "EXPERIMENT":
        report["s1_gate"] = doc["s1_gate"]
        report["continuity"] = doc["continuity"]
        report["ifeval_protocol_id"] = doc["ifeval_protocol_id"]
    if balanced:
        # R uses one new batch per eight updates. Its paired endpoint contrasts
        # describe both the repetition and the change in fresh prompt coverage.
        repeats = [r for (stage, _, _), r in runs.items() if stage == "R"]
        report.update(
            schema=BALANCED_REPORT,
            protocol="frozen_balanced_5",
            R=dict(
                completion=completion(repeats),
                seed_order=[1, 2],
                contrast="repeat_minus_I1_at_same_step_pp",
                fixed={
                    str(k): [fixed(runs["I1", k, s], runs["R", 8, s]) for s in (1, 2)]
                    for k in (1, 8)
                },
            ),
        )
        comparison["planned_ids"] = [run_id(*key) for key in core_keys(plan)]
        comparison["observed_matched_rows"] = len(predictive.get("rows", []))
    if pool_audit is not None:
        report.update(protocol="frozen_balanced_e352", pool_audit=pool_audit)
    if diagnostic_draws is not None:
        from .letter_sensitivity import attach

        attach(doc, report, diagnostic_draws)
    return report
