"""Join the de-identified 19a5da4 output to observed optimizer groups."""

from itertools import combinations
from .inputs import require, sha, string
from .pool import (
    B,
    USABLE,
    STEPS,
    PILOT,
    EXCHANGE,
    audit,
    check_pool,
    digest,
    key_of,
    name,
    permutation,
    summarize,
)


def phase_counts(counts, phase, n):
    pair = counts.get(phase)
    require(
        isinstance(pair, dict)
        and type(pair.get("groups")) is int
        and pair["groups"] == n
        and type(pair.get("zero")) is int
        and 0 <= pair["zero"] <= n,
        f"invalid {phase} group counts",
    )
    zero = pair["zero"]
    return dict(zero_groups=zero, generated_groups=n, fraction=zero / n if n else None)


def producer_trace(run, key):
    stage, k, seed = key
    steps = run.get("steps")
    total = STEPS[stage]
    status = run.get("status")
    terminal = run.get("terminal")
    completed = status == "complete" and terminal == "COMPLETED"
    require(
        type(steps) is int
        and 0 <= steps <= total
        and (not completed or steps == total)
        and run.get("complete") is completed
        and string(terminal)
        and status in ("complete", "incomplete", "crashed", "nonfinite")
        and (string(run.get("job")) or (type(run.get("job")) is int and run["job"] > 0))
        and sha(run.get("run_sha256"))
        and (stage == "G0" or sha(run.get("protocol_id"))),
        "invalid producer completion or run binding",
    )
    consumed = run.get("indices")
    fresh = run.get("fresh")
    require(
        isinstance(consumed, list)
        and len(consumed) == steps * B
        and all(type(i) is int for i in consumed)
        and run.get("order_sha256") == digest(consumed),
        "bad producer indices or order digest",
    )
    # R repeats one eight-prompt batch, including on the final partial wave.
    actual = []
    for t in range(steps):
        batch = consumed[t * B : (t + 1) * B]
        if stage == "R" and t % 8:
            require(batch == actual[-B:], "R batch changed during reuse")
        else:
            actual.extend(batch)
    require(
        digest(actual) == digest(fresh)
        and tuple(actual) == permutation(seed)[: len(actual)],
        "wrong producer order or fresh stream",
    )
    initial = min(len(actual), B if stage == "R" else B * k)
    counts = run.get("counts")
    require(isinstance(counts, dict), "missing producer counts")
    phases = {
        phase: phase_counts(counts, phase, n)
        for phase, n in (
            ("initial", initial),
            ("updated", len(actual) - initial),
            ("consumed", len(consumed)),
        )
    }
    first, later, all_zero = (
        phases[x]["zero_groups"] for x in ("initial", "updated", "consumed")
    )
    if stage != "R":
        require(all_zero == first + later, "consumed count mismatch")
    else:
        # Only the last wave can have fewer than eight uses.
        skipped = (-steps) % 8
        delta = 8 * (first + later) - all_zero
        feasible = delta == 0
        if skipped:
            last, rem = divmod(delta, skipped)
            feasible = (
                not rem
                and 0 <= last <= B
                and (
                    last == first
                    if steps <= 8
                    else 0 <= later - last <= len(actual) - 2 * B
                )
            )
        require(feasible, "inconsistent R consumed counts")
    return dict(
        status="complete" if completed else "failed_prefix",
        terminal=status,
        producer_terminal=terminal,
        reason=run.get("error") or (None if completed else terminal),
        expected_steps=total,
        observed_steps=steps,
        missing=[],
        consumed_prompts=len(consumed),
        fresh_prompts=len(actual),
        order_sha256=digest(consumed),
        fresh_ids_sha256=digest(actual),
        **phases,
    ), actual


def producer_audit(source):
    kind = source.get("kind")
    require(
        kind in ("OBSERVED", "SYNTHETIC")
        and type(source.get("complete_prompts")) is int
        and source["complete_prompts"] == USABLE
        and isinstance(source.get("runs"), list)
        and source["runs"],
        "invalid producer pool evidence",
    )
    check_pool(source.get("math_pool"), source)
    traces, streams, completed = {}, {}, {}
    model = None
    downstream = set()
    for run in source["runs"]:
        key = key_of(run)
        require(key not in streams, "duplicate pool cell")
        check_pool(source["math_pool"], run)
        if model is None:
            model = run.get("model_id")
        require(
            sha(model)
            and model == run.get("model_id")
            and run.get("kind", kind) == kind,
            "mixed producer model or kind",
        )
        summary, fresh = producer_trace(run, key)
        traces[name(key)], streams[key] = summary, fresh or None
        if key[0] in ("I1", "I2", "R"):
            downstream.add(run["protocol_id"])
        if key[0] in ("I1", "P1") and run["complete"]:
            completed[str(key[2])] = set(fresh)
    require(len(downstream) <= 1, "mixed producer protocol IDs")
    intersections = {
        f"{a}/{b}": len(completed[a] & completed[b])
        for a, b in combinations(sorted(completed), 2)
    }
    require(
        digest(intersections) == digest(source.get("intersections")),
        "producer intersection mismatch",
    )
    return summarize(kind, model, traces, streams)


def audit_file(source):
    if source.get("schema") == EXCHANGE:
        require(
            source.get("kind") == "SYNTHETIC",
            "use producer OBSERVED evidence for non-fixture audits",
        )
        return audit(source)
    return producer_audit(source)


def join_producer(doc, history, runs):
    report = producer_audit(history)
    require(
        history["kind"] == ("OBSERVED" if doc["kind"] == "EXPERIMENT" else "SYNTHETIC")
        and report["model_id"] == doc["s1_id"],
        "producer pool kind or model mismatch",
    )
    lookup = {key_of(r): r for r in history["runs"] if r["stage"] not in ("G0", "P1")}
    require(
        set(lookup) == {key_of(r) for r in runs}, "different producer and export cells"
    )
    raw = audit(
        dict(
            schema=EXCHANGE,
            kind=doc["kind"],
            model_id=doc["s1_id"],
            math_pool=history["math_pool"],
            runs=runs,
        )
    )
    for run in runs:
        key = key_of(run)
        event = run.get("execution", {})
        producer = lookup[key]
        require(
            producer["run_sha256"] == run.get("run_sha256")
            and producer["job"] == event.get("job_id")
            and producer["protocol_id"] == doc["protocol_id"]
            and producer["status"] == run.get("status")
            and producer.get("error") == event.get("error_type"),
            "producer run or job mismatch",
        )
        a, b = raw["runs"][name(key)], report["runs"][name(key)]
        require(
            not producer["complete"] or a["status"] == "complete",
            "incomplete e352 evidence",
        )
        for field in (
            "observed_steps",
            "order_sha256",
            "fresh_ids_sha256",
            "initial",
            "updated",
            "consumed",
        ):
            if (
                field in ("initial", "updated", "consumed")
                and not b[field]["generated_groups"]
            ):
                continue
            if not producer["steps"] and field.endswith("sha256"):
                continue
            require(a[field] == b[field], f"producer mismatch for {name(key)} {field}")
    return report


def from_export(doc):
    """Bind auxiliary traces and the exact optimizer observations used in analysis."""
    pool = doc["stage2_protocol"]["math_pool"]
    check_pool(pool, doc)
    history = doc.get("pool_history", {})
    require(isinstance(history, dict), "invalid e352 history")
    producer = "pool_history" in doc and history.get("schema") != EXCHANGE
    prior = [] if producer else history.get("runs", [])
    if "pool_history" in doc and not producer:
        require(
            history.get("kind") == doc["kind"] == "SYNTHETIC"
            and history.get("schema") == EXCHANGE
            and history.get("model_id") == doc["s1_id"]
            and isinstance(prior, list)
            and all(key_of(run)[0] in ("P1", "G0") for run in prior),
            "pool history identity mismatch",
        )
        check_pool(history.get("math_pool"), history)
    runs = list(prior)
    for raw in doc["runs"]:
        check_pool(raw.get("math_pool"), raw)
        require(isinstance(raw.get("execution", {}), dict), "invalid execution")
        if doc["kind"] == "EXPERIMENT":
            require(sha(raw.get("run_sha256")), "missing e352 run digest")
        train = raw.get("training_audit")
        require(
            isinstance(train, dict) and train.get("duplicates", 0) == 0,
            "e352 missing or duplicate training observations",
        )
        rows = train.get("observations")
        updates = raw.get("updates")
        require(
            isinstance(rows, list)
            and isinstance(updates, list)
            and len(rows) == len(updates)
            and all(
                isinstance(row, dict)
                and isinstance(update, dict)
                and row.get("step") == update.get("step")
                and all(
                    row.get(field) == raw.get(field)
                    and type(row.get(field)) is type(raw.get(field))
                    for field in ("stage", "k", "seed", "repeat", "model_id")
                )
                for row, update in zip(rows, updates, strict=True)
            ),
            "e352 training trace mismatch",
        )
        runs.append(
            dict(
                raw,
                observations=rows,
                reason=raw.get("execution", {}).get("error_type", raw.get("status")),
            )
        )
    result = (
        join_producer(doc, history, runs)
        if producer
        else audit(
            dict(
                kind=doc["kind"],
                schema=EXCHANGE,
                model_id=doc["s1_id"],
                math_pool=pool,
                runs=runs,
            )
        )
    )
    for key, cell in result["runs"].items():
        if not producer and cell["terminal"] == "complete":
            require(cell["status"] == "complete", f"{key}: incomplete e352 evidence")
    if doc["kind"] == "EXPERIMENT" and any(
        r["status"] == "complete" for r in doc["runs"]
    ):
        require(
            producer
            and all(
                result["runs"].get(name(key), {}).get("status") == "complete"
                for key in PILOT
            )
            and any(
                key.startswith("G0-k8-") and cell["status"] == "complete"
                for key, cell in result["runs"].items()
            ),
            "missing completed e352 G0 or P1 traces",
        )
    return result
