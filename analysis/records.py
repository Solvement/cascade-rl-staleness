"""Validate the E0 export without dropping observed portions of failed runs."""

from fractions import Fraction
import json
import math

from .inputs import require, sha, string
from .metrics import IF_N, MATH_N, collapse_step, transitions
from .design import (
    BALANCED,
    CURRENT,
    LEGACY,
    archived_matrix,
    is_balanced,
    GRID,
    schedule,
    validate_config,
    validate_merge,
    validate_protocol,
)
from .metrics import crossing
from . import continuity, ifeval, pool
from .pool_exchange import from_export
from .formal import (
    check_reference,
    check_merge,
    check_evidence,
    source_join,
    require_matched_panels,
)
from .systems import systems

END = 144
DOMAINS = ("math", "if")
STEPS = range(0, END + 1, 16)


def run_id(stage, k, seed):
    return f"{stage}-k{k}-s{seed}"


def count(value, limit):
    return type(value) is int and 0 <= value <= limit


def number(value):
    return (
        type(value) in (int, float)
        and abs(value) <= 1.7976931348623157e308
        and math.isfinite(value)
    )


def equal_number(value, expected):
    return number(value) and math.isclose(value, expected, rel_tol=1e-10, abs_tol=1e-12)


def validate_bank(ref):
    require(isinstance(ref, dict), "missing dual KL reference")
    holdouts = ref.get("holdouts")
    require(
        sha(ref.get("responses_sha256"))
        and sha(ref.get("model_id"))
        and ref.get("schema_version") == 3
        and ref.get("num_prompts_per_domain") == 256
        and ref.get("responses_per_prompt") == 4
        and ref.get("enable_thinking") is False
        and equal_number(ref.get("temperature"), 1)
        and equal_number(ref.get("top_p"), 1)
        and ref.get("top_k") == -1
        and isinstance(holdouts, dict)
        and all(string(holdouts.get(d)) for d in DOMAINS)
        and holdouts["math"] != holdouts["if"],
        "invalid dual S1 KL reference",
    )


def validate_domains(metrics, *, self_score, sparse=False):
    """Validate both domains independently. Return denominators in a fixed order."""
    require(isinstance(metrics, dict), "missing dual forward KL")
    counts = []
    for domain in DOMAINS:
        if sparse and not self_score and domain == "if" and domain not in metrics:
            counts.append(None)
            continue
        m = metrics.get(domain)
        require(isinstance(m, dict), f"missing {domain} forward KL")
        total, n = m.get("forward_kl_nats_sum"), m.get("n_active_tokens")
        require(
            number(total)
            and total >= 0
            and (not self_score or total == 0)
            and type(n) is int
            and n >= 1024
            and type(m.get("n_responses")) is int
            and m["n_responses"] == 1024
            and equal_number(m.get("forward_kl_nats_per_active_token"), total / n)
            and equal_number(m.get("forward_kl_nats_per_response"), total / 1024)
            and (
                total != 0
                or m["forward_kl_nats_per_active_token"]
                == m["forward_kl_nats_per_response"]
                == 0
            ),
            f"invalid {domain} KL sum, units, denominator or self score",
        )
        counts.append(n)
    return tuple(counts)


def index_records(records, expected, name, errors):
    """Never choose one conflicting observation or fill a gap."""
    unique, conflicts = {}, set()
    duplicates = 0
    if not isinstance(records, list):
        records = []
    for row in records:
        step = row.get("step") if isinstance(row, dict) else None
        if type(step) is not int or step not in expected:
            errors.append(f"{name}: invalid step {step}")
        elif step not in unique:
            unique[step] = row
        elif json.dumps(row, sort_keys=True) == json.dumps(
            unique[step], sort_keys=True
        ):
            duplicates += 1
        else:
            conflicts.add(step)
    if conflicts:
        errors.append(f"{name}: conflicting duplicates {sorted(conflicts)}")
        for step in conflicts:
            del unique[step]
    missing = sorted(set(expected) - unique.keys() - conflicts)
    if missing:
        errors.append(f"{name}: {len(missing)} missing, first at {missing[0]}")
    return unique, duplicates


def checkpoint(raw, step, baseline, errors, require_kl, dual, sparse=False):
    def issue(msg):
        errors.append(f"eval {step}: {msg}")

    math_n, if_n = raw.get("math_correct"), raw.get("if_correct")
    if not count(math_n, MATH_N):
        issue("invalid math_correct")
        math_n = None
    if not count(if_n, IF_N):
        issue("invalid if_correct")
        if_n = None
    scores = raw.get("if_pass")
    if not (
        isinstance(scores, dict)
        and len(scores) == IF_N
        and all(key and count(bit, 1) for key, bit in scores.items())
        and sum(scores.values()) == if_n
    ):
        issue("unknown or inconsistent prompt scores")
        scores = None
    elif step and (baseline[1] is None or baseline[1].keys() != scores.keys()):
        issue("unpaired prompt IDs")
        scores = None

    total, tokens = raw.get("kl_sum"), raw.get("active_tokens")
    kl = None
    if require_kl or total is not None or tokens is not None:
        if not number(total) or total < 0 or type(tokens) is not int or tokens <= 0:
            issue("invalid forward KL or active token count")
        elif step == 0 and total != 0:
            issue("S1 forward self KL must be zero")
        elif step and tokens != baseline[0]["active_tokens"]:
            issue("inconsistent S1 prefix token count")
        else:
            kl = total / tokens

    pair = raw.get("forward_kl")
    kl_if = None
    if dual and (
        require_kl or any(f in raw for f in ("forward_kl", "kl_sum", "active_tokens"))
    ):
        counts = validate_domains(
            pair, self_score=step == 0, sparse=sparse and step % 48 != 0
        )
        require(
            kl is not None
            and total == pair["math"]["forward_kl_nats_sum"]
            and tokens == counts[0],
            f"eval {step}: math KL alias mismatch",
        )
        if step:
            require(
                all(
                    n is None or n == baseline[0]["forward_kl"][d]["n_active_tokens"]
                    for d, n in zip(DOMAINS, counts, strict=True)
                ),
                f"eval {step}: KL token count changed",
            )
        if counts[1] is not None:
            kl_if = pair["if"]["forward_kl_nats_sum"] / counts[1]
    elif "forward_kl" in raw:
        raise ValueError("forward_kl requires dual kl_domains")
    ref_math = baseline[0]["math_correct"] if step else math_n
    ref_if = baseline[0]["if_correct"] if step else if_n
    point = {
        "step": step,
        "math_correct": math_n,
        "if_correct": if_n,
        "kl_sum": total,
        "active_tokens": tokens,
        "kl": kl,
        "kl_if": kl_if,
        "gain": None
        if None in (math_n, ref_math)
        else 100 * (math_n - ref_math) / MATH_N,
        "loss": None if None in (if_n, ref_if) else 100 * (ref_if - if_n) / IF_N,
    }
    if pair is not None:
        point["forward_kl"] = pair
    return point, scores


def read_run(key, raw, doc, baseline, base_errors):
    stage, k, seed = key
    name = run_id(*key)
    if raw is None:
        return {
            "id": name,
            "present": False,
            "failed": True,
            "errors": ["missing arm"],
            "complete": False,
            "collapse_step": None,
            "collapse_status": "unknown",
            "insufficient_gain": None,
            "max_gain": None,
            "points": [],
            "scores": {},
        }
    errors = list(base_errors)
    plan = doc.get("plan")
    sparse = stage == "I1" and plan and plan["if_cadence"] == "sparse"
    if plan:
        validate_config(plan, raw)
        if is_balanced(plan):
            require(
                raw.get("protocol_id") == doc["protocol_id"],
                "missing or inconsistent balanced run protocol ID",
            )
            require(
                "id" not in raw or raw["id"] == name, "run ID differs from planned cell"
            )
        elif doc["kind"] == "EXPERIMENT" or "protocol_id" in raw:
            require(
                "protocol_id" in doc and raw.get("protocol_id") == doc["protocol_id"],
                "run protocol ID mismatch",
            )
        require(
            raw.get("s1_id") == doc["s1_id"] and raw.get("cache_id") == doc["cache_id"],
            "run model or cache mismatch",
        )
        require(
            type(raw.get("started_ns")) is int
            and raw["started_ns"] > plan["frozen_at_ns"],
            "stage-2 first start must follow freeze",
        )
        require(
            "wall_seconds" in raw
            and (
                raw["wall_seconds"] is None
                or (number(raw["wall_seconds"]) and raw["wall_seconds"] >= 0)
            ),
            "invalid wall time",
        )
        if raw.get("status") == "complete" and raw["wall_seconds"] is None:
            errors.append("missing wall time")
        if doc["kind"] == "EXPERIMENT":
            source_join(raw, doc["merge"]["s1_source_id"])
            require(
                "execution" in raw and isinstance(raw.get("training_audit"), dict),
                "missing formal training evidence",
            )
        if "execution" in raw:
            event = raw["execution"]
            require(
                isinstance(event, dict)
                and event.get("status") == raw.get("status")
                and type(event.get("started_ns")) is int
                and event["started_ns"] >= raw["started_ns"]
                and all(
                    type(event.get(f)) is type(raw[f]) and event[f] == raw[f]
                    for f in ("model_id", "seed", "stage", "k")
                ),
                "execution record mismatch",
            )
    for field in ("s1_id", "cache_id"):
        if raw.get(field) != doc[field]:
            errors.append(f"mismatched {field}")
    if raw.get("status") != "complete":
        errors.append(f"terminal status: {raw.get('status')}")
    if not number(raw.get("beta")) or raw["beta"] != (0.05 if stage == "I2" else 0):
        errors.append("wrong beta")
    if stage == "I2" and raw.get("bias_corrected") is not True:
        errors.append("unverified I2 bias correction")
    updates, dup_u = index_records(
        raw.get("updates"), range(1, END + 1), "updates", errors
    )
    evals, dup_e = index_records(raw.get("evals"), STEPS[1:], "evals", errors)
    observed = raw.get("training_audit", {}).get("observations", [])
    if plan and doc["kind"] == "EXPERIMENT":
        for row in (raw["execution"], raw["training_audit"], *updates.values()):
            source_join(row, doc["merge"]["s1_source_id"], required=False)
        require(isinstance(raw.get("evals"), list), "missing evaluation records")
        # Check even conflicting duplicates before index_records can omit them.
        for row in raw["evals"]:
            require(
                isinstance(row, dict)
                and type(row.get("step")) is int
                and row["step"] in STEPS[1:],
                "invalid formal evaluation step",
            )
            check_evidence(
                row,
                row["step"],
                doc["kl_reference"],
                allow_savings=sparse,
                require_kl=stage == "I1",
                stage=stage,
                baseline=doc["s1"],
            )
        require(
            isinstance(observed, list)
            and all(isinstance(row, dict) for row in observed)
            and [row.get("step") for row in observed] == sorted(updates),
            "training audit steps mismatch",
        )
        for row in observed:
            source_join(row, doc["merge"]["s1_source_id"], required=False)
            update = updates[row["step"]]
            require(
                type(row.get("seed")) is int
                and type(row.get("k")) is int
                and all(
                    row.get(f) == raw.get(f)
                    for f in ("model_id", "stage", "k", "seed", "beta")
                )
                and row.get("reward_count") == update.get("responses")
                and row.get("reward_sum") == update.get("reward_sum")
                and row.get("finite") is update.get("finite")
                and row.get("policy_lag") == (row["step"] - 1) % k
                and (
                    not is_balanced(plan)
                    or (
                        row.get("repeat") is (stage == "R")
                        and row.get("reuse")
                        == (row["policy_lag"] + 1 if stage == "R" else 1)
                        and row.get("generation_policy_step")
                        == row["step"] - 1 - row["policy_lag"]
                        and row.get("bias_corrected") is (stage == "I2")
                    )
                ),
                "training audit identity, rewards or lag mismatch",
            )
    rewards = []
    for t in range(1, END + 1):
        row = updates.get(t)
        reward = None
        if row:
            if row.get("finite") is not True:
                errors.append(f"update {t}: nonfinite or unknown training state")
            n, wins = row.get("responses"), row.get("reward_sum")
            if (
                type(n) is int
                and n > 0
                and count(wins, n)
                and (not plan or n == 8 * plan["batch"])
            ):
                reward = Fraction(wins, n)
            else:
                errors.append(f"update {t}: invalid raw reward counts")
        rewards.append(reward)
    collapse = collapse_step(rewards)
    all_zero = all(r == 0 for r in rewards)
    points, scores = [baseline[0]], {0: baseline[1]}
    savings_ids = set()
    for step in sorted(evals):
        if plan and doc["kind"] == "EXPERIMENT":
            digest = evals[step].get("kl_evidence", {}).get("savings_sha256")
            if digest is not None:
                savings_ids.add(digest)
                require(len(savings_ids) == 1, "savings decision hash drift within run")
        point, scores[step] = checkpoint(
            evals[step],
            step,
            baseline,
            errors,
            stage == "I1",
            "kl_domains" in doc,
            sparse,
        )
        point["transitions_from_s1"] = transitions(baseline[1], scores[step])
        points.append(point)
    peak = max((p["gain"] for p in points if p["gain"] is not None), default=None)
    known = len(points) == len(STEPS) and all(p["gain"] is not None for p in points)
    target = plan["gain_levels_pp"][-1] if plan else 3
    if (
        doc["kind"] == "EXPERIMENT"
        and stage != "R"
        and known
        and not errors
        and collapse is None
    ):
        require_matched_panels(points, evals, plan["gain_levels_pp"])
    if sparse and stage == "I1" and known and not errors and collapse is None:
        for level in plan["gain_levels_pp"]:
            if level <= peak:
                b = crossing(points, level)
                for side in ("left", "right"):
                    require(
                        b[side]["kl_if"] is not None,
                        f"{name}: missing matched IF KL step {b[side]['step']}",
                    )
    return {
        "id": name,
        **(
            {"s1_source_id": raw["s1_source_id"], "protocol_id": raw["protocol_id"]}
            if doc["kind"] == "EXPERIMENT"
            else {}
        ),
        "model_id": raw.get("model_id"),
        "started_ns": raw.get("started_ns"),
        "wall_seconds": raw.get("wall_seconds"),
        "systems": systems(observed, raw.get("wall_seconds")),
        "terminal": raw.get("status"),
        "present": True,
        "failed": bool(errors),
        "errors": errors,
        "complete": not errors and collapse is None,
        "collapse_status": "collapsed"
        if collapse
        else "unknown"
        if None in rewards
        else "clear",
        "collapse_step": collapse,
        "all_zero_rewards": all_zero if None not in rewards else None,
        "max_gain": peak,
        "insufficient_gain": True if all_zero else peak < target if known else None,
        "duplicates": {"updates": dup_u, "evals": dup_e},
        "points": points,
        "scores": scores,
        "raw_evals": raw.get("evals", []),
    }


def read(doc, *, s1_files=None):
    return read_with_pool(doc, s1_files=s1_files)[0]


def read_with_pool(doc, *, s1_files=None):
    result = _read_with_pool(doc, s1_files=s1_files)
    if doc["kind"] == "EXPERIMENT":
        continuity.replay(doc, s1_files)
        _bind_attempts(doc, result[0])
    return result


def _bind_attempts(doc, runs):
    for row in doc["runs"]:
        runs[pool.key_of(row)].update(
            {k: row[k] for k in ("cell_id", "attempt_id", "terminal_id")}
        )


def _read_with_pool(doc, *, s1_files=None):
    original = doc
    if isinstance(doc, dict) and doc.get("kind") == "HISTORICAL":
        require(
            s1_files and s1_files.archive,
            "historical input requires independent S1 evidence and --archive",
        )
        continuity.historical(doc)
        doc = dict(doc, kind="EXPERIMENT")
    if (
        not isinstance(doc, dict)
        or doc.get("schema") not in (LEGACY, CURRENT, BALANCED, pool.EXPORT)
        or doc.get("kind") not in ("SYNTHETIC", "EXPERIMENT")
    ):
        raise ValueError("expected versioned Cascade input with explicit kind")
    if not all(
        isinstance(doc.get(key), str) and doc[key] for key in ("s1_id", "cache_id")
    ):
        raise ValueError("missing shared S1/cache identity")
    if not isinstance(doc.get("runs"), list) or not isinstance(doc.get("s1"), dict):
        raise ValueError("expected runs array and S1 object")
    balanced = doc["schema"] in (BALANCED, pool.EXPORT)
    frozen = doc.get("stage2_protocol")
    amended = doc["schema"] == pool.EXPORT
    require(
        amended == (isinstance(frozen, dict) and "math_pool" in frozen)
        and (amended or ("pool_history" not in doc and "math_pool" not in doc)),
        "e352 schema and frozen math_pool disagree",
    )
    require(
        balanced == is_balanced(doc.get("plan")), "schema and declared design disagree"
    )
    if doc["schema"] == CURRENT or balanced:
        grid = schedule(doc.get("plan"))
        require(
            "kl_domains" in doc
            and doc["plan"]["s1_gate_model_id"]
            == doc["s1_id"]
            == doc["s1"].get("model_id"),
            "expected dual KL and reloaded S1 ID",
        )
        validate_merge(doc.get("merge"), doc["s1_id"])
        if (
            doc["kind"] == "EXPERIMENT"
            or balanced
            or "protocol_id" in doc
            or "stage2_protocol" in doc
        ):
            validate_protocol(
                doc["plan"],
                doc.get("stage2_protocol"),
                doc.get("protocol_id"),
                kind=doc["kind"],
            )
    else:
        require(
            doc["kind"] == "SYNTHETIC",
            "legacy schema cannot establish formal S1 source evidence",
        )
        require(
            "plan" not in doc
            and "merge" not in doc
            and archived_matrix(doc.get("stage2_protocol", {})),
            "legacy schema cannot contain frozen plan",
        )
        grid = GRID
    raw_runs = {}
    for run in doc["runs"]:
        if not isinstance(run, dict):
            raise ValueError("invalid run")
        key = (run.get("stage"), run.get("k"), run.get("seed"))
        if (
            type(key[1]) is not int
            or type(key[2]) is not int
            or key not in grid
            or key in raw_runs
        ):
            raise ValueError(f"unexpected or duplicate run: {key}")
        raw_runs[key] = run
    if balanced and "missing_arms" in doc:
        require(
            doc["missing_arms"]
            == [run_id(*key) for key in grid if key not in raw_runs],
            "declared missing arms differ from planned cells",
        )
    errors = []
    if not count(doc["s1"].get("step", 0), 0):
        errors.append("S1 must represent step zero")
    dual = "kl_domains" in doc
    if dual or "kl_reference" in doc:
        require(doc.get("kl_domains") == list(DOMAINS), "invalid dual kl_domains")
        ref = doc.get("kl_reference")
        validate_bank(ref)
        require(
            ref["model_id"] == doc["s1_id"]
            and ref["responses_sha256"] == doc["cache_id"],
            "KL reference model or cache mismatch",
        )
    if (doc["schema"] == CURRENT or balanced) and doc["kind"] == "EXPERIMENT":
        check_merge(doc["merge"], s1_files=s1_files)
        ifeval.check_export(original, s1_files)
        source_join(doc["stage2_protocol"], doc["merge"]["s1_source_id"])
        for extra in (doc, doc["plan"], ref):
            source_join(extra, doc["merge"]["s1_source_id"], required=False)
        check_reference(ref, source_id=doc["merge"]["s1_source_id"])
        check_evidence(doc["s1"], 0, ref, allow_savings=False, require_kl=True)
    baseline = checkpoint(doc["s1"], 0, None, errors, True, dual)
    audit = from_export(doc) if amended else None
    parsed = {
        key: read_run(key, raw_runs.get(key), doc, baseline, errors) for key in grid
    }
    if audit:
        for run in parsed.values():
            if (
                run["present"]
                and audit["runs"][run["id"]]["status"] != "complete"
                and not run["failed"]
            ):
                run["complete"] = False
                run["failed"] = True
                run["errors"].append("producer did not verify complete consumption")
    return parsed, audit
