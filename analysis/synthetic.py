"""SYNTHETIC recovery fixtures only. No experimental inputs."""

import json
from hashlib import sha256

from .records import END, GRID, STEPS
from .design import BALANCED, COUNTS, CURRENT, schedule
from . import pool


def pool_run(stage, k, seed, model_id, *, steps=None):
    """SYNTHETIC prompt indices and group counts, with no question or answer text."""
    limit = pool.STEPS[stage]
    steps = limit if steps is None else steps
    order = pool.permutation(seed)
    rows = []
    for i in range(steps):
        generated = i - i % k
        start = (i // k if stage == "R" else i) * 8
        active = 6 if generated == 0 else 5
        rows.append(
            dict(
                step=i + 1,
                prompt_ids=list(order[start : start + 8]),
                reuse=i % k + 1 if stage == "R" else 1,
                generation_policy_step=generated,
                prompt_groups=8,
                active_groups=active,
                frac_reward_zero_std=(8 - active) / 8,
            )
        )
    return dict(
        kind="SYNTHETIC",
        stage=stage,
        k=k,
        seed=seed,
        model_id=model_id,
        data_sha256=pool.POOL["pool_sha256"],
        status="complete" if steps == limit else "crashed",
        order_sha256=pool.digest([i for row in rows for i in row["prompt_ids"]]),
        observations=rows,
    )


def e352_fixture(cadence):
    doc = fixture("balanced", cadence=cadence)
    model = doc["s1_id"]
    p = doc["stage2_protocol"]
    p["math_pool"] = pool.POOL.copy()
    doc.update(
        schema=pool.EXPORT,
        protocol_id=pool.digest(p),
        pool_history=dict(
            schema=pool.EXCHANGE,
            kind="SYNTHETIC",
            model_id=model,
            math_pool=pool.POOL.copy(),
            runs=[pool_run(*key, model) for key in [("G0", 8, 42), *pool.PILOT]],
        ),
    )
    for run in doc["runs"]:
        sample = pool_run(run["stage"], run["k"], run["seed"], model)
        for row in sample["observations"]:
            row.update(
                {f: run[f] for f in ("k", "seed", "stage", "repeat", "model_id")}
            )
        run.update(
            protocol_id=doc["protocol_id"],
            math_pool=pool.POOL.copy(),
            data_sha256=sample["data_sha256"],
            order_sha256=sample["order_sha256"],
            training_audit=dict(observations=sample["observations"], duplicates=0),
        )
    return doc


def synthetic_plan(model_id, design="standard", i2=2, cadence="full"):
    plan = dict(
        design=design,
        i1_counts=COUNTS[design].copy(),
        i2_count=i2,
        learning_rate=1e-5,
        batch=8,
        if_cadence=cadence,
        frozen_at_ns=1,
        s1_gate_model_id=model_id,
        p1_step48_means_pp={"1": 6.49, "8": 7.1},
        gain_levels_pp=[1.28, 2.56, 3.84, 5.12, 6.4],
    )

    if design == "balanced":
        plan.update(
            i1_seeds=[1, 2, 3, 4, 5], r_count=2, p1_step48_means_pp={"1": 6.4, "8": 7.1}
        )
    return plan


def synthetic_protocol(plan):
    """Synthetic P1 cells are declared independently of the generated I1 outcomes."""
    p = dict(
        kind="SYNTHETIC",
        design="balanced",
        cut_level=0,
        stage1_id=plan["s1_gate_model_id"],
        shared_lr=plan["learning_rate"],
        batch=plan["batch"],
        budget_ok=True,
        i1_seeds=[1, 2, 3, 4, 5],
        i1_seeds_per_k=5,
        i1_counts=[5, 5, 5, 5],
        i2_count=2,
        r_count=2,
        if_cadence=plan["if_cadence"],
        frozen_at_ns=plan["frozen_at_ns"],
        grid_pp=plan["gain_levels_pp"].copy(),
        p1=[
            dict(
                k=k,
                seed=s,
                lr=plan["learning_rate"],
                complete=True,
                collapse=False,
                step=48,
                gain_pp=g,
            )
            for k, gains in ((1, (6.2, 6.6)), (8, (7.0, 7.2)))
            for s, g in zip((101, 102), gains, strict=True)
        ],
    )
    return p, sha256(
        json.dumps(p, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def fixture(model="kl", *, design="standard", i2=2, cadence="full"):
    if model == "e352":
        return e352_fixture(cadence)
    balanced = model == "balanced"
    if balanced:
        design = "balanced"
    current = model == "v22" or balanced
    if current:
        model = "dual"
    plan = synthetic_plan("a" * 64, design, i2, cadence) if current else None
    if model not in ("kl", "k", "dual"):
        raise ValueError("unknown synthetic model")

    def point(t, slope, drift):
        passed = 410 - t * slope
        result = {
            "if_correct": passed,
            "math_correct": 200 + 5 * t,
            "if_pass": {f"fake-{i:03}": int(i < passed) for i in range(541)},
            "kl_sum": 10 * t * drift,
            "active_tokens": 10000,
        }
        if model == "dual":
            result["forward_kl"] = {
                d: dict(
                    n_active_tokens=n,
                    n_responses=1024,
                    forward_kl_nats_sum=total,
                    forward_kl_nats_per_active_token=total / n,
                    forward_kl_nats_per_response=total / 1024,
                )
                for d, n, total in (
                    ("math", 10000, 10 * t * drift),
                    ("if", 20000, 3 * t * slope),
                )
            }
        return result

    shared = {"s1_id": "SYNTHETIC-S1", "cache_id": "SYNTHETIC-prefixes"}
    if model == "dual":
        shared = dict(s1_id="a" * 64, cache_id="b" * 64)
    if balanced:
        protocol, digest = synthetic_protocol(plan)
    runs = []
    for stage, k, seed in schedule(plan) if current else GRID:
        logk = k.bit_length() - 1
        drift = 2 * seed + 2 * logk
        slope = drift + (3 * logk if model == "k" else 0) - (2 if stage == "I2" else 0)
        if model == "dual":
            drift = seed
            slope = 2 * seed + logk
            if balanced:
                slope = (2 + logk) * seed + {"I1": 0, "I2": -1, "R": 1}[stage]
        run = dict(
            shared,
            stage=stage,
            k=k,
            seed=seed,
            status="complete",
            beta=0.05 if stage == "I2" else 0,
        )
        if balanced:
            run.update(
                repeat=stage == "R",
                reference_model_id=shared["s1_id"],
                protocol_id=digest,
            )
        if stage == "I2":
            run["bias_corrected"] = True
        run["updates"] = [
            {"step": t, "finite": True, "reward_sum": 32, "responses": 64}
            for t in range(1, END + 1)
        ]
        run["evals"] = [dict(point(t // 16, slope, drift), step=t) for t in STEPS[1:]]
        if current:
            run.update(
                learning_rate=1e-5,
                batch=8,
                model_id=shared["s1_id"],
                started_ns=2,
                wall_seconds=144.0,
            )
            if stage == "I1" and cadence == "sparse":
                # 6.4 pp is in [6,7], step 128 is outside all first brackets.
                del run["evals"][7]["forward_kl"]["if"]
        runs.append(run)
    doc = dict(
        shared, schema="cascade-v2.1-1", kind="SYNTHETIC", s1=point(0, 0, 0), runs=runs
    )
    if model == "dual":
        doc.update(
            kl_domains=["math", "if"],
            kl_reference=dict(
                model_id=shared["s1_id"],
                responses_sha256=shared["cache_id"],
                schema_version=3,
                num_prompts_per_domain=256,
                responses_per_prompt=4,
                enable_thinking=False,
                temperature=1,
                top_p=1,
                top_k=-1,
                holdouts={"math": "fake-math", "if": "fake-if"},
            ),
        )
    if current:
        doc["s1"]["model_id"] = shared["s1_id"]
        doc.update(
            schema=CURRENT,
            plan=plan,
            merge=dict(
                model_id=shared["s1_id"],
                premerge_to_reload_max_abs=0.002,
                premerge_to_reload_mean_abs=0.001,
            ),
        )
    if balanced:
        doc.update(schema=BALANCED, stage2_protocol=protocol, protocol_id=digest)
    return doc
