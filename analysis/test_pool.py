"""SYNTHETIC traces and independent EXPECTED_ONLY sampler oracles for e352."""

import copy
from hashlib import sha256
import json
from importlib.util import find_spec
from pathlib import Path
import subprocess
import sys
from unittest import TestCase, skipUnless

from . import pool, test_formal
from .design import validate_protocol
from .e0 import convert
from .inputs import document, records
from .pool_exchange import producer_audit
from .records import read
from .report import analyze
from .synthetic import fixture, pool_run
from .test_e0 import lines, write, MODEL_ID
from .verify_pool import LENGTHS, check_expected, SAMPLE_ID, blob

EXAMPLES = Path(__file__).parent / "examples"
EXPECTED = document(EXAMPLES / "EXPECTED-e352-verification.json")


def exchange(*runs):
    return dict(
        schema=pool.EXCHANGE,
        kind="SYNTHETIC",
        math_pool=pool.POOL.copy(),
        model_id=MODEL_ID,
        runs=list(runs),
    )


class SyntheticPool(TestCase):
    def test_order_and_intersections_against_independent_exchange(self):
        self.assertEqual(pool.digest(pool.POOL), EXPECTED["descriptor_sha256"])
        # Pinned producer output checks every index via the eight digests.
        expected = dict(
            kind="EXPECTED_ONLY",
            math_pool=pool.POOL,
            complete_prompts=1920,
            indices={str(s): list(pool.permutation(s)[:n]) for s, n in LENGTHS.items()},
            order_sha256=EXPECTED["order_sha256"],
            intersections=EXPECTED["expected_intersections"],
        )
        self.assertEqual(len(check_expected(expected)), 28)
        with self.assertRaises(ValueError):
            pool.audit(expected)
        for key, value in (
            ("kind", "EXPERIMENT"),
            ("complete_prompts", 1922),
            ("intersections", {}),
            ("order_sha256", {}),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_expected({**expected, key: value})
        ids = expected["indices"]["4"]
        ids[0], ids[1] = ids[1], ids[0]
        with self.assertRaisesRegex(ValueError, "prompt order"):
            check_expected(expected)

    def test_full_grid_and_no_inference_change(self):
        result = analyze(fixture("e352"))
        original = analyze(fixture("balanced"))
        for field in ("H1", "H2", "H2_if", "H2_comparison"):
            self.assertEqual(result[field], original[field])
        a = result["pool_audit"]
        self.assertEqual(
            (a["nominal"], a["block_prompts"], a["complete_prompts"]), (1922, 64, 1920)
        )
        self.assertFalse(a["original_gate_passed"])
        self.assertEqual((len(a["runs"]), a["status"]), (29, "complete"))
        for field in ("i1_intersections", "p1_i1_intersections"):
            self.assertEqual(len(a[field]), 10)
            for row in a[field]:
                key = "/".join(sorted(map(str, row["seeds"])))
                self.assertEqual(
                    row["intersection"], EXPECTED["expected_intersections"][key]
                )
                self.assertEqual(row["status"], "complete")
        for label in ("I1-k1-s1", "I1-k2-s1", "I1-k4-s1", "I1-k8-s1", "I2-k8-s1"):
            self.assertEqual(
                a["runs"][label]["order_sha256"], EXPECTED["order_sha256"]["1"]
            )
        for label, fresh, initial, zeros in (
            ("G0-k8-s42", 128, 64, 16),
            ("P1-k1-s101", 384, 8, 2),
            ("I1-k8-s1", 1152, 64, 16),
            ("I1-k4-s1", 1152, 32, 8),
            ("I2-k8-s2", 1152, 64, 16),
            ("R-k8-s1", 144, 8, 2),
        ):
            r = a["runs"][label]
            self.assertEqual(r["fresh_prompts"], fresh)
            self.assertEqual(
                r["initial"],
                dict(generated_groups=initial, zero_groups=zeros, fraction=0.25),
            )
            self.assertEqual(r["updated"]["generated_groups"], fresh - initial)
            self.assertEqual(r["updated"]["zero_groups"], (fresh - initial) * 3 // 8)
        self.assertEqual(a["runs"]["R-k8-s1"]["consumed_prompts"], 1152)
        self.assertEqual(a["runs"]["R-k8-s1"]["consumed"]["zero_groups"], 424)
        self.assertEqual(a["runs"]["R-k8-s1"]["consumed"]["generated_groups"], 1152)

    def test_partial_common_prefix_and_missing(self):
        data = exchange(
            *(
                pool_run("I1", k, s, MODEL_ID, steps=2 if (k, s) == (4, 1) else None)
                for k in (1, 2, 4, 8)
                for s in (1, 2)
            )
        )
        partial = next(r for r in data["runs"] if (r["k"], r["seed"]) == (4, 1))
        partial["reason"] = "SyntheticFailure"
        out = pool.audit(data)
        self.assertEqual(out["status"], "incomplete")
        self.assertEqual(out["runs"]["I1-k4-s1"]["status"], "failed_prefix")
        self.assertEqual(out["runs"]["I1-k4-s1"]["updated"]["fraction"], None)
        self.assertEqual(out["runs"]["I1-k4-s1"]["reason"], "SyntheticFailure")
        pair = out["i1_intersections"][0]
        self.assertEqual(pair["lengths"], [16, 1152])
        self.assertEqual(pair["status"], "prefix")
        self.assertEqual(
            pair["intersection"],
            len(
                set(
                    partial["observations"][0]["prompt_ids"]
                    + partial["observations"][1]["prompt_ids"]
                )
                & set(pool.permutation(2)[:1152])
            ),
        )
        self.assertIsNone(out["p1_i1_intersections"][0]["intersection"])
        del partial["observations"][0]["active_groups"]
        self.assertIsNone(
            pool.audit(data)["runs"]["I1-k4-s1"]["initial"]["zero_groups"]
        )
        del partial["observations"][0]["prompt_ids"]
        out = pool.audit(data)
        self.assertIsNone(out["i1_intersections"][0]["intersection"])
        self.assertEqual(out["runs"]["I1-k4-s1"]["status"], "unknown")

    def test_wrong_seed_swapped_rehashed_and_repeated_rows(self):
        for stage in ("I1", "P1", "I2", "R"):
            source = pool_run(stage, 8, 101 if stage == "P1" else 1, MODEL_ID, steps=9)
            for change in (
                "seed",
                "swap",
                "repeat",
                "missing",
                "reuse",
                "generation",
                "active",
                "fraction",
                "bool",
                "digest",
            ):
                with self.subTest(stage=stage, change=change):
                    run = copy.deepcopy(source)
                    rows = run["observations"]
                    if change == "seed":
                        run["seed"] += 1
                    if change == "swap":
                        rows[0]["prompt_ids"].reverse()
                    if change == "repeat":
                        rows[8]["prompt_ids"] = rows[0]["prompt_ids"]
                    if change == "missing":
                        rows.pop(1)
                    if change == "reuse":
                        rows[1]["reuse"] = 1 if stage == "R" else 2
                    if change == "generation":
                        rows[1]["generation_policy_step"] = 1
                    if change == "active":
                        rows[1]["active_groups"] = 9
                    if change == "fraction":
                        rows[1]["frac_reward_zero_std"] = 0
                    if change == "bool":
                        rows[0]["prompt_ids"][0] = True
                    run["order_sha256"] = pool.digest(
                        [i for r in rows for i in r["prompt_ids"]]
                    )
                    if change == "digest":
                        run["order_sha256"] = "f" * 64
                    with self.assertRaises(ValueError):
                        pool.audit(exchange(run))
        with self.assertRaisesRegex(ValueError, "duplicate pool"):
            pool.audit(exchange(source, source))
        reused = source["observations"][1]
        reused.update(active_groups=4, frac_reward_zero_std=0.5)
        with self.assertRaisesRegex(ValueError, "reused"):
            pool.audit(exchange(source))

    def test_protocol_and_forged_aliases(self):
        doc = fixture("e352")
        plan, p = doc["plan"], doc["stage2_protocol"]
        for key, value in (
            ("eligible_count", 1920),
            ("eligible_count", 1922.0),
            ("batch_prompts", 16),
            ("batch_prompts", True),
            ("revision", "older"),
            ("pool_sha256", "d" * 64),
            ("filter_sha256", "a" * 64),
            ("pool_sha256", pool.POOL["pool_sha256"].upper()),
        ):
            with self.subTest(field=key):
                changed = dict(p, math_pool={**pool.POOL, key: value})
                for digest in (doc["protocol_id"], pool.digest(changed)):
                    with self.assertRaises(ValueError):
                        validate_protocol(plan, changed, digest)
        for alias in (
            "data_sha256",
            "output_sha256",
            "filter_sha256",
            "decisions_sha256",
        ):
            changed = {**p, alias: "c" * 64}
            with self.assertRaises(ValueError):
                validate_protocol(plan, changed, pool.digest(changed))
        wrong = dict(p, batch=16)
        with self.assertRaises(ValueError):
            validate_protocol(dict(plan, batch=16), wrong, pool.digest(wrong))
        for bad in (
            dict(doc, kind="EXPERIMENT"),
            dict(doc, schema="cascade-balanced-1"),
            dict(doc, stage2_protocol={f: v for f, v in p.items() if f != "math_pool"}),
        ):
            with self.assertRaises(ValueError):
                read(bad)
        for key, value in (
            ("data_sha256", "d" * 64),
            ("order_sha256", None),
            ("training_audit", None),
        ):
            bad = dict(doc, runs=[{**doc["runs"][0], key: value}])
            with self.assertRaises(ValueError):
                read(bad)
        self.assertNotIn("pool_audit", analyze(fixture("balanced")))

    def test_cli_exchange(self):
        path = EXAMPLES / "SYNTHETIC-e352-prefix.json"
        result = json.loads(
            subprocess.check_output(
                [sys.executable, "-m", "analysis", "--pool-audit", path]
            )
        )
        self.assertEqual(result["kind"], "SYNTHETIC")
        self.assertEqual(result["runs"]["R-k8-s1"]["fresh_prompts"], 8)
        self.assertEqual(result["runs"]["I1-k8-s1"]["fresh_prompts"], 16)
        self.assertEqual(result["status"], "incomplete")
        with self.assertRaises(ValueError):
            pool.audit(dict(document(path), kind="EXPERIMENT"))

    @skipUnless(find_spec("jsonschema"), "optional schema checker")
    def test_schema(self):
        from jsonschema import Draft202012Validator

        schema = document(Path(__file__).with_name("input.schema.json"))
        Draft202012Validator.check_schema(schema)
        validator = Draft202012Validator(schema)
        doc = fixture("e352")
        doc["runs"] = doc["runs"][-1:]
        validator.validate(doc)
        for field in pool.POOL:
            block = doc["stage2_protocol"]["math_pool"]
            value = block.pop(field)
            self.assertFalse(validator.is_valid(doc))
            block[field] = value
        del doc["runs"][0]["training_audit"]["observations"][0]["prompt_ids"]
        self.assertFalse(validator.is_valid(doc))


def producer_case(fake, stage, k, seed, p):
    """De-identified E0 metric layout with an interrupted, 16-update SYNTHETIC run."""
    base, config, rows = fake.balanced_case(stage, k, seed)
    spec = document(fake.path)
    spec["protocol_id"] = config["protocol_id"] = pool.digest(p)
    spec["plan"]["frozen_at_ns"] = clock = p["frozen_at_ns"]
    write(fake.root / "frozen.json", p)
    write(fake.path, spec)
    config["data_sha256"] = pool.POOL["pool_sha256"]
    config["math_pool"] = pool.POOL.copy()
    write(base / "run.json", config)
    events = list(records(base / "events.jsonl"))
    for event in events:
        event.update(
            data_sha256=config["data_sha256"], started_ns=clock + 1, job_id="SYNTHETIC"
        )
        if "ended_ns" in event:
            event["ended_ns"] = clock + 2
    lines(base / "events.jsonl", events)
    write(base / "execution.json", events[-1])
    sample = pool_run(stage, k, seed, MODEL_ID, steps=len(rows))
    for row, obs in zip(rows, sample["observations"], strict=True):
        row.update(obs)
        start = (row["generation_policy_step"] if stage == "R" else row["step"] - 1) * 8
        row["groups"] = [
            dict(
                prompt_id=prompt, group_id=g, exposure_ids=list(range(8 * g, 8 * g + 8))
            )
            for g, prompt in enumerate(row.pop("prompt_ids"), start)
        ]
    lines(base / "metrics.jsonl", rows)
    return base, rows


class SyntheticPoolIntegration(TestCase):
    def test_full_producer_history_and_failed_terminal(self):
        doc = fixture("e352")
        runs = []
        for raw in doc["pool_history"]["runs"] + doc["runs"]:
            stage, k, seed = pool.key_of(raw)
            if stage in ("G0", "P1"):
                rows = raw["observations"]
            else:
                rows = raw["training_audit"]["observations"]
                raw["run_sha256"] = pool.digest([stage, k, seed])
                raw["execution"] = dict(
                    stage=stage,
                    k=k,
                    seed=seed,
                    model_id=doc["s1_id"],
                    job_id="SYNTHETIC",
                    started_ns=2,
                    status="complete",
                )
            indices = [i for row in rows for i in row["prompt_ids"]]
            fresh = [i for row in rows if row["reuse"] == 1 for i in row["prompt_ids"]]
            n = 8 if stage == "R" else 8 * k
            m = len(fresh) - n
            zeros = n // 4 + 3 * m // 8
            runs.append(
                dict(
                    stage=stage,
                    k=k,
                    seed=seed,
                    model_id=doc["s1_id"],
                    steps=len(rows),
                    indices=indices,
                    fresh=fresh,
                    order_sha256=raw["order_sha256"],
                    status="complete",
                    terminal="COMPLETED",
                    complete=True,
                    job="SYNTHETIC",
                    protocol_id=raw.get("protocol_id", "f" * 64),
                    run_sha256=pool.digest([stage, k, seed]),
                    counts=dict(
                        initial=dict(zero=n // 4, groups=n),
                        updated=dict(zero=3 * m // 8, groups=m),
                        consumed=dict(
                            zero=zeros * (8 if stage == "R" else 1), groups=len(indices)
                        ),
                    ),
                )
            )
        pairs = {
            k: v for k, v in EXPECTED["expected_intersections"].items() if "42" not in k
        }
        doc["pool_history"] = dict(
            kind="SYNTHETIC",
            complete_prompts=1920,
            math_pool=pool.POOL,
            intersections=pairs,
            runs=runs,
        )
        out = analyze(doc)
        self.assertEqual(out["pool_audit"]["status"], "complete")
        self.assertEqual(
            out["pool_audit"]["runs"]["R-k8-s1"]["consumed"]["zero_groups"], 424
        )
        self.assertEqual(len(out["H2"]["rows"]), 20)
        # A complete training event alone cannot override a failed parent.
        next(r for r in runs if pool.key_of(r) == ("I1", 2, 4)).update(
            terminal="FAILED", complete=False
        )
        out = analyze(doc)
        self.assertEqual(out["I1"]["completion"]["failed"], ["I1-k2-s4"])
        self.assertEqual(out["H1"]["status"], "unavailable")
        self.assertIsNone(out["H2_comparison"]["winner"])

    def test_frozen_sample_and_producer_join(self):
        p = json.loads(blob("docs/g0/SYNTHETIC-e352.json", SAMPLE_ID))
        for stage, k, seed in [
            ("I1", k, s) for k in (2, 4) for s in (4, 5)
        ] + pool.CONTROLS:
            with self.subTest(stage=stage, k=k, seed=seed):
                fake = test_formal.SyntheticFormal()
                self.addCleanup(fake.doCleanups)
                fake.setUp()
                base, rows = producer_case(fake, stage, k, seed, p)
                indices = [
                    group["prompt_id"] for row in rows for group in row["groups"]
                ]
                fresh = indices[:8] + indices[64:72] if stage == "R" else indices
                n = 8 if stage == "R" else k * 8
                m = len(fresh) - n
                zeros = n // 4 + 3 * m // 8
                counts = dict(
                    initial=dict(groups=n, zero=n // 4),
                    updated=dict(groups=m, zero=3 * m // 8),
                    consumed=dict(groups=128, zero=zeros * (8 if stage == "R" else 1)),
                )
                cell = dict(
                    stage=stage,
                    k=k,
                    seed=seed,
                    job="SYNTHETIC",
                    terminal="FAILED",
                    status="crashed",
                    complete=False,
                    error="RuntimeError",
                    steps=16,
                    indices=indices,
                    fresh=fresh,
                    counts=counts,
                    order_sha256=pool.digest(indices),
                    model_id=MODEL_ID,
                    protocol_id=SAMPLE_ID,
                    run_sha256=sha256((base / "run.json").read_bytes()).hexdigest(),
                )
                sidecar = dict(
                    kind="SYNTHETIC",
                    math_pool=pool.POOL,
                    complete_prompts=1920,
                    intersections={},
                    runs=[cell],
                )
                write(fake.root / "history.json", sidecar)
                write(fake.path, dict(document(fake.path), pool_history="history.json"))
                doc = convert(fake.path)
                report = analyze(doc)
                result = report["pool_audit"]["runs"][pool.name((stage, k, seed))]
                self.assertEqual(report["protocol_id"], SAMPLE_ID)
                self.assertEqual(result["status"], "failed_prefix")
                self.assertEqual(
                    result["consumed"]["zero_groups"], counts["consumed"]["zero"]
                )
                self.assertEqual(report["H2_comparison"]["status"], "unavailable")
                for field, value in (
                    ("job", "other"),
                    ("run_sha256", "b" * 64),
                    ("protocol_id", "f" * 64),
                    ("fresh", fresh[::-1]),
                    ("order_sha256", "e" * 64),
                    ("complete", True),
                ):
                    other = dict(sidecar, runs=[{**cell, field: value}])
                    with self.assertRaises(ValueError):
                        read(dict(doc, pool_history=other))
                # Internally coherent totals still disagree with logged active_groups.
                forged = copy.deepcopy(sidecar)
                changed = forged["runs"][0]["counts"]
                changed["initial"]["zero"] += 1
                changed["consumed"]["zero"] += 8 if stage == "R" else 1
                with self.assertRaisesRegex(ValueError, "producer mismatch"):
                    read(dict(doc, pool_history=forged))
                with self.assertRaisesRegex(ValueError, "kind"):
                    read(dict(doc, pool_history=dict(sidecar, kind="OBSERVED")))
                config = document(base / "run.json")
                del config["math_pool"]
                write(base / "run.json", config)
                with self.assertRaisesRegex(ValueError, "math_pool"):
                    convert(fake.path)

    def test_partial_wave_producer_counts(self):
        # 19a5da4's three-update R oracle. Seven inactive groups, reused three times.
        ids = [1343, 877, 1166, 1113, 259, 132, 809, 1598]
        cell = dict(
            stage="R",
            k=8,
            seed=1,
            job="SYNTHETIC",
            terminal="FAILED",
            status="incomplete",
            complete=False,
            steps=3,
            indices=ids * 3,
            fresh=ids,
            order_sha256=pool.digest(ids * 3),
            counts=dict(
                initial=dict(groups=8, zero=7),
                updated=dict(groups=0, zero=0),
                consumed=dict(groups=24, zero=21),
            ),
            model_id=MODEL_ID,
            protocol_id="a" * 64,
            run_sha256="b" * 64,
        )
        report = dict(
            kind="SYNTHETIC",
            math_pool=pool.POOL,
            complete_prompts=1920,
            intersections={},
            runs=[cell],
        )
        out = producer_audit(report)["runs"]["R-k8-s1"]
        self.assertEqual(out["initial"]["fraction"], 7 / 8)
        self.assertEqual(out["consumed"]["zero_groups"], 21)
        self.assertIsNone(out["updated"]["fraction"])
        with self.assertRaises(ValueError):
            producer_audit(dict(report, intersections={"1/2": 0}))
        cell["counts"]["consumed"]["zero"] = 20
        with self.assertRaisesRegex(ValueError, "R consumed"):
            producer_audit(report)

    def test_converted_groups_and_negative_cases(self):
        for stage, k, seed in (("I1", 4, 5), ("I2", 8, 1), ("R", 8, 2)):
            fake = test_formal.SyntheticFormal()
            self.addCleanup(fake.doCleanups)
            fake.setUp()
            p = fixture("e352")["stage2_protocol"]
            p["stage1_id"] = MODEL_ID
            base, rows = producer_case(fake, stage, k, seed, p)
            out = convert(fake.path)
            self.assertEqual(out["schema"], pool.EXPORT)
            stats = analyze(out)["pool_audit"]["runs"][pool.name((stage, k, seed))]
            self.assertEqual(stats["status"], "failed_prefix")
            self.assertEqual(stats["fresh_prompts"], 16 if stage == "R" else 128)
            for change in ("duplicate", "missing", "swapped", "exposure", "group_id"):
                with self.subTest(change=change, stage=stage):
                    bad = copy.deepcopy(rows)
                    if change == "duplicate":
                        bad.append(bad[-1])
                    if change == "missing":
                        bad.pop(0)
                    if change == "swapped":
                        bad[0]["groups"][0]["prompt_id"] = bad[0]["groups"][1][
                            "prompt_id"
                        ]
                    if change == "exposure":
                        bad[0]["groups"][0]["exposure_ids"][0] = 1
                    if change == "group_id":
                        bad[0]["groups"][0]["group_id"] = False
                    lines(base / "metrics.jsonl", bad)
                    with self.assertRaises(ValueError):
                        convert(fake.path)
