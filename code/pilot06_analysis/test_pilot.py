"""CPU-only, entirely SYNTHETIC. No model or real response material."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from .__main__ import main
from .common import POOL, RECIPE, Invalid, device, digest, parse, read, protocol
from .report import analyze, costs
from .synthetic import fixture, start, arm, put
from .training import training


class Pilot(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(prefix="SYNTHETIC-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def build(self, pairs=2, gain=28, *, sparse=False):
        plan = fixture(self.root, pairs, sparse=sparse)
        self.args = (self.root, plan, *start(self.root, plan, gain))

    def cli(self, *args):
        stream = io.StringIO()
        with (
            patch(
                "sys.argv",
                ["pilot06_analysis", "--root", str(self.root), *map(str, args)],
            ),
            redirect_stdout(stream),
        ):
            rc = main()
        return rc, json.loads(stream.getvalue()) if stream.getvalue() else None

    def report(self):
        return analyze(self.root, synthetic=True)

    def test_af37b6d_writer_hash_vectors(self):
        # SYNTHETIC in-memory vectors for design({}, n, {}, 123, schedule).
        # They lack input/runtime pins and cannot be used as an experiment.
        for pairs, sparse, expected in (
            (
                2,
                False,
                "72206c510fce0870b8454f8b2febefaab8aec698defe418ca4662e73f38c9312",
            ),
            (
                3,
                False,
                "7aab4a625ec343bd983f5a35e6ebd9529775bd11dbd9691e8c9b1ba7bd9fdb5d",
            ),
            (
                2,
                True,
                "04c240338c9a947343948dd8ca573ae7d3f5c8a18b079606089f5cc730c64236",
            ),
        ):
            p = fixture(self.root, pairs, sparse=sparse)
            for key in ("protocol_id", "ifeval_protocol_id", "base_model_id"):
                del p[key]
            p.update(
                kind="EXPERIMENT",
                synthetic=False,
                recipe=RECIPE,
                math_pool=POOL,
                frozen_at_ns=123,
                smoke={},
            )
            self.assertEqual(digest(p), expected)

    def test_freeze_rejects_wrong_schedule_even_with_recomputed_id(self):
        full = fixture(self.root)
        self.assertNotIn("schedule", full)
        short = [0, 16, 144]
        for overrides in (
            dict(schedule="full"),
            dict(schedule=None),
            dict(schedule="sparse"),
            dict(eval_steps=short),
            dict(schedule="sparse", eval_steps=[0, 16.0, 144]),
            dict(schedule="sparse", eval_steps=[0, 16, 32, 144]),
            dict(schedule="sparse", eval_steps=[0, 144, 16]),
            dict(schedule="sparse", eval_steps=[0, 16, 16, 144]),
            dict(schedule="sparse", eval_steps=[0, 16, 144], save_steps=16),
            dict(eval_steps=[False, *full["eval_steps"][1:]]),
        ):
            with self.subTest(overrides=overrides):
                data = dict(full, **overrides)
                del data["protocol_id"]
                key = digest(data)
                put(self.root / "protocol.json", dict(data, protocol_id=key))
                put(self.root / "evidence/freeze.json", dict(protocol_id=key))
                with self.assertRaises(Invalid):
                    protocol(self.root, True)
        fixture(self.root, 3, sparse=True)
        with self.assertRaises(Invalid):
            protocol(self.root, True)
        sparse = fixture(self.root, sparse=True)
        self.assertNotEqual(full["protocol_id"], sparse["protocol_id"])
        put(self.root / "protocol.json", dict(sparse, protocol_id=full["protocol_id"]))
        with self.assertRaisesRegex(Invalid, "digest"):
            protocol(self.root, True)
        put(self.root / "protocol.json", full)
        with self.assertRaisesRegex(Invalid, "freeze"):
            protocol(self.root, True)

    def test_sparse_incremental_and_complete(self):
        self.build(sparse=True)
        for seed in (1, 2):
            for k in (4, 1):
                arm(*self.args, k, seed)
            rc, r = self.cli("--synthetic")
            self.assertEqual(r["schedule"], "sparse")
            self.assertEqual(r["eval_steps"], [0, 16, 144])
            self.assertEqual(r["completed_pairs"], list(range(1, seed + 1)))
            self.assertEqual(rc, 2 if seed == 1 else 0)
            self.assertEqual(r["status"], "diagnostic" if seed == 1 else "complete")
            if seed == 1:
                self.assertNotIn("effects", r)
                self.assertEqual(
                    [i["component"] for i in r["issues"]], ["I1-k4-s2", "I1-k1-s2"]
                )
                self.assertEqual(
                    r["partial_effects"]["pairs"][0]["if_loss_k4_minus_k1"]["count"], 2
                )
        self.assertEqual(r["issues"], [])
        self.assertNotIn("partial_effects", r)
        for name, run in r["runs"].items():
            points = run["evaluations"]
            self.assertEqual(
                [p["step"] for p in points],
                [0] if name in ("base", "S1") else [16, 144],
            )
            for p in points:
                self.assertTrue(p["verified"])
                self.assertEqual(len(p["correct"]), 2 if p["step"] == 16 else 5)
                self.assertEqual(
                    set(p.get("kl", {})), set() if name == "base" else {"if", "math"}
                )
        stats = r["effects"]
        self.assertEqual(stats["if_ids"][:2], ["1122", "1129"])
        self.assertEqual(len(stats["math_ids"]), 500)
        # For 1129 only k4 gains one prompt under a (seed 1), b (seed 2)
        # or ! (both). Independent minima would incorrectly give 2 instead of 2.5.
        for seed, p in enumerate(stats["pairs"], 1):
            self.assertEqual(
                p["if_difference_by_prompt"],
                [int(390 - 2 * seed < i <= 390) for i in range(541)],
            )
            self.assertEqual(
                p["math_difference_by_prompt"],
                [int(131 + seed <= i < 134 + seed) for i in range(500)],
            )
            self.assertEqual(
                p["if_difference_sensitivity"],
                dict(
                    frozen=2 * seed,
                    min=2 * seed - 1,
                    max=2 * seed,
                    literal=2 * seed - 1,
                ),
            )
        for key, value in dict(frozen=300, min=250, max=300, literal=200).items():
            self.assertAlmostEqual(
                stats["mean_if_loss_sensitivity_pp"][key], value / 541
            )
        # Observing fewer evaluation points must not relax the training chain.
        (self.root / "evidence/runs/I1-k4-s2/step-032.json").unlink()
        r = self.report()
        self.assertEqual(r["status"], "diagnostic")
        self.assertNotIn("effects", r)
        self.assertNotIn("partial_effects", r)

    def test_sparse_rejects_extras_and_damaged_pairs(self):
        self.build(sparse=True)
        for k in (4, 1):
            arm(*self.args, k, 1)
        for rel in (
            "eval/I1-k4-s1/032",
            "evidence/eval/I1-k1-s1/048",
            "eval/I1-k1-s1/000",
        ):
            path = self.root / rel
            path.mkdir(parents=True)
            r = self.report()
            self.assertNotIn("partial_effects", r)
            self.assertIn("unplanned", r["issues"][0]["reason"])
            path.rmdir()
        path = self.root / "eval/I1-k4-s1/016/kl.json"
        kl = read(path)
        del kl["metrics"]["if"]
        put(path, kl)
        (self.root / "eval/I1-k1-s1/144/summary.json").unlink()
        r = self.report()
        self.assertEqual(
            [i["component"] for i in r["issues"][:2]], ["I1-k4-s1/016", "I1-k1-s1/144"]
        )
        self.assertEqual(r["completed_pairs"], [])
        self.assertNotIn("partial_effects", r)

    def test_sparse_cannot_relabel_full_gate(self):
        self.build()
        fixture(
            self.root, sparse=True
        )  # replace plan AND receipt, retain original data
        rc, r = self.cli("--synthetic", "--gate")
        self.assertEqual((rc, r["status"]), (2, "diagnostic"))
        self.assertIn("protocol_id", r["issues"][0]["reason"])
        self.assertNotIn("gate", r)
        self.build(sparse=True)
        (self.root / "evidence/eval/S1/016").mkdir(parents=True)
        self.assertNotIn("gate", self.report())

    def test_gpu_receipts(self):
        for name in ("NVIDIA RTX A5000", "NVIDIA GeForce RTX 3090"):
            for size in (22 << 30, 23 << 30, 24 << 30):
                device(dict(name=name, bytes=size, cuda="12.4"))
            for size in (True, float(23 << 30), (22 << 30) - 1, (24 << 30) + 1):
                with self.assertRaises(Invalid):
                    device(dict(name=name, bytes=size, cuda="12.4"))
        for name in ("NVIDIA RTX A5000 MIG", "RTX 3090", "NVIDIA GeForce RTX 3090 Ti"):
            with self.assertRaises(Invalid):
                device(dict(name=name, bytes=24 << 30, cuda="12.4"))
        with self.assertRaises(Invalid):
            device(dict(name="NVIDIA RTX A5000", bytes=24 << 30, cuda="12.3"))

    def test_gate_boundaries_and_isolation(self):
        for gain in (27, 28):
            with self.subTest(gain=gain):
                self.build(gain=gain)
                rc, r = self.cli("--gate", "--synthetic")
                self.assertEqual(rc, 2)
                self.assertIsNone(r["passed"])  # never authorize a real launch
                self.assertEqual(r["kind"], "SYNTHETIC")
                self.assertEqual(r["issues"], [])
                gate = r["gate"]
                self.assertIs(gate["passed"], gain == 28)
                self.assertEqual(gate["transitions"]["01"], gain + 1)
                self.assertEqual(gate["transitions"]["10"], 1)
                # Base passes 1122 for t, S1 passes 1129 for v. At net +28
                # only (t, non-v) fails. At +27 only (non-t, v) passes.
                self.assertEqual(
                    gate["sensitivity"],
                    dict(
                        frozen=gain,
                        min=gain - 1,
                        max=gain + 1,
                        literal=gain - 1,
                        passes=651 if gain == 28 else 25,
                        flips=25,
                        literal_passed=False,
                    ),
                )
                if gain == 27:
                    self.assertNotIn("effects", self.report())
                rc, r = self.cli("--gate")
                self.assertEqual(
                    (rc, r["status"], r["passed"]), (2, "diagnostic", None)
                )
                self.assertNotIn("gate", r)

    def test_incremental_prefix_and_whole_study(self):
        self.build()
        arm(*self.args, 4, 1)
        rc, r = self.cli("--synthetic")
        self.assertEqual((rc, r["completed_pairs"]), (2, []))
        self.assertNotIn("partial_effects", r)
        self.assertEqual(
            [i["component"] for i in r["issues"]], ["I1-k1-s1", "I1-k4-s2", "I1-k1-s2"]
        )
        for k, seed in [(1, 1), (4, 2)]:
            arm(*self.args, k, seed)
        out = self.root / "SYNTHETIC-report.json"
        rc, body = self.cli("--synthetic", "--output", out)
        self.assertEqual((rc, body), (2, None))
        r = read(out)
        self.assertEqual((r["status"], r["completed_pairs"]), ("diagnostic", [1]))
        self.assertEqual(r["issues"][0]["component"], "I1-k1-s2")
        self.assertNotIn("effects", r)
        self.assertEqual(r["partial_effects"]["pairs"][0]["seed"], 1)
        self.assertEqual(len(r["partial_effects"]["pairs"]), 1)
        self.assertTrue(r["runs"]["I1-k4-s2"]["complete"])
        arm(*self.args, 1, 2)
        price = self.root / "COSTS.json"
        put(
            price,
            dict(
                unit="USD", by_attempt={"SYNTHETIC-S1": 0, "SYNTHETIC-I1-k4-s2": 1.25}
            ),
        )
        rc, r = self.cli("--synthetic", "--costs", price)
        self.assertEqual((rc, r["issues"], r["status"]), (0, [], "complete"))
        self.assertEqual(r["completed_pairs"], [1, 2])
        self.assertNotIn("partial_effects", r)
        self.assertEqual(r["runs"]["S1"]["cost_usd"], 0)
        self.assertIsNone(r["runs"]["I1-k1-s2"]["cost_usd"])
        run = r["runs"]["I1-k4-s2"]
        self.assertEqual(run["cost_usd"], 1.25)
        self.assertEqual(run["seconds_per_step"], 2.5)
        self.assertEqual(run["step_seconds"], 360)
        self.assertEqual(
            run["mixed_groups"], dict(mixed=288, groups=1152, fraction=0.25)
        )
        self.assertEqual(run["initial_policy"], dict(mixed=8, groups=32, fraction=0.25))
        self.assertEqual(run["subsequent_policies"]["groups"], 1120)
        self.assertEqual((run["reward_sum"], run["reward_count"]), (288, 9216))
        self.assertEqual(
            [x["step"] for x in run["evaluations"]], list(range(16, 145, 16))
        )
        for e in run["evaluations"]:
            self.assertEqual(len(e["correct"]), 5 if e["step"] == 144 else 2)
            for domain, n in [("math", 4096), ("if", 8192)]:
                self.assertEqual(
                    e["kl"][domain]["forward_kl_nats_per_active_token"], e["step"] / n
                )
        stats = r["effects"]
        self.assertAlmostEqual(stats["mean_if_loss_k4_minus_k1_pp"], 300 / 541)
        self.assertAlmostEqual(stats["mean_math_gain_k4_minus_k1_pp"], 0.6)
        for seed, p in enumerate(stats["pairs"], 1):
            self.assertEqual(p["arms"]["1"]["if_loss"]["count"], 10)
            self.assertEqual(p["arms"]["4"]["if_loss"]["count"], 10 + seed * 2)
            self.assertEqual(p["arms"]["4"]["math_gain"]["count"], 14 + seed)
            self.assertEqual(p["if_difference_sensitivity"]["frozen"], 2 * seed)
            self.assertEqual(
                p["if_difference_by_prompt"],
                [int(390 - 2 * seed < i <= 390) for i in range(541)],
            )
            self.assertEqual(
                p["math_difference_by_prompt"],
                [int(131 + seed <= i < 134 + seed) for i in range(500)],
            )

    def test_no_downsize_no_hole_or_started_failure(self):
        self.build(pairs=3)
        for seed in (1, 2):
            for k in (4, 1):
                arm(*self.args, k, seed)
        r = self.report()
        self.assertEqual(r["completed_pairs"], [1, 2])
        self.assertEqual(r["status"], "diagnostic")
        self.assertNotIn("effects", r)
        # A registration alone means this is no longer an unstarted suffix.
        put(self.root / "evidence/runs/I1-k1-s3/registration.json", {})
        r = self.report()
        self.assertNotIn("partial_effects", r)
        self.assertTrue(any("gap" in x["reason"] for x in r["issues"]))
        # Complete the isolated fixture for the three-pair oracle.
        for k in (4, 1):
            arm(*self.args, k, 3)
        r = self.report()
        self.assertEqual((r["status"], r["completed_pairs"]), ("complete", [1, 2, 3]))
        self.assertAlmostEqual(r["effects"]["mean_if_loss_k4_minus_k1_pp"], 400 / 541)

    def test_gate_exit_mapping_and_exclusive_output(self):
        # Test the process contract separately from the synthetic gate above.
        for state, code in [("complete", 0), ("gate_failed", 1), ("diagnostic", 2)]:
            with patch(
                "pilot06_analysis.__main__.analyze", return_value=dict(status=state)
            ):
                self.assertEqual(self.cli("--gate")[0], code)
        out = self.root / "existing.json"
        put(out, {"untouched": True})
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            self.cli("--output", out)
        self.assertEqual(error.exception.code, 2)
        self.assertEqual(read(out), {"untouched": True})

    def test_ledger_changed_after_first_pair(self):
        self.build()
        for k in (4, 1):
            arm(*self.args, k, 1)
        path = self.root / "evidence/runs/I1-k4-s1/step-008.json"
        put(path, dict(read(path), previous="0" * 64))
        r = self.report()
        self.assertNotIn("partial_effects", r)
        self.assertIn("chain", r["issues"][0]["reason"])

    def test_missing_kl_and_crossed_panel(self):
        self.build()
        for k in (4, 1):
            arm(*self.args, k, 1)
        d = self.root / "eval/I1-k1-s1"
        (d / "016/kl.json").unlink()
        f = d / "032/summary.json"
        put(f, dict(read(f), s1_source_id=digest("other source")))
        f = d / "048/kl.json"
        record = read(f)
        record["metrics"]["if"] = record["metrics"]["math"]
        put(f, record)
        f = d / "064/summary.json"
        put(f, dict(read(f), kind="TIMING"))
        f = d / "080/summary.json"
        put(f, dict(read(f), ifeval_protocol_id=digest("other version")))
        f = d / "096/terminal.json"
        put(f, dict(read(f), returncode=1))
        r = self.report()
        self.assertNotIn("partial_effects", r)
        self.assertEqual(
            [x["component"] for x in r["issues"][:6]],
            [f"I1-k1-s1/{s:03}" for s in range(16, 97, 16)],
        )
        self.assertEqual(
            r["runs"]["I1-k1-s1"]["evaluations"][0]["correct"]["ifeval"], 390
        )
        self.assertFalse(r["runs"]["I1-k1-s1"]["complete"])

    def test_missing_or_changed_gate_receipt(self):
        self.build()
        p = self.root / "eval/S1/000/gate.json"
        put(p, dict(read(p), passed=1))
        self.assertNotIn("gate", self.report())
        p.unlink()
        self.assertNotIn("gate", self.report())
        f = self.root / "runs/S1/run.json"
        put(f, dict(read(f), resume="checkpoint-8"))
        self.assertIn("resume", self.report()["issues"][0]["reason"])

    def test_wrong_exposure_or_reward_mix(self):
        self.build()
        arm(*self.args, 4, 1)
        d = self.root / "runs/I1-k4-s1"
        run = read(d / "run.json")
        f = d / "reward_samples.jsonl"
        rows = f.read_bytes().splitlines(keepends=True)
        for field, value, reason in [
            ("first_exposure_step", 1, "first_exposure_step"),
            ("reward", 0, "group/reward"),
        ]:
            bad = rows.copy()
            bad[64] = (
                json.dumps(dict(parse(rows[64]), **{field: value})).encode() + b"\n"
            )
            f.write_bytes(b"".join(bad))
            with self.assertRaisesRegex(Invalid, reason):
                training(d, run, 144)

    def test_protocol_and_costs(self):
        plan = fixture(self.root)
        for field, value in [
            ("pairs", True),
            ("seeds", [True, 2]),
            ("ks", [1, 8]),
            ("kind", "TIMING"),
            ("steps", 96),
            ("pilot", "main"),
            ("execution_order", list(reversed(plan["execution_order"]))),
            ("order_seed", 123),
        ]:
            changed = dict(plan, **{field: value})
            del changed["protocol_id"]
            put(self.root / "protocol.json", dict(changed, protocol_id=digest(changed)))
            with self.assertRaises(Invalid):
                protocol(self.root, True)
        for v in (True, -1, "USD"):
            p = self.root / "COSTS.json"
            put(p, dict(unit="USD", by_attempt={"a": v}))
            with self.assertRaises(Invalid):
                costs(p)
        with self.assertRaises(Invalid):
            parse(b'{"seed":1,"seed":2}')
