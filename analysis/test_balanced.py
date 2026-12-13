"""SYNTHETIC balanced design. Numerical oracles use the generating equations."""

import copy
from hashlib import sha256
from importlib.util import find_spec
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from .prediction import h2
from .records import read
from .report import analyze
from .synthetic import fixture

SEEDS = (1, 2, 3, 4, 5)
IDS = [f"I1-k{k}-s{s}" for k in (1, 2, 4, 8) for s in SEEDS]
C = 384 / 541


class SyntheticBalanced(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = analyze(fixture("balanced"))

    def test_predeclared_cells_and_pairing(self):
        out = self.report
        self.assertEqual(out["kind"], "SYNTHETIC")
        self.assertEqual(out["I1"]["planned_ids"], IDS)
        self.assertEqual(
            [r["id"] for r in out["runs"]],
            IDS + ["I2-k8-s1", "I2-k8-s2", "R-k8-s1", "R-k8-s2"],
        )
        for arm, n in (("I1", 20), ("R", 2), ("I2", 2)):
            self.assertEqual(out[arm]["completion"]["expected"], n)
            self.assertEqual(out[arm]["completion"]["complete"], n)
        self.assertEqual(out["I1"]["matched"]["levels"], [1.28, 2.56, 3.84, 5.12, 6.4])
        self.assertEqual(out["I1"]["sensitivity"]["width"], 9)
        # At mean evaluation index 3.84, y = (2 + log2(k)) * seed * C.
        t = out["H1"]["first"]
        self.assertEqual((t["n"], t["df"]), (5, 4))
        self.assertEqual(out["H1"]["seed_order"], list(SEEDS))
        for s, d in enumerate(t["differences"], 1):
            self.assertAlmostEqual(d, -3 * s * C)
        self.assertAlmostEqual(t["mean"], -9 * C)
        self.assertAlmostEqual(
            t["ci95"][0], -9 * C - 2.7764451052 * 3 * C / math.sqrt(2)
        )
        self.assertAlmostEqual(t["p_value"], 0.01323559956368)
        self.assertEqual(t["favors"], "k=1")
        self.assertEqual(len(out["H1"]["conditional_prompt"]["per_seed_ci95"]), 5)
        trend = out["H1"]["trend"]
        self.assertEqual(trend["seed_order"], list(SEEDS))
        self.assertEqual(trend["retention_per_doubling"]["df"], 4)
        self.assertEqual(trend["retention_k8_minus_k4"]["n"], 5)
        for s, slope in enumerate(trend["retention_slopes"], 1):
            self.assertAlmostEqual(slope, -s * C)
        ols = trend["loss_fixed_effects_sensitivity"]
        self.assertEqual((ols["rank"], ols["n"], ols["df"]), (6, 20, 14))
        self.assertAlmostEqual(ols["slope"], 3 * C)
        for i, pair in enumerate(out["R"]["fixed"]["8"], 1):
            self.assertEqual((pair["low"], pair["high"]), (f"I1-k8-s{i}", f"R-k8-s{i}"))
            self.assertAlmostEqual(pair["rows"][-1]["if_change"], -900 / 541)
        self.assertEqual(len(out["R"]["fixed"]["1"]), 2)
        self.assertEqual(len(out["I2"]["first_pairs"]), 2)
        self.assertAlmostEqual(
            out["I2"]["first_pairs"][0]["mean_retention_difference"], C
        )

    def test_numeric_cv_and_extrapolation(self):
        a, b = self.report["H2"], self.report["H2_if"]
        for fit in a, b:
            self.assertEqual([r["id"] for r in fit["rows"]], IDS)
            self.assertEqual(len(fit["leave_run_out"]["folds"]), 20)
        # Var(E[y|s])/Var(y) = 24.5/(24.5+1.25*11).
        # Leave-k residual multipliers (-2,-2/3,2/3,2) times seed. Mean(s²)=11.
        self.assertAlmostEqual(a["r2"], 98 / 153)
        self.assertAlmostEqual(a["leave_k_out"]["rmse"]["kl"], math.sqrt(220 / 9) * C)
        self.assertEqual(b["leave_k_out"]["rmse"]["kl"], 0)
        self.assertAlmostEqual(
            self.report["H2_comparison"]["rmse_if_minus_math_pp"],
            -math.sqrt(220 / 9) * C,
        )
        self.assertEqual(self.report["H2_comparison"]["winner"], "if")
        self.assertEqual(a["leave_k_out"]["outside_kl"], 0)
        self.assertEqual(b["leave_k_out"]["outside_kl"], 2)
        for j, (m, f) in enumerate(
            zip(a["leave_k_out"]["folds"], b["leave_k_out"]["folds"], strict=True)
        ):
            for field in ("train", "test", "held_out"):
                self.assertEqual(m[field], f[field])
            self.assertEqual(len(m["train"]), 15)
            self.assertEqual(m["test"], IDS[5 * j : 5 * j + 5])
            self.assertFalse(set(m["train"]) & set(m["test"]))
            self.assertEqual(m["extrapolate_log2k"], m["test"] if j in (0, 3) else [])
            self.assertAlmostEqual(m["predicted"]["mean"][0], (12 - j) * C)
        doc = fixture("balanced", cadence="sparse")
        doc["runs"].reverse()
        sparse = analyze(doc)
        for key in ("H1", "H2", "H2_if", "H2_comparison"):
            self.assertEqual(sparse[key], self.report[key])

    def test_no_complete_case_substitution(self):
        for keep in (12, 16, 19):
            doc = fixture("balanced")
            doc["runs"] = [
                r
                for r in doc["runs"]
                if r["stage"] != "I1"
                or r["seed"] <= 3
                or (keep == 16 and r["k"] in (1, 8))
                or (keep == 19 and (r["k"], r["seed"]) != (4, 5))
            ]
            out = analyze(doc)
            summary = out["I1"]["completion"]
            self.assertEqual((summary["expected"], summary["complete"]), (20, keep))
            self.assertEqual(len(summary["missing"]), 20 - keep)
            self.assertEqual(out["H1"]["status"], "unavailable")
            self.assertEqual(out["H2"]["status"], "inconclusive")
            self.assertEqual(out["H2_if"]["status"], "unavailable")
            self.assertIsNone(out["H2_comparison"]["winner"])
            self.assertEqual(
                out["H1"]["fixed_step_144"]["observed"], 3 if keep == 12 else 5
            )
        doc = fixture("balanced")
        doc["missing_arms"] = []
        missing = doc["runs"].pop()
        with self.assertRaisesRegex(ValueError, "declared missing"):
            read(doc)
        doc["runs"].append(missing)
        for p in doc["runs"][9]["evals"]:
            p["math_correct"] = min(p["math_correct"], 231)
        for row in doc["runs"][14]["updates"][1:]:
            row["reward_sum"] = 0
        out = analyze(doc)
        self.assertEqual(out["I1"]["matched"]["blocked"], ["I1-k2-s5", "I1-k4-s5"])
        self.assertEqual(out["I1"]["completion"]["collapsed"], ["I1-k4-s5"])
        self.assertEqual(out["H1"]["fixed_step_144"]["observed"], 5)
        self.assertEqual(out["H2_comparison"]["observed_matched_rows"], 0)

    def test_controls_do_not_fill_i1(self):
        doc = fixture("balanced")
        del doc["runs"][-1], doc["runs"][20]
        out = analyze(doc)
        self.assertEqual(out["R"]["completion"]["missing"], ["R-k8-s2"])
        self.assertEqual(out["I2"]["completion"]["missing"], ["I2-k8-s1"])
        self.assertEqual(out["H2"], self.report["H2"])
        self.assertEqual(out["H1"], self.report["H1"])

    def test_identity_and_no_downgrade(self):
        doc = fixture("balanced")
        for obj, key, value in (
            (doc["runs"][9], "seed", 4),
            (doc["runs"][14], "seed", 6),
            (doc["runs"][-1], "seed", 3),
            (doc["runs"][9], "id", "I1-k2-s4"),
            (doc["runs"][14], "protocol_id", "f" * 64),
            (doc["runs"][-1], "repeat", False),
            (doc["runs"][3], "reference_model_id", "f" * 64),
            (doc["plan"], "i1_counts", [5, 3, 3, 5]),
            (doc["plan"], "i1_seeds", [1, 2, 3, 4, 6]),
            (doc["plan"], "r_count", 1),
            (doc["plan"], "i2_count", 1),
            (doc, "schema", "cascade-v2.2-1"),
            (doc, "kind", "EXPERIMENT"),
        ):
            with self.subTest(key=key, value=value):
                missing = key not in obj
                old = obj.get(key)
                obj[key] = value
                with self.assertRaises(ValueError):
                    read(doc)
                if missing:
                    del obj[key]
                else:
                    obj[key] = old
        for obj, key in (
            (doc, "plan"),
            (doc, "merge"),
            (doc, "stage2_protocol"),
            (doc, "protocol_id"),
            (doc, "kl_domains"),
            (doc["runs"][0], "protocol_id"),
            (doc["runs"][14]["evals"][0]["forward_kl"], "if"),
        ):
            old = obj.pop(key)
            with self.assertRaises(ValueError):
                read(doc)
            obj[key] = old
        p = doc["stage2_protocol"]
        del p["design"], p["i1_seeds"]
        doc["protocol_id"] = sha256(
            json.dumps(p, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        for raw in doc["runs"]:
            raw["protocol_id"] = doc["protocol_id"]
        with self.assertRaisesRegex(ValueError, "balanced producer"):
            read(doc)
        rows = copy.deepcopy(self.report["H2"]["rows"])
        for n in (12, 16):
            self.assertEqual(h2(rows[:n], seeds=SEEDS)["status"], "inconclusive")
        rows[3]["id"], rows[4]["id"] = rows[4]["id"], rows[3]["id"]
        self.assertEqual(h2(rows, seeds=SEEDS)["status"], "inconclusive")

    def test_legacy_remains_distinct(self):
        for model, n in (("dual", 12), ("v22", 16)):
            out = analyze(fixture(model))
            self.assertEqual(out["I1"]["completion"]["expected"], n)
            self.assertEqual(len(out["H2"]["rows"]), 12)
            self.assertEqual(out["H1"]["trend"]["retention_per_doubling"]["df"], 2)
            self.assertNotIn("R", out)
            self.assertNotIn("balanced", out["protocol"])

    def test_cli(self):
        def cli(*args):
            return subprocess.check_output([sys.executable, "-m", "analysis", *args])

        with TemporaryDirectory(prefix="SYNTHETIC-balanced-") as folder:
            path = Path(folder) / "SYNTHETIC-balanced.json"
            cli("--emit-fixture", "balanced", "--output", path)
            report = cli("--demo", "balanced")
            self.assertEqual(report, cli("--synthetic-input", path))
            self.assertEqual(json.loads(report), self.report)
            self.assertTrue(report.startswith(b'{"kind":"SYNTHETIC"'))

    @unittest.skipUnless(find_spec("jsonschema"), "optional schema checker")
    def test_schema(self):
        from jsonschema import Draft202012Validator

        validator = Draft202012Validator(
            json.loads(Path(__file__).with_name("input.schema.json").read_text())
        )
        doc = fixture("balanced", cadence="sparse")
        # Exercise new seeds at both interior arms, and one of each control.
        doc["runs"] = [doc["runs"][i] for i in (9, 14, 20, 22)]
        validator.validate(doc)
        doc["plan"]["i1_seeds"] = [1, 2, 3]
        self.assertFalse(validator.is_valid(doc))

    @unittest.skipUnless(find_spec("matplotlib"), "optional CPU renderer")
    def test_figure(self):
        from .figure import figure, example

        for out, n in ((self.report, 20), (example(True, balanced=True), 17)):
            fig = figure(out)
            self.assertEqual(len(fig.axes[-1].lines), n)
            labels = [t.get_text() for t in fig.texts]
            for phrase in (
                "SYNTHETIC",
                "4 ARMS × 5 SEEDS",
                "seeds 1–5",
                f"{n} of 20 complete",
            ):
                self.assertTrue(any(phrase in t for t in labels))
            self.assertNotIn("Not planned", labels)
            self.assertEqual(any("95%" in t for t in labels), n == 20)
        forged = copy.deepcopy(self.report)
        forged["H2_if"]["rows"].pop()
        with self.assertRaisesRegex(ValueError, "wrong balanced"):
            figure(forged)
