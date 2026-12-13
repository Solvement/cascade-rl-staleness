"""SYNTHETIC end-to-end and failure recovery checks."""

import copy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .report import analyze
from .synthetic import fixture


class SyntheticReport(unittest.TestCase):
    def test_recovery(self):
        out = analyze(fixture())
        self.assertEqual(out["kind"], "SYNTHETIC")
        self.assertEqual(out["I1"]["completion"]["complete"], 12)
        self.assertEqual(out["I1"]["matched"]["levels"], [1.8, 3.6, 5.4, 7.2, 9])
        # Gain is one point per eval. Mean crossing at 5.4 evals.
        # Six extra losses/eval for k=8, two fewer for I2.
        h = out["H1"]
        np.testing.assert_allclose(
            h["first"]["differences"], [-6 * 5.4 * 100 / 541] * 3
        )
        self.assertAlmostEqual(h["fixed_step_144"]["mean"], -6 * 9 * 100 / 541)
        self.assertEqual(h["last"], h["first"])
        self.assertEqual(h["conditional_prompt"]["replicates"], 10000)
        self.assertEqual(out["H2"]["status"], "supported")
        self.assertAlmostEqual(out["H2"]["rows"][0]["x"], 0.0108)
        self.assertEqual(out["H2"]["leave_k_out"]["rmse"]["kl"], 0)
        self.assertEqual(len(out["I2"]["first_pairs"]), 2)
        for p in out["I2"]["first_pairs"]:
            self.assertAlmostEqual(p["mean_loss_difference"], -2 * 5.4 * 100 / 541)
        end = out["I2"]["fixed"][0]["rows"][-1]
        self.assertAlmostEqual(end["if_change"], 18 * 100 / 541)
        self.assertEqual(end["gain"], 0)
        self.assertEqual(end["transitions"]["01"], 18)
        self.assertEqual(out["I1"]["fixed"][0]["rows"][-1]["transitions"]["10"], 54)
        self.assertEqual(out["I1"]["first_pairs"][0]["levels"][0]["low_step"], 32)

    def test_k_dependent(self):
        h = analyze(fixture("k"))["H2"]
        self.assertEqual(h["status"], "not_supported")
        self.assertGreater(h["r2"], 0.6)
        self.assertGreater(h["leave_k_out"]["rmse"]["kl"], 2)
        self.assertEqual(h["leave_k_out"]["relative_reduction"], 1)

    def test_width_three_and_multiple_crossings(self):
        doc = fixture()
        for point, n in zip(
            doc["runs"][0]["evals"], [15, 0, 15, 15, 15, 15, 15, 15, 15]
        ):
            point["math_correct"] = 200 + n
        out = analyze(doc)
        self.assertEqual(out["I1"]["matched"]["levels"], [0.6, 1.2, 1.8, 2.4, 3])
        self.assertAlmostEqual(
            out["H1"]["first"]["mean"] - out["H1"]["last"]["mean"], -4 * 100 / 541 / 3
        )
        self.assertEqual(out["I1"]["last_pairs"][0]["levels"][-1]["low_step"], 48)

    def test_no_shared_gain(self):
        for inc in (-10, 0, 14):
            doc = fixture()
            for p in doc["runs"][0]["evals"]:
                p["math_correct"] = 200 + inc
            out = analyze(doc)
            self.assertEqual(out["I1"]["completion"]["complete"], 12)
            self.assertEqual(out["I1"]["matched"]["width"], max(0, inc / 5))
            self.assertTrue(out["runs"][0]["insufficient_gain"])
            self.assertEqual(out["H1"]["status"], "unavailable")
            self.assertEqual(out["H2"]["status"], "inconclusive")
            self.assertAlmostEqual(
                out["I1"]["fixed"][0]["rows"][-1]["gain"], 9 - inc / 5
            )

    def test_missing_and_collapsed(self):
        doc = fixture()
        for row in doc["runs"][0]["updates"][1:]:
            row["reward_sum"] = 0
        for row in doc["runs"][1]["updates"]:
            row["reward_sum"] = 0
        del doc["runs"][5]
        out = analyze(doc)
        summary = out["I1"]["completion"]
        self.assertEqual(summary["rate"], 10 / 12)
        self.assertEqual(summary["missing"], ["I1-k2-s3"])
        self.assertEqual(summary["failed"], [])
        self.assertEqual(summary["collapsed"], ["I1-k1-s1"])
        self.assertEqual(summary["insufficient_gain"], ["I1-k1-s2"])
        self.assertEqual(out["runs"][0]["collapse_step"], 28)
        self.assertEqual(out["runs"][1]["collapse_status"], "clear")
        self.assertEqual(out["I1"]["matched"]["status"], "unavailable")
        self.assertEqual(out["I2"]["matched"]["status"], "available")

    def test_i2_failures_leave_fixed_observations(self):
        doc = fixture()
        a, b = doc["runs"][-2:]
        a["status"] = "crashed"
        a["updates"].pop()
        a["evals"].pop()
        b["bias_corrected"] = False
        out = analyze(doc)
        self.assertEqual(out["H1"]["status"], "available")
        self.assertEqual(out["I2"]["matched"]["status"], "unavailable")
        pair = out["I2"]["fixed"][0]["rows"]
        self.assertIsNone(pair[-1]["loss"])
        self.assertAlmostEqual(pair[-2]["loss"], -16 * 100 / 541)
        self.assertEqual(len(out["runs"][-2]["raw_evals"]), 8)

    def test_i2_without_forward_kl_or_shared_gain(self):
        doc = fixture()
        for run in doc["runs"][-2:]:
            for point in run["evals"]:
                del point["kl_sum"], point["active_tokens"]
                point["math_correct"] = 201
        out = analyze(doc)
        self.assertEqual(out["H2"]["status"], "supported")
        i2 = out["I2"]
        self.assertEqual(i2["completion"]["complete"], 2)
        self.assertEqual(i2["matched"]["status"], "unavailable")
        self.assertEqual(i2["matched"]["width"], 0.2)
        for pair in i2["fixed"]:
            self.assertAlmostEqual(pair["rows"][-1]["gain"], -8.8)
            self.assertAlmostEqual(pair["rows"][-1]["if_change"], 1800 / 541)

    def test_missing_baseline_pairing_and_wrong_step(self):
        doc = fixture()
        del doc["s1"]["if_pass"]
        doc["s1"]["step"] = 16
        out = analyze(doc)
        self.assertEqual(out["I1"]["completion"]["complete"], 0)
        self.assertEqual(out["H1"]["conditional_prompt"]["status"], "unknown")
        self.assertIn("S1 must represent step zero", out["runs"][0]["errors"])
        self.assertEqual(out["H2"]["status"], "inconclusive")

    def test_resumes(self):
        doc = fixture()
        a, b, c = doc["runs"][:3]
        for kind in ("updates", "evals"):
            a[kind].append(copy.deepcopy(a[kind][0]))
            a[kind].reverse()
        b["updates"].append(dict(b["updates"][0], reward_sum=10))
        c["evals"].append(dict(c["evals"][0], math_correct=100))
        out = analyze(doc)
        r1, r2, r3 = out["runs"][:3]
        self.assertTrue(r1["complete"])
        self.assertEqual(r1["duplicates"], {"updates": 1, "evals": 1})
        self.assertEqual(len(r1["points"]), 10)
        self.assertIn("conflicting duplicates", r2["errors"][0])
        self.assertIn("conflicting duplicates", r3["errors"][0])
        self.assertEqual(len(r3["raw_evals"]), 10)
        self.assertEqual(r3["points"][1]["step"], 32)
        self.assertEqual(out["H1"]["status"], "unavailable")

    def test_nonfinite_unknown_prompts_and_bad_cache(self):
        doc = fixture()
        a, b, c, d, e = doc["runs"][:5]
        a["updates"][3]["finite"] = False
        b["evals"][0]["kl_sum"] = float("inf")
        scores = c["evals"][0]["if_pass"]
        scores["unpaired"] = scores.pop("fake-010")
        d["cache_id"] = "wrong"
        e["evals"][3]["active_tokens"] = 0
        out = analyze(doc)
        self.assertEqual(len(out["I1"]["completion"]["failed"]), 5)
        self.assertEqual(out["H1"]["conditional_prompt"]["status"], "unknown")
        self.assertIsNone(out["I1"]["fixed"][2]["rows"][1]["transitions"])
        self.assertIsNotNone(out["I1"]["fixed"][2]["rows"][1]["loss"])
        self.assertEqual(out["H2"]["status"], "inconclusive")

    def test_permutation(self):
        doc = fixture()
        before = analyze(doc)
        doc["runs"].reverse()
        for arm in doc["runs"]:
            for p in arm["evals"]:
                p["if_pass"] = dict(reversed(list(p["if_pass"].items())))
        self.assertEqual(before, analyze(doc))

    def test_cli(self):
        def cli(*args):
            return subprocess.run(
                [sys.executable, "-m", "analysis", *args], capture_output=True
            )

        with TemporaryDirectory(prefix="SYNTHETIC-") as folder:
            path = Path(folder) / "SYNTHETIC-input.json"
            emit = cli("--emit-fixture", "kl", "--output", path)
            self.assertEqual(emit.returncode, 0, emit.stderr)
            self.assertNotEqual(cli("--experiment-input", path).returncode, 0)
            first, second = cli("--synthetic-input", path), cli("--demo", "kl")
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertEqual(first.stdout, second.stdout)
            self.assertTrue(first.stdout.startswith(b'{"kind":"SYNTHETIC"'))
            self.assertEqual(json.loads(first.stdout)["kind"], "SYNTHETIC")
            doc = fixture()
            doc["runs"][0]["evals"][-1]["kl_sum"] = float("nan")
            path.write_text(json.dumps(doc), encoding="utf-8")
            bad = json.loads(cli("--synthetic-input", path).stdout)
            self.assertTrue(bad["runs"][0]["failed"])
            self.assertEqual(bad["runs"][0]["raw_evals"][-1]["kl_sum"], "NaN")
            path.write_text('{"kind":"SYNTHETIC","kind":"SYNTHETIC"}', encoding="utf-8")
            self.assertIn(b"duplicate JSON key", cli("--synthetic-input", path).stderr)
