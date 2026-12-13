"""SYNTHETIC paired-domain oracles. No sampled results."""

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .e0 import convert
from .prediction import BALANCED_SEEDS, KS, compare_domains, h2
from .records import read
from .report import analyze, predictions
from .synthetic import fixture
from .test_e0 import make, write


def leverage_case(d):
    """SYNTHETIC 20-row loss s + 8 h, h = 1[k=8]. One high-leverage arm."""
    return {
        f"I1-k{k}-s{s}": dict(
            mean_loss=s + 8 * (k == 8),
            mean_kl=6 - s + 20 * (k == 8),
            mean_kl_if=s + d * (k == 8),
        )
        for k in KS
        for s in BALANCED_SEEDS
    }


def compare_case(d):
    return predictions(
        {"plan": {"design": "balanced"}, "kl_domains": ["math", "if"]},
        dict(status="available", first=leverage_case(d)),
        full=True,
    )


class SyntheticHeadToHead(unittest.TestCase):
    def test_lower_error_cannot_borrow_other_r2(self):
        a, b, out = compare_case(1)
        # Var(s)=2, Var(h)=3/16. For x=s+d*h (math is affine in d=-20),
        # pooled MSE=(d-8)^2/4 * [1 + 3*(2d^2+9)/(9+d^2)^2].
        self.assertAlmostEqual(a["r2"], 8 / 11)
        self.assertAlmostEqual(b["r2"], 2 / 5)
        self.assertAlmostEqual(out["rmse_mean_pp"] ** 2, 70 / 3)
        self.assertAlmostEqual(out["rmse_math_pp"] ** 2, 196 * (1 + 2427 / 409**2))
        self.assertAlmostEqual(out["rmse_if_pp"] ** 2, 49 * 133 / 400)
        self.assertFalse(a["checks"]["beats_training_mean"])
        self.assertTrue(b["checks"]["beats_training_mean"])
        opposite = compare_domains(b, a)
        self.assertEqual(
            out["rmse_if_minus_math_pp"], -opposite["rmse_if_minus_math_pp"]
        )
        for report in (out, opposite):
            self.assertEqual(report["status"], "available")
            self.assertIsNone(report["winner"])
            self.assertEqual(report["decision"], "both_failed")
            self.assertEqual(report["reason"], "lower RMSE domain R2 below 0.60")

    def test_threshold_equality_and_strict_rmse(self):
        # R²=(2+1.5d)^2/[14*(2+3d²/16)] equals 3/5 at d=16/9.
        a, b, out = compare_case(16 / 9)
        self.assertAlmostEqual(b["r2"], 0.6)
        self.assertEqual(out["winner"], "if")
        self.assertEqual(compare_domains(b, a)["winner"], "math")
        self.assertIsNone(compare_case(16 / 9 - 1e-8)[2]["winner"])
        self.assertEqual(compare_domains(b, b)["reason"], "RMSE tie")
        # Positive root above d=8 where the analytic pooled MSE equals 70/3.
        _, tied, out = compare_case(17.57224255653683)
        self.assertAlmostEqual(out["rmse_if_pp"], math.sqrt(70 / 3))
        self.assertTrue(tied["checks"]["r2_at_least_0.60"])
        self.assertFalse(tied["checks"]["beats_training_mean"])
        self.assertIsNone(out["winner"])
        self.assertEqual(out["reason"], "neither beats training mean")

    def test_undefined_or_unpaired(self):
        a, b, _ = compare_case(1)
        bad = h2([dict(row, x=0) for row in b["rows"]], seeds=BALANCED_SEEDS)
        for result in (compare_domains(a, bad), compare_domains(bad, a)):
            self.assertEqual(result["status"], "unavailable")
            self.assertIsNone(result["winner"])
            self.assertIsNone(result["rmse_if_minus_math_pp"])
        b["leave_k_out"]["folds"][0]["held_out"] = 8
        with self.assertRaisesRegex(ValueError, "unpaired"):
            compare_domains(a, b)


class SyntheticDomains(unittest.TestCase):
    def test_paired_errors(self):
        doc = fixture("dual")
        out = analyze(doc)
        main, secondary = out["H2"], out["H2_if"]
        # Matched y=(2s+j)*540/541, j=log2(k); math-only residuals per fold
        # are (-2,-2/3,2/3,2)*540/541. IF is exactly linear.
        gap = math.sqrt(20 / 9) * 540 / 541
        self.assertAlmostEqual(main["r2"], 32 / 47)
        self.assertEqual(main["status"], "not_supported")
        self.assertEqual(secondary["status"], "supported")
        self.assertAlmostEqual(out["H2_comparison"]["rmse_if_minus_math_pp"], -gap)
        for mode in ("leave_k_out", "leave_run_out"):
            for a, b in zip(main[mode]["folds"], secondary[mode]["folds"], strict=True):
                for key in ("test", "train", "held_out"):
                    self.assertEqual(a[key], b[key])
                self.assertEqual(a["predicted"]["mean"], b["predicted"]["mean"])
        for a, b in zip(main["rows"], secondary["rows"], strict=True):
            self.assertEqual((a["id"], a["y"]), (b["id"], b["y"]))
        first = out["I1"]["matched"]["first"]["I1-k1-s1"]["crossings"][0]
        self.assertAlmostEqual(first["weight"], 0.8)
        self.assertAlmostEqual(first["kl_if"], 1.8 * 6 / 20000)
        self.assertAlmostEqual(first["kl"], 1.8 * 10 / 10000)
        for run in [doc["s1"]] + [p for r in doc["runs"] for p in r["evals"]]:
            pair = run["forward_kl"]
            pair["math"], pair["if"] = pair["if"], pair["math"]
            run["kl_sum"] = pair["math"]["forward_kl_nats_sum"]
            run["active_tokens"] = pair["math"]["n_active_tokens"]
        swapped = analyze(doc)
        self.assertEqual(swapped["H1"], out["H1"])
        self.assertAlmostEqual(swapped["H2_comparison"]["rmse_if_minus_math_pp"], gap)

    def test_legacy_failure_and_zero_variance(self):
        out = analyze(fixture())
        self.assertEqual(out["H2_if"]["status"], "unavailable")
        self.assertEqual(out["H2"]["status"], "supported")
        self.assertIsNone(out["H2_comparison"]["rmse_if_minus_math_pp"])
        doc = fixture("dual")
        for run in doc["runs"]:
            for p in run["evals"]:
                p["forward_kl"]["if"] = doc["s1"]["forward_kl"]["if"]
        out = analyze(doc)
        self.assertEqual(out["H2_if"]["status"], "inconclusive")
        self.assertAlmostEqual(out["H2"]["r2"], 32 / 47)
        self.assertIsNone(out["H2_comparison"]["rmse_if_minus_math_pp"])
        doc["runs"][0]["status"] = "crashed"
        self.assertEqual(analyze(doc)["H2_if"]["status"], "unavailable")

    def test_no_downgrade(self):
        doc = fixture("dual")
        point = doc["runs"][0]["evals"][0]
        for obj, key in (
            (point["forward_kl"], "if"),
            (point, "forward_kl"),
            (doc, "kl_domains"),
            (doc, "kl_reference"),
            (doc["s1"]["forward_kl"], "if"),
        ):
            value = obj.pop(key)
            with self.assertRaises(ValueError):
                read(doc)
            obj[key] = value
        doc["kl_reference"]["responses_sha256"] = "e" * 64
        with self.assertRaises(ValueError):
            read(doc)

    def test_bad_domain_source(self):
        with TemporaryDirectory(prefix="SYNTHETIC-") as tmp:
            folder = Path(tmp)
            path = make(folder)
            file = folder / "fake-1-16-kl" / "summary.json"
            data = json.loads(file.read_text())
            metric = data["metrics"].pop("if")
            write(file, data)
            partial = convert(path)
            self.assertEqual(partial["schema"], "cascade-e0-partial-1")
            for patch in [
                dict(n_responses=1023),
                dict(forward_kl_nats_per_active_token=1),
                dict(forward_kl_nats_per_response=1),
                dict(n_active_tokens=4096, forward_kl_nats_per_active_token=32 / 4096),
            ]:
                data["metrics"]["if"] = dict(metric, **patch)
                write(file, data)
                with self.assertRaises(ValueError):
                    convert(path)
            file = folder / "fake-0-0-kl" / "summary.json"
            ref = json.loads(file.read_text())
            ref["metrics"]["if"] = metric
            write(file, ref)
            with self.assertRaisesRegex(ValueError, "self score"):
                convert(path)
