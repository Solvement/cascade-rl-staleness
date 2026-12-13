"""SYNTHETIC v2.2 recovery checks against analytical calculations."""

from fractions import Fraction
import math
import unittest

from .metrics import collapse_step
from .prediction import compare_domains, h2
from .report import analyze
from .synthetic import fixture
from .test_prediction import grid
from .trend import fixed_effects, trend
from .systems import systems


class SyntheticV22(unittest.TestCase):
    def test_fixed_pairs_and_balanced_core(self):
        for mode, n, df in (("standard", 5, 10), ("capacity", 4, 9)):
            doc = fixture("v22", design=mode, cadence="sparse")
            doc["runs"].reverse()
            out = analyze(doc)
            self.assertEqual(out["I1"]["completion"]["complete"], 6 + 2 * n)
            self.assertEqual(out["H1"]["first"]["df"], n - 1)
            self.assertEqual(
                out["H1"]["trend"]["loss_fixed_effects_sensitivity"]["df"], df
            )
            # g = 6.4 * 3/5, matched y = (2s+j) * 384/541. j = log2(k).
            self.assertAlmostEqual(out["H1"]["first"]["mean"], -3 * 384 / 541)
            self.assertEqual(out["I1"]["sensitivity"]["width"], 9)
            self.assertEqual(out["H2_comparison"]["winner"], "if")
            self.assertAlmostEqual(
                out["H2_comparison"]["rmse_if_minus_math_pp"],
                -math.sqrt(20 / 9) * 384 / 541,
            )
            for fit in ("H2", "H2_if"):
                self.assertEqual(
                    [r["id"] for r in out[fit]["rows"]],
                    [f"I1-k{k}-s{s}" for k in (1, 2, 4, 8) for s in (1, 2, 3)],
                )
                self.assertEqual(out[fit]["slope_sign"], 1)
            self.assertAlmostEqual(out["H2"]["slope"], 200000 / 541)
            # Extra endpoint seeds change H1 and cannot leak into H2.
            arm = next(r for r in doc["runs"] if r["seed"] == n and r["k"] == 8)
            for p in arm["evals"]:
                p["if_correct"] -= 1
                p["if_pass"][f"fake-{p['if_correct']:03}"] = 0
            updated = analyze(doc)
            self.assertEqual(updated["H2"], out["H2"])
            self.assertEqual(updated["H2_if"], out["H2_if"])
            self.assertAlmostEqual(
                updated["H1"]["first"]["mean"] - out["H1"]["first"]["mean"],
                -100 / 541 / n,
            )
            self.assertEqual(updated["H1"]["first"]["favors"], "k=1")
            self.assertTrue(updated["H1"]["first"]["bounded_small"])

    def test_blocked(self):
        doc = fixture("v22")
        extra = doc["runs"][4]
        for p in extra["evals"]:
            p["math_correct"] = min(231, p["math_correct"])
        out = analyze(doc)
        self.assertEqual(out["I1"]["matched"]["width"], 6.4)
        self.assertEqual(out["I1"]["sensitivity"]["width"], 6.2)
        self.assertEqual(out["I1"]["matched"]["blocked"], ["I1-k1-s5"])
        self.assertEqual(out["H1"]["status"], "unavailable")
        self.assertEqual(out["H2"]["status"], "inconclusive")
        self.assertEqual(out["H1"]["fixed_step_144"]["observed"], 5)
        self.assertEqual(out["I1"]["by_k"]["1"]["rows"][4]["wall_seconds"], 144)
        extra["status"] = "crashed"
        extra["evals"].pop()
        for row in doc["runs"][0]["updates"][1:]:
            row["reward_sum"] = 0
        del doc["runs"][5]
        out = analyze(doc)
        self.assertEqual(out["H1"]["fixed_step_144"]["observed"], 4)
        self.assertEqual(out["H1"]["fixed_step_144"]["status"], "descriptive_only")
        self.assertEqual(out["I1"]["completion"]["expected"], 16)
        self.assertEqual(out["I1"]["completion"]["missing"], ["I1-k2-s1"])
        self.assertEqual(out["I1"]["completion"]["failed"], ["I1-k1-s5"])
        self.assertEqual(out["I1"]["completion"]["collapsed"], ["I1-k1-s1"])
        self.assertEqual(out["H2_comparison"]["status"], "unavailable")
        self.assertEqual(
            out["I1"]["sensitivity"]["interpretation"], "exploratory_complete_cases"
        )

    def test_final_cut(self):
        out = analyze(fixture("v22", design="final_cut", i2=1))
        self.assertFalse(out["I1"]["four_arms_planned"])
        self.assertEqual(out["H1"]["first"]["n"], 4)
        self.assertNotIn("trend", out["H1"])
        self.assertEqual(out["H2"]["status"], "inconclusive")
        self.assertIsNone(out["H2_comparison"]["winner"])
        self.assertEqual(len(out["I2"]["first_pairs"]), 1)
        self.assertNotIn("p_value", out["I2"])

    def test_trend(self):
        # Retention = seed intercept plus slope s. Extra endpoint pairs with slope 4 and 5.
        losses = {
            (2**j, s): 20 * s - s * j
            for s in range(1, 6)
            for j in (range(4) if s <= 3 else (0, 3))
        }
        out = trend(losses)
        self.assertEqual(out["retention_slopes"], [1, 2, 3])
        summary = out["retention_per_doubling"]
        self.assertEqual(summary["df"], 2)
        self.assertAlmostEqual(summary["ci95"][0], 2 - 4.30265273 / math.sqrt(3))
        self.assertEqual(out["retention_k8_minus_k4"]["mean"], 2)
        fit = out["loss_fixed_effects_sensitivity"]
        self.assertEqual((fit["n"], fit["rank"], fit["df"]), (16, 6, 10))
        # Within-seed SS(log2 k) = 5 per full seed, 4.5 for endpoint-only.
        self.assertAlmostEqual(fit["slope"], -(5 * 6 + 4.5 * 9) / 24)
        self.assertEqual(fixed_effects({(1, 1): 1, (1, 2): 2})["status"], "unavailable")

    def test_paired_decisions(self):
        a = grid(1)
        b = [dict(r, x=r["y"]) for r in a]
        self.assertEqual(compare_domains(h2(a), h2(b))["winner"], "if")
        self.assertEqual(compare_domains(h2(b), h2(a))["winner"], "math")
        self.assertEqual(compare_domains(h2(a), h2(a))["decision"], "both_failed")
        c = grid(2)
        # R² = (8/3)/(8/3+5) < .60, even though both models beat training means.
        d = [dict(r, x=r["x"] + 0.05 * math.log2(r["k"])) for r in c]
        self.assertTrue(
            all(h2(rows)["checks"]["beats_training_mean"] for rows in (c, d))
        )
        self.assertEqual(compare_domains(h2(c), h2(d))["reason"], "both R2 below 0.60")
        with self.assertRaises(ValueError):
            compare_domains(h2(a), h2(list(reversed(b))))
        x = h2(a)
        z = h2(b)
        for fit in (x, z):
            fit["leave_k_out"]["rmse"]["kl"] += 10
            fit["checks"]["beats_training_mean"] = False
        self.assertEqual(compare_domains(x, z)["reason"], "neither beats training mean")

    def test_disjoint(self):
        rows = [dict(r, x=10 * math.log2(r["k"]) + r["seed"]) for r in grid()]
        out = h2(rows)
        self.assertEqual(out["leave_k_out"]["whole_groups_outside_kl"], [1, 8])
        self.assertEqual(out["leave_k_out"]["outside_kl"], 6)
        self.assertEqual(len(out["disjoint_kl_arms"]), 6)
        self.assertTrue(out["withhold_common_curve"])

    def test_m6_counts(self):
        row = dict(policy_lag=1, active_tokens=10)
        for field, n in zip(
            ("clip_upper", "clip_lower", "ratio_upper", "ratio_lower", "is_cap"),
            (1, 1, 4, 3, 2),
            strict=True,
        ):
            row[field + "_count"] = n
            row[field + "_fraction"] = n / 10
        row.update(reward_sum=3, reward_count=8)
        tally = systems([row, row], None)["by_lag"]["1"]
        self.assertEqual(
            (
                tally["is_cap_count"],
                tally["clip_count"],
                tally["reward_sum"],
                tally["reward_count"],
            ),
            (4, 4, 6, 16),
        )
        with self.assertRaisesRegex(ValueError, "clip count"):
            systems([dict(row, clip_count=4)], None)
        with self.assertRaises(ValueError):
            systems([dict(row, is_cap_count=3)], None)
        with self.assertRaises(ValueError):
            systems([dict(row, clip_upper_count=5, clip_upper_fraction=0.5)], None)

    def test_m6(self):
        rows = [
            dict(
                policy_lag=lag,
                active_tokens=n,
                clip_fraction=a + b,
                clip_upper_fraction=a,
                clip_lower_fraction=b,
                is_capped_fraction=c,
                generated_tokens=t,
                generation_seconds=seconds,
            )
            for lag, n, a, b, c, t, seconds in [
                (0, 100, 0.1, 0.2, 0.4, 30, 1),
                (1, 200, 0.2, 0.1, 0.6, 0, 0),
                (0, 300, 0.3, 0.1, 0.8, 90, 5),
            ]
        ]
        accounting = systems(rows, 12)
        self.assertEqual(accounting["by_lag"]["0"]["clip_upper_fraction"], 0.25)
        self.assertAlmostEqual(accounting["by_lag"]["0"]["is_capped_fraction"], 0.7)
        self.assertAlmostEqual(accounting["overall"]["clip_fraction"], 0.35)
        self.assertEqual(accounting["generation_tokens_per_second"], 20)
        self.assertEqual(accounting["end_to_end_tokens_per_second"], 10)
        del rows[0]["clip_lower_fraction"]
        self.assertIsNone(systems(rows, None)["overall"]["clip_lower_fraction"])
        rows[1]["generated_tokens"] = 2
        with self.assertRaises(ValueError):
            systems(rows, None)

    def test_peak_survives_recovery(self):
        # At t=8 peak=1. t=13..26 are low, t=27 is exactly half and clears the streak.
        # t=28..31 stay at half. t=32..51 are below half the original peak.
        series = (
            [Fraction(1)] * 8
            + [Fraction(0)] * 15
            + [Fraction(1)] * 4
            + [Fraction(0)] * 24
        )
        self.assertIsNone(collapse_step(series[:-1]))
        self.assertEqual(collapse_step(series), 51)
        self.assertIsNone(collapse_step([Fraction(1)] * 8 + [Fraction(1, 2)] * 50))
        self.assertIsNone(collapse_step(series[:15] + [None] + series[16:]))
