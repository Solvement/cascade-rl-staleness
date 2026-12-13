"""SYNTHETIC arithmetic oracles. MATH-derived matching weights stay fixed."""

import unittest
from fractions import Fraction

import numpy as np

from .metrics import (
    bootstrap,
    collapse_step,
    crossing,
    paired_t,
    interval_labels,
    prompt_differences,
    transitions,
)


def path(gains, losses):
    return [
        dict(gain=g, loss=y, kl=y / 10, step=t * 16)
        for t, (g, y) in enumerate(zip(gains, losses))
    ]


class SyntheticMatching(unittest.TestCase):
    def test_nonmonotone(self):
        points = path([0, 4, 2, 6], [0, 2, 6, 10])
        first = crossing(points, 3)
        last = crossing(points, 3, last=True)
        for row, weight, loss, steps in (
            (first, 0.75, 1.5, (0, 16, 16)),
            (last, 0.25, 7, (32, 48, 32)),
        ):
            self.assertEqual(row["weight"], weight)
            self.assertEqual(row["loss"], loss)
            self.assertAlmostEqual(row["kl"], loss / 10)
            self.assertEqual(
                (row["left"]["step"], row["right"]["step"], row["nearest_step"]), steps
            )

    def test_plateaus_exact_endpoints_and_ties(self):
        points = path([0, 0, 3, 3, 2, 3, 3], [0, 1, 2, 3, 4, 5, 6])
        self.assertEqual(crossing(points, 3)["loss"], 2)
        self.assertEqual(crossing(points, 3, last=True)["loss"], 5)
        self.assertEqual(crossing(points, 1.5)["nearest_step"], 16)
        self.assertEqual(
            crossing(path([0, 0.2, 0.4], [0, 1, 2]), 0.3)["nearest_step"], 16
        )
        for target in (0, 4, float("nan")):
            with self.assertRaises(ValueError):
                crossing(points, target)
        with self.assertRaises(ValueError):
            crossing(points[::-1], 2)

    def test_h1(self):
        h = paired_t([3, 4, 5])
        self.assertEqual((h["mean"], h["df"], h["decision"]), (4, 2, "increase"))
        np.testing.assert_allclose(h["ci95"], [1.5158623, 6.4841377], atol=1e-6)
        for values, expected in (
            ([-3, -4, -5], "reversal"),
            ([-1, 0, 1], "bounded_small"),
            ([0, 3, 6], "uncertain"),
            ([2, 2, 4], "uncertain"),
            ([3, 3, 3], "degenerate"),
        ):
            self.assertEqual(paired_t(values)["decision"], expected)
        with self.assertRaises(ValueError):
            paired_t([3])
        self.assertAlmostEqual(h["p_value"], 1 - 4 * (3 / 50) ** 0.5)
        for sign, label in ((-1, "reversal"), (1, "increase")):
            for n in (3, 4, 5):
                result = paired_t([sign * (1 + 0.1 * i) for i in range(n)])
                self.assertEqual(result["direction"], label)
                self.assertTrue(result["bounded_small"])
                self.assertEqual(result["df"], n - 1)
                self.assertLess(result["p_value"], 0.05)
        for value in (0, 3):
            self.assertIsNone(paired_t([value] * 5)["p_value"])
            self.assertIsNone(paired_t([value] * 5)["ci95"])

    def test_strict_margin(self):
        for lo, hi in ((-3, 1), (-1, 3), (3, 4), (-4, -3)):
            labels = interval_labels(lo, hi)
            self.assertFalse(labels["bounded_small"] or labels["beyond_margin"])
        self.assertTrue(interval_labels(-5, -3.1)["beyond_margin"])
        self.assertTrue(interval_labels(3.1, 4)["beyond_margin"])

    def test_peak_at_eight(self):
        self.assertIsNone(collapse_step([1] + [0] * 26))
        self.assertEqual(collapse_step([1] + [0] * 27), 28)
        self.assertEqual(collapse_step([1] * 8 + [0] * 20 + [0] * 4), 32)
        self.assertIsNone(collapse_step([1] * 8 + [Fraction(1, 2)] * 40))
        self.assertIsNone(collapse_step([0] * 144))
        self.assertIsNone(collapse_step([1, None] + [0] * 142))
        # Recovery clears the consecutive count but cannot lower the peak.
        self.assertEqual(
            collapse_step([1] + [0] * 17 + [Fraction(1, 2)] + [0] * 27), 46
        )

    def test_prompt_transitions(self):
        a = dict(a=1, b=1, c=0, d=0, e=1)
        b = dict(e=0, d=1, c=0, b=0, a=1)
        self.assertEqual(transitions(a, b), {"00": 1, "01": 1, "10": 2, "11": 1})
        self.assertIsNone(transitions(a, dict(b, f=1)))

    def test_paired_resampling(self):
        # Per-ID endpoint contrast is +1 on 100, -1 on 100, 0 on 341.
        # Shared baseline cancels. Mean of the five right weights is 0.6.
        ids = {str(i).zfill(3): i % 2 for i in range(541)}
        brackets = [
            {"left": {"step": 0}, "right": {"step": 16}, "weight": w / 5}
            for w in range(1, 6)
        ]

        def arm(start):
            end = {key: int(start <= int(key) < start + 100) for key in reversed(ids)}
            return {"scores": {0: ids, 16: end}, "crossings": brackets}

        a, b = arm(0), arm(100)
        np.testing.assert_allclose(
            prompt_differences(a, b, ids), [-60] * 100 + [60] * 100 + [0] * 341
        )
        result = bootstrap([(a, b), (a, a), (b, b)], ids)
        self.assertEqual(result["per_seed_ci95"][1:], [[0, 0], [0, 0]])
        rng = np.random.default_rng(20261211)
        samples = rng.integers(541, size=(10000, 541))
        delta = (samples < 100).sum(axis=1) - ((samples >= 100) & (samples < 200)).sum(
            axis=1
        )
        ordered = np.sort(-20 * delta / 541)
        expected = [
            ordered[249] * 0.025 + ordered[250] * 0.975,
            ordered[9749] * 0.975 + ordered[9750] * 0.025,
        ]
        np.testing.assert_allclose(result["mean_ci95"], expected, atol=1e-12)
        b["scores"][16] = dict(reversed(list(a["scores"][16].items())))
        np.testing.assert_array_equal(prompt_differences(a, b, ids), np.zeros(541))
        del b["scores"][16]["000"]
        with self.assertRaises(ValueError):
            prompt_differences(a, b, ids)
