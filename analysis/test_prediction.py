"""SYNTHETIC OLS checks with balanced, analytically solvable folds."""

import math
import unittest

import numpy as np

from .prediction import cv, h2


def grid(extra=0):
    return [
        {"seed": s, "k": 2**j, "x": s, "y": 2 * s + extra * j, "id": f"{j}-{s}"}
        for j in range(4)
        for s in (1, 2, 3)
    ]


class SyntheticPrediction(unittest.TestCase):
    def test_kl_only(self):
        result = h2(grid())
        self.assertEqual(result["status"], "supported")
        self.assertAlmostEqual(result["r2"], 1)
        primary = result["leave_k_out"]
        self.assertAlmostEqual(primary["rmse"]["mean"], math.sqrt(8 / 3))
        for mode in ("leave_k_out", "leave_run_out"):
            out = result[mode]
            self.assertEqual(out["rmse"]["kl"], 0)
            self.assertIsNone(out["relative_reduction"])
            self.assertEqual(out["absolute_reduction"], 0)
        loo = result["leave_run_out"]
        self.assertEqual(len(loo["folds"]), 12)
        self.assertAlmostEqual(loo["rmse"]["mean"], math.sqrt(8 / 3) * 12 / 11)
        for fold in loo["folds"]:
            self.assertEqual(fold["test"], [fold["held_out"]])
            self.assertNotIn(fold["held_out"], fold["train"])

    def test_k_effect_and_pooled_mse(self):
        # x and j are orthogonal. Held-out j residuals are -2,-2/3,+2/3,+2.
        result = h2(grid(1))
        self.assertAlmostEqual(result["r2"], 32 / 47)
        self.assertEqual(result["status"], "not_supported")
        primary = result["leave_k_out"]
        self.assertAlmostEqual(primary["rmse"]["mean"], math.sqrt(8 / 3 + 20 / 9))
        self.assertAlmostEqual(primary["rmse"]["kl"], math.sqrt(20 / 9))
        self.assertAlmostEqual(primary["relative_reduction"], 1)
        self.assertEqual(len(primary["folds"]), 4)
        for j, fold in enumerate(primary["folds"]):
            self.assertEqual(fold["held_out"], 2**j)
            self.assertEqual(fold["test"], [f"{j}-{s}" for s in (1, 2, 3)])
            self.assertFalse(set(fold["test"]) & set(fold["train"]))
            self.assertEqual(len(fold["train"]), 9)
            self.assertEqual(
                fold["extrapolate_log2k"], fold["test"] if j in (0, 3) else []
            )
            np.testing.assert_allclose(fold["predicted"]["mean"], [4 + (6 - j) / 3] * 3)
            np.testing.assert_allclose(
                fold["predicted"]["kl_plus_log2k"], [2 + j, 4 + j, 6 + j]
            )

    def test_held_out_labels_cannot_change_predictions(self):
        rows = grid(1)
        before = cv(rows, "k")["folds"][-1]
        for row in rows[-3:]:
            row["y"] += 1000
        after = cv(rows, "k")["folds"][-1]
        self.assertEqual(before["predicted"], after["predicted"])
        self.assertNotEqual(before["mse"], after["mse"])
        self.assertEqual(after["predicted"]["mean"], [5] * 3)
        rows[-1]["x"] = 99
        last = cv(rows, "k")["folds"][-1]
        self.assertEqual(last["extrapolate_x"], ["3-3"])
        self.assertEqual(last["x_range_train"], [1, 3])

    def test_degenerate(self):
        cases = [
            grid()[:-1],
            [dict(r, x=0.1) for r in grid()],
            [dict(r, y=4) for r in grid()],
            [dict(r, x=math.log2(r["k"])) for r in grid()],
            [dict(r, x=math.inf) for r in grid()],
        ]
        for rows in cases:
            self.assertEqual(h2(rows)["status"], "inconclusive")
        rows = grid()
        for r in rows[:-3]:
            r["x"] = math.log2(r["k"])
        bad = h2(rows)
        self.assertEqual(bad["status"], "inconclusive")
        self.assertIn("rank deficient", bad["leave_k_out"]["folds"][-1]["error"])

    def test_no_predictive_power(self):
        rows = grid()
        for r in rows:
            r["y"] = math.log2(r["k"])
        bad = h2(rows)
        self.assertAlmostEqual(bad["r2"], 0)
        self.assertFalse(bad["checks"]["beats_training_mean"])
        self.assertEqual(bad["status"], "not_supported")
