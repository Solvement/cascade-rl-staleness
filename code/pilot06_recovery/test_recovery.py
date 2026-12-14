import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock
from . import PROTOCOL, SOURCE, CONTEXT
from .reference import check_lengths, receipt
from .controller import RecoveryPod, AfterMerge, recovery_seconds
from .__main__ import quarantine
from pilot06_ops.budget import Estimate, FULL_STEPS, Meter
from pilot06_ops.transport import Pod
from pilot06_ops.receipts import read


def lengths():
    sizes = {"if": [100] * 256, "math": [742] * 256}
    sizes["if"][167] = 4719
    sizes["if"][234] = 4722
    return sizes


class RecoveryTest(unittest.TestCase):
    def test_lengths(self):
        check_lengths(lengths())
        self.assertEqual(receipt()["max_model_len"], 8192)
        for bad in (0, 2049, CONTEXT - 2048 + 1, True, 1.5):
            changed = lengths()
            changed["if"][4] = bad
            with self.assertRaises(ValueError):
                check_lengths(changed)

    def test_swapped_or_missing(self):
        for faulty in (
            {"math": [300] * 256},
            dict(reversed_domain=lengths()["if"], math=[742] * 256),
            {"if": lengths()["if"][::-1], "math": [742] * 256},
        ):
            with self.assertRaises(ValueError):
                check_lengths(faulty)

    def test_failure_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "results"
            for name in ("bank", "evidence/bank"):
                (root / name).mkdir(parents=True)
                (root / name / "original").write_bytes(b"evidence")
            quarantine(root)
            for name in ("bank", "evidence/bank"):
                self.assertFalse((root / name).exists())
                self.assertEqual(
                    (root.parent / "e532-failed" / name / "original").read_bytes(),
                    b"evidence",
                )
            self.assertEqual(read(root / "evidence/e532.json")["s1_source_id"], SOURCE)
            with self.assertRaises(ValueError):
                quarantine(root)

    def test_no_retraining(self):
        p = object.__new__(RecoveryPod)
        for args in (
            ["train", "--stage", "S1"],
            ["merge"],
            ["freeze"],
            ["evaluate", "--stage", "base"],
            ["smoke"],
        ):
            with self.assertRaises(ValueError):
                p.job("no", args, 10)
        p.run = MagicMock(return_value=3.0)
        p.command = MagicMock(return_value=b"")
        p.job("bank", ["bank"], 10)
        self.assertIn("pilot06_recovery", p.run.call_args.args[1])
        with patch.object(Pod, "job", return_value=2):
            self.assertEqual(
                p.job("i", ["train", "--stage", "I1", "--k", "4", "--seed", "1"], 10), 2
            )

    def test_s1_gate_and_full_design(self):
        with tempfile.TemporaryDirectory() as temp:
            for allowed in (False, True):
                job = MagicMock(return_value=100)
                p = MagicMock(gpu="RTX A5000")
                p.read.return_value = dict(
                    kind="DIAGNOSTIC",
                    seed=42,
                    n=8,
                    generations=8,
                    mixed_group_fraction=0.5,
                )
                runner = AfterMerge(
                    p,
                    Path(temp),
                    None,
                    Meter(5, 0.27, 240, 1.5, 0),
                    clock=MagicMock(time=lambda: 10),
                )
                runner.est = Estimate(
                    4700,
                    10485,
                    8045,
                    2815,
                    1263,
                    762,
                    423,
                    2815,
                    240,
                    300,
                    9000,
                    400,
                    8,
                )
                runner.after_base = 0.76
                runner.pairs = 3
                runner.steps = FULL_STEPS
                runner.job = job
                runner.note = MagicMock()
                runner.measure = MagicMock()
                runner.snapshot = MagicMock(return_value=allowed)
                self.assertGreater(
                    recovery_seconds(runner.est), runner.est.bank + runner.est.full
                )
                status = runner.formal()
                self.assertEqual(status, "complete" if allowed else "s1_gain_below_28")
                self.assertEqual(
                    runner.completed,
                    [(4, 1), (1, 1), (4, 2), (1, 2), (4, 3), (1, 3)] if allowed else [],
                )
                self.assertEqual(runner.measure.call_count, 55 if allowed else 1)
                self.assertEqual(
                    [call.args[0] for call in job.call_args_list][:1], ["bank"]
                )
                self.assertNotIn(
                    "train-S1", [call.args[0] for call in job.call_args_list]
                )
                self.assertEqual(receipt()["protocol_id"], PROTOCOL)
