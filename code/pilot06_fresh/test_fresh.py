"""Local synthetic tests. No account, service, model or private file required."""

import hashlib
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from pilot06_ops.budget import Estimate, Meter
from pilot06_ops.transport import Pod
from . import OLD_COUNTS
from .criteria import adjust, compare, identity, verify_refreeze
from .controller import FreshPod, Replacement
from .history import BLOCK, RECEIVE, frame
from .pack import pack


def readings(**changes):
    return {k: v + changes.get(k, 0) for k, v in OLD_COUNTS.items()}


def est():
    return Estimate(
        4693.547, 10500, 8045, 2800, 1260, 761, 423, 2814, 240, 300, 9000, 400
    )


class Conditions(unittest.TestCase):
    def test_bounds(self):
        proof = compare(
            readings(ifeval=5, math500=5, ifbench=3, gsm8k=13, mmlu_redux=1)
        )
        self.assertTrue(proof["passed"])
        self.assertEqual(proof["other_four_delta"], 22)
        self.assertFalse(
            compare(readings(math500=5, ifbench=3, gsm8k=13, mmlu_redux=2))["passed"]
        )
        self.assertTrue(
            compare(readings(ifeval=-5, math500=-5, ifbench=-3, gsm8k=-13))["passed"]
        )
        self.assertEqual(proof["signed_delta"]["gsm8k"], 13)

    def test_no_cancellation(self):
        for k, v in dict(
            ifeval=6, math500=6, ifbench=4, gsm8k=14, mmlu_redux=4
        ).items():
            vals = readings(**{k: v})
            vals["gsm8k" if k != "gsm8k" else "math500"] -= 4
            self.assertFalse(compare(vals)["passed"])
        for bad in (True, 137.0, -1, 1320):
            with self.assertRaises(ValueError):
                compare(dict(OLD_COUNTS, gsm8k=bad))

    def test_first_eight(self):
        upd, _, scale = adjust(est(), [49.5625] * 8, 4200)
        self.assertEqual(scale, 1)
        self.assertEqual(upd, est())
        upd, _, scale = adjust(est(), [50.0] * 8, 5000)
        self.assertEqual(upd.s1, 5000)
        self.assertAlmostEqual(upd.i1_k1, 10500 * 50 / 39.65)
        self.assertAlmostEqual(upd.i1_k4, 8045 * 50 / 39.65)
        self.assertEqual(upd.kl, 423)
        for invalid in [[1] * 7, [float("nan")] * 8, [0] * 8]:
            with self.assertRaises(ValueError):
                adjust(est(), invalid, 4200)

    def test_plan(self):
        def signed(n, k=3):
            obj = dict(frozen_at_ns=n, pairs=k, steps=144)
            return dict(obj, protocol_id=identity(obj))

        old = signed(1000)
        with patch("pilot06_fresh.criteria.OLD_PLAN", old["protocol_id"]):
            verify_refreeze(old, signed(1001))
            for bad in (
                signed(1001, 3.0),
                signed(1001, 2),
                old,
                signed(990),
                dict(signed(1010), steps=16),
            ):
                with self.assertRaises(ValueError):
                    verify_refreeze(old, bad)

    def test_history(self):
        buf = io.BytesIO()
        data = b"a" * BLOCK + b"end"
        digest = frame(io.BytesIO(data), buf)
        self.assertEqual(digest, hashlib.sha256(data).hexdigest())
        good = buf.getvalue()
        for payload in (good, good[:-1], good + b"x", good[:-1] + b"y"):
            with tempfile.TemporaryDirectory() as folder:
                result = subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        "-c",
                        RECEIVE,
                        str(len(data)),
                        digest,
                        str(BLOCK),
                    ],
                    cwd=folder,
                    input=payload,
                    capture_output=True,
                )
                path = Path(folder) / "history.tar.gz"
                if payload == good:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(path.read_bytes(), data)
                    self.assertEqual(result.stdout.strip(), digest.encode())
                else:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertFalse(path.exists())

    def test_no_unpinned_pack(self):
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder) / "unknown"
            f.write_bytes(b"not original")
            with self.assertRaises(ValueError):
                pack(f, f, f, Path(folder) / "out")
            self.assertFalse((Path(folder) / "out").exists())

    def test_separate_routes(self):
        pod = SimpleNamespace(run=Mock(return_value=12), command=Mock(return_value=b""))
        for argv in (
            ["smoke", "--stage", "S1"],
            ["freeze", "--pairs", "2"],
            ["isolate"],
        ):
            with self.assertRaises(ValueError):
                FreshPod.job(pod, "no", argv, 1)
        with patch.object(Pod, "job", return_value=5) as regular:
            for argv in (
                ["evaluate", "--stage", "base"],
                ["train", "--stage", "S1"],
                ["probe"],
            ):
                self.assertEqual(FreshPod.job(pod, "regular", argv, 20), 5)
            self.assertEqual(regular.call_count, 3)
        for argv in (
            ["bank"],
            ["evaluate", "--stage", "S1"],
            ["evaluate", "--stage", "I1"],
        ):
            self.assertEqual(FreshPod.job(pod, "new", argv, 20), 12)
            self.assertIn("pilot06_bound", pod.run.call_args.args[1])
        FreshPod.job(pod, "timing", ["import-timing"], 99)
        self.assertIn("pilot06_fresh.stage", pod.run.call_args.args[1])

    def test_no_training_or_delete_on_base_mismatch(self):
        with tempfile.TemporaryDirectory() as folder:
            local = Path(folder)
            pod = Mock(armed=True, gpu="RTX A5000")
            pod.job.return_value = 100
            pod.export.return_value = {"name": "snapshot-baseline.tar.gz"}
            ctl = Replacement(
                pod,
                local,
                local,
                Meter(100, 0.27, 240, 1.45, 0),
                clock=SimpleNamespace(time=iter(range(110, 200)).__next__),
            )
            ctl.original = {}
            ctl.plan = {"protocol_id": "new"}
            ctl.pairs = 3
            ctl.est = est()
            ctl.smoke = Mock(return_value=True)
            ctl.note = Mock()
            with (
                patch(
                    "pilot06_fresh.controller.verify_base",
                    return_value=dict(protocol_id="new", passed=False),
                ),
                patch("pilot06_ops.campaign.digest", return_value="mock"),
            ):
                with self.assertRaisesRegex(ValueError, "base mismatch"):
                    ctl.execute(None, {"gpu": "RTX A5000"})
            self.assertEqual([a.args[0] for a in pod.job.call_args_list], ["base"])
            self.assertEqual(
                [a.args[0] for a in pod.export.call_args_list], ["baseline"]
            )
            pod.close.assert_called_once_with(None)
            self.assertTrue((local / "base-comparison.json").exists())
