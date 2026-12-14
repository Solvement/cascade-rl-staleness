"""CPU only. No instance, no SSH, and no real results."""

import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from .budget import (
    Meter,
    PILOT,
    TASKS,
    design,
    extrapolate,
    can_start,
    select,
    guard,
    measured_selection,
    scheduled_steps,
    CloseOut,
)
from .campaign import Campaign, validate
from .forecast import DISK, RESERVES, proxy, screen
from .receipts import check_selection, gate, unpack
from .transport import Pod
from .bundle import digest


class Clock:
    def __init__(self):
        self.now = 10000

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def timing(seconds=1):
    def field(count):
        return dict(n=16, full_n=count, seconds=seconds)

    dual = {k: field(1024) for k in ("if", "math")}
    return dict(
        schema="pilot06-timing-v1",
        eval_load_seconds=4,
        kl_load_seconds=3,
        bank_load_seconds=2,
        total_seconds=9 + 9 * seconds,
        tasks={k: field(c) for k, c in TASKS.items()},
        bank=dual,
        kl=dual,
    )


def ready():
    return dict(
        pilot=PILOT, kind="TIMING", status="complete", returncode=0, elapsed_seconds=90
    )


def config():
    return dict(
        pilot=PILOT,
        gpu="A40",
        pod_id="example1",
        dedicated_disposable_pod="example1",
        prepaid_only=True,
        automatic_refill=False,
        no_other_resources=True,
        network_volume=False,
        quote_verified=True,
        balance_at_start_usd=20,
        meter=dict(
            started=10000, gpu_usd_h=0.59, total_disk_gb=DISK, prior_usd=0, extra_usd=0
        ),
    )


class FakePod:
    def space(self, pairs):
        return {}

    def __init__(self, clock, scale=1):
        self.history = []
        self.closed = False
        self.clock = clock
        self.scale = scale
        self.armed = False

    def arm(self, bundle, deadline):
        self.armed = True

    def renew(self, n):
        pass

    def set_deadline(self, n):
        pass

    def run(self, label, args, seconds):
        if label == "freeze":
            self.pairs = int(args[-1])
            self.sparse = "sparse" in args
        self.history.append((label, self.clock.time()))
        self.clock.sleep(20)
        return 20

    job = run

    def read(self, path):
        if path.endswith("terminal.json"):
            return ready()
        if path.endswith("timing.json"):
            if path.startswith("smoke/eval/"):
                return timing(self.scale)
            return dict(
                steps=8,
                mixed_group_fraction=0.25,
                mean_step_s=10,
                step_seconds=[10] * 8,
            )
        if path == "protocol.json":
            return dict(
                protocol_id="mock",
                order_seed=20261213,
                pairs=self.pairs,
                eval_steps=[0, 16, 144] if self.sparse else list(range(0, 145, 16)),
                **({"schedule": "sparse"} if self.sparse else {}),
                execution_order=[f"I1-k{k}-s{s}" for k, s in design(self.pairs)],
            )
        if path.endswith("kl.exit.json"):
            return dict(elapsed_seconds=5)
        if path == "probe/summary.json":
            return dict(
                kind="DIAGNOSTIC",
                seed=42,
                n=8,
                generations=8,
                mixed_group_fraction=0.25,
            )
        raise AssertionError(path)

    def export(self, label, seconds, weights=False):
        self.history.append(("copy-" + label, self.clock.time()))
        self.clock.sleep(2)
        return dict(name=label)

    def close(self, receipt):
        self.closed = True
        return "fake"


class TestBudget(unittest.TestCase):
    def test_only_order(self):
        self.assertEqual(design(3), [(4, 1), (1, 1), (4, 2), (1, 2), (4, 3), (1, 3)])
        self.assertEqual(design(3)[:4], design(2))
        for n in [False, 1, 4, 3.0]:
            with self.assertRaises(ValueError):
                design(n)

    def test_first_hour_and_two_cuts(self):
        estimate = proxy()
        for rate, expected in ((0.4, 3), (0.59, 2), (1.09, None)):
            r = select(Meter(1, rate, DISK, 0, 0), 3601, estimate)
            self.assertEqual(r["pairs"], expected)
            self.assertGreater(r["already_counted_usd"], rate)
        self.assertEqual(estimate.remaining(2, design(2), True), estimate.close)
        self.assertAlmostEqual(
            estimate.remaining(2, design(2)[:-1], True),
            estimate.close
            + estimate.i1_k1
            + 8 * estimate.middle
            + estimate.full
            + 9 * estimate.kl
            + estimate.export,
        )
        self.assertIsNone(select(Meter(1, 0.59, DISK, 1, 1), 3601, estimate)["pairs"])

    def test_allowance(self):
        m = Meter(1, 0.59, DISK, 0, 0)
        now = m.deadline(18) - 125 - 10
        self.assertTrue(can_start(m, now, 100, 10))
        self.assertFalse(can_start(m, now + 0.01, 100, 10))
        self.assertLessEqual(guard(m, now, 100, 10), 125)
        self.assertEqual(guard(m, 1, 100, 10), 150)
        with self.assertRaises(RuntimeError):
            guard(m, m.deadline(18), 1, 10)

    def test_input_validation(self):
        for changes in (
            dict(prepaid_only=False),
            dict(gpu="L40S"),
            dict(automatic_refill=True),
            dict(balance_at_start_usd=21),
            dict(dedicated_disposable_pod="invalid"),
        ):
            with self.assertRaises(ValueError):
                validate({**config(), **changes}, 10001)
        for now in [9999, 13600]:
            with self.assertRaises(ValueError):
                validate(config(), now)
        for rate in [0, -1, float("nan"), True]:
            with self.assertRaises(ValueError):
                Meter(1, rate, 1, 0, 0)

    def test_smoke(self):
        obs = {
            name: (dict(steps=8, mean_step_s=10, mixed_group_fraction=0.25), ready())
            for name in ("I1-k1-s1", "I1-k4-s1", "S1")
        }
        panel = timing()
        result = extrapolate(obs, panel, **RESERVES)
        self.assertEqual(
            (result.s1, result.i1_k1, result.kl, result.bank), (970, 1450, 131, 130)
        )
        self.assertEqual(result.middle, 4 + 1041 / 16)
        self.assertEqual(result.full, 4 + 2960 / 16)
        panel["bank"]["if"]["full_n"] = 0
        with self.assertRaises(ValueError):
            extrapolate(obs, panel, **RESERVES)

    def test_gate(self):
        for gain in (27, 28):
            data = dict(
                n=541,
                base_correct=241,
                s1_correct=241 + gain,
                required_gain=28,
                passed=gain == 28,
                gain_count=gain,
            )
            self.assertIs(gate(data), gain == 28)
            for changes in (
                dict(passed=1),
                dict(passed=gain != 28),
                dict(n=539),
                dict(base_correct=242),
            ):
                with self.assertRaises(ValueError):
                    gate({**data, **changes})

    def scenario(self, passed=True, scale=1, broken=False, revised=False):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            clock = Clock()
            pod = FakePod(clock, scale)
            cfg = config()
            if revised:
                pod.gpu = "RTX 3090"
                cfg.update(
                    gpu=pod.gpu, revision="e513", balance_at_start_usd=19.5908150833
                )
                cfg["meter"].update(gpu_usd_h=0.50, prior_usd=0.4091849167)
            camp = Campaign(pod, out, out, validate(cfg, clock.time()), clock=clock)
            f = out / "test-input"
            f.write_bytes(b"SYNTHETIC")

            def fake(snap, local, analysis, label, costs, final):
                if broken:
                    raise ValueError("bad transfer")
                return label, local / (label + ".json"), lambda: dict(passed=passed)

            with (
                patch("builtins.print"),
                patch("pilot06_ops.campaign.inspect_copy", side_effect=fake),
                patch(
                    "pilot06_ops.campaign.verify_full",
                    side_effect=lambda *a: dict(a[1], release_verified=True),
                ),
            ):
                if broken:
                    with self.assertRaises(ValueError):
                        camp.execute(f, cfg)
                else:
                    camp.execute(f, cfg)
            self.assertTrue(pod.closed)
            for label, t in pod.history:
                if label.startswith(("train-", "freeze", "base")):
                    self.assertGreaterEqual(t, 13600)
            return [label for label, t in pod.history]

    def test_flow(self):
        sequence = self.scenario()
        self.assertEqual(sequence.count("train-S1"), 1)
        self.assertEqual(len([e for e in sequence if e.startswith("train-I1")]), 6)
        prev = "copy-S1"
        for k, s in design(3):
            name = f"I1-k{k}-s{s}"
            start = sequence.index("train-" + name)
            self.assertLess(sequence.index(prev), start)
            self.assertEqual(
                sequence[start + 1 : start + 10],
                [name + f"-{step:03d}" for step in range(16, 145, 16)],
            )
            prev = "copy-" + name
        self.assertEqual(sequence[-1], "copy-final")

    def test_stops(self):
        self.assertNotIn("probe", self.scenario(passed=False))
        stopped = self.scenario(scale=100)
        self.assertNotIn("freeze", stopped)
        self.assertEqual([x for x in stopped if x.startswith("copy-")], ["copy-timing"])
        result = self.scenario(broken=True)
        self.assertNotIn("probe", result)
        self.assertNotIn("copy-final", result)

    def test_local_selection_and_identity_bound_on_transfer(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp)
            design_record = dict(pairs=2, schedule="sparse", eval_steps=[0, 16, 144])
            (ledger / "design.json").write_text(json.dumps(design_record))
            (ledger / "freeze.json").write_text(json.dumps(dict(protocol_id="mock")))
            remote = dict(design_record, protocol_id="mock")
            self.assertEqual(check_selection(ledger, remote), (0, 16, 144))
            for wrong in (
                dict(remote, protocol_id="other"),
                dict(pairs=2, protocol_id="mock", eval_steps=list(range(0, 145, 16))),
            ):
                with self.assertRaises(ValueError):
                    check_selection(ledger, wrong)

    def test_second_offer(self):
        cfg = config()
        cfg.update(gpu="RTX A5000", revision="e513", balance_at_start_usd=19.5908150833)
        cfg["meter"].update(gpu_usd_h=0.27, prior_usd=0.4091849167)
        self.assertAlmostEqual(screen(validate(cfg, 10001))["full"], 11.458970854610387)
        cfg["gpu"] = "RTX 3090"
        cfg["meter"]["gpu_usd_h"] = 0.5
        prices = screen(validate(cfg, 10001))
        self.assertAlmostEqual(prices["full"], 19.7721275649)
        self.assertAlmostEqual(prices["sparse"], 12.9248560858)
        for field, value in (
            ("gpu_usd_h", 0.51),
            ("prior_usd", 0),
            ("total_disk_gb", 239),
            ("extra_usd", 5),
        ):
            bad = dict(cfg, meter={**cfg["meter"], field: value})
            with self.assertRaises(ValueError):
                validate(bad, 10001)

    def test_preference_and_measured_fallback(self):
        for scale, n, steps in [(5, 3, 9), (10, 2, 9), (20, 2, 2), (35, 0, 0)]:
            with self.subTest(scale=scale):
                labels = self.scenario(scale=scale, revised=True)
                self.assertEqual(labels.count("freeze"), int(bool(n)))
                self.assertEqual(
                    len([x for x in labels if x.startswith("train-I1")]), n * 2
                )
                for k, s in design(n) if n else ():
                    arm = f"I1-k{k}-s{s}"
                    self.assertEqual(
                        [x for x in labels if x.startswith(arm + "-")],
                        [
                            arm + f"-{i:03}"
                            for i in ((16, 144) if steps == 2 else range(16, 145, 16))
                        ],
                    )
                self.assertEqual(labels[-1], "copy-final" if n else "copy-timing")

    def test_schedule_not_inferred_from_missing_panels(self):
        p = dict(pairs=2, schedule="sparse", eval_steps=[0, 16, 144])
        self.assertEqual(scheduled_steps(p), (0, 16, 144))
        for invalid in (
            dict(p, pairs=3),
            dict(p, eval_steps=[0, 144]),
            dict(p, schedule="full"),
            dict(p, eval_steps=[False, 16, 144]),
            dict(pairs=2, eval_steps=[0, 16, 144]),
        ):
            with self.assertRaises(ValueError):
                scheduled_steps(invalid)
        m = Meter(1, 0.5, 240, 0.4091849167, 0)
        result, _ = measured_selection(m, 3601, proxy(), 400, True)
        self.assertAlmostEqual(result["close_s_by_pairs"]["2"], 400 * 29 * 1.1)
        self.assertAlmostEqual(result["close_s_by_pairs"]["3"], 400 * 41 * 1.1)
        self.assertAlmostEqual(
            result["projected_usd"]["2"] - result["projected_usd"]["sparse_2"],
            (proxy().middle + proxy().kl) * 28 * m.rate / 3600,
        )

    def test_unsafe_member(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tar = root / "fake.tar.gz"
            with tarfile.open(tar, "x:gz") as tf:
                tf.addfile(tarfile.TarInfo("../bad.json"), io.BytesIO())
            with self.assertRaises(ValueError):
                unpack(tar, root / "dest")
            self.assertFalse((root / "bad.json").exists())

    def test_termination_requires_verified_complete_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp)
            pod = Pod(dict(config(), ip="8.8.8.8", port=22), local)
            pod.armed = True
            original = local / "sample"
            original.write_bytes(b"fixture")
            receipt = dict(
                bytes=original.stat().st_size, sha256=digest(original), weights=True
            )

            def copy(args, **kwargs):
                (kwargs["cwd"] / args[-1]).write_bytes(original.read_bytes())

            def shell_result(cmd, *_):
                if cmd.startswith("du "):
                    return b"7"
                if cmd.startswith("df "):
                    return b"210000000000"
                return json.dumps(receipt).encode()

            with (
                patch.object(pod, "command", side_effect=shell_result),
                patch("shutil.disk_usage") as disk,
                patch.object(pod, "job"),
                patch.object(pod, "renew"),
                patch("subprocess.run", side_effect=copy),
            ):
                disk.return_value.free = 150_000_000_000
                self.assertEqual(pod.close(), "stop")
                verified = pod.export("final", 120, weights=True)
                self.assertEqual(pod.close(verified), "stop")
                verified.update(release_verified=True)
                self.assertEqual(pod.close(dict(verified, weights=False)), "stop")
                self.assertEqual(pod.close(verified), "delete")
                (local / verified["name"]).write_bytes(b"short")
                self.assertEqual(pod.close(verified), "stop")

    def test_price_and_reserve(self):
        cfg = config()
        cfg["meter"]["gpu_usd_h"] = 0.60
        with self.assertRaises(ValueError):
            validate(cfg, 10001)
        cfg = config()
        cfg["meter"]["prior_usd"] = 1.75
        cfg["balance_at_start_usd"] = 18.25
        with self.assertRaises(ValueError):
            validate(cfg, 10001)

    def test_half_finished_arm_preserves_volume(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp)
            clock = Clock()
            pod = FakePod(clock)
            cfg = config()
            camp = Campaign(
                pod, ledger, ledger, validate(cfg, clock.time()), clock=clock
            )
            camp.est = proxy()
            source = ledger / "input"
            source.write_bytes(b"fixture")
            with (
                patch("builtins.print"),
                patch.object(camp, "smoke", return_value=True),
                patch.object(camp, "formal", side_effect=CloseOut()),
                patch(
                    "pilot06_ops.campaign.verify_full",
                    side_effect=ValueError("unfinished"),
                ),
            ):
                self.assertEqual(camp.execute(source, cfg), "budget_during_run")
            result = json.loads((ledger / "full-receipt.json").read_bytes())
            self.assertTrue(result["preserve_volume"])
            self.assertFalse(result["release_verified"])
            self.assertIsNone(camp.receipt)
            self.assertTrue(pod.closed)

    def test_space_checked_on_destination(self):
        pod = Pod(dict(config(), ip="8.8.8.8", port=22), Path("."))
        for label, expected in (
            ("timing", "/opt/"),
            ("final", "/workspace/"),
            ("S1", "/opt/"),
        ):
            with (
                patch.object(pod, "renew"),
                patch.object(pod, "command", return_value=b"1") as calls,
            ):
                with self.assertRaisesRegex(RuntimeError, "insufficient space"):
                    pod.export(label, 120, weights=label != "S1")
                self.assertIn(expected, calls.call_args_list[0].args[0])
