"""Offline tests. No external account, model or device."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from . import OPEN, END, PRIOR, MODELS
from .stage import verify_plan
from .rules import ranked, choose, adjusted, validate
from .controller import Alternate, TierPod
from pilot06_ops.budget import Estimate, Meter, design
from pilot06_ops.test_ops import FakePod, Clock, config
from pilot06_ops.bundle import digest, record
from pilot06_fresh.criteria import identity


def meter(price=0.59):
    return Meter(OPEN, price, 240, PRIOR, 0)


def example():
    return Estimate(4229, 10630, 8643, 2877, 1235, 714, 408, 2877, 240, 300, 9000, 400)


def product(key, price):
    return dict(
        gpuId=MODELS[key][0],
        memoryInGb=MODELS[key][1],
        available=True,
        secureCloud=True,
        securePricePerHr=price,
        dataCenterAvailability=[dict(stockStatus="High", dataCenterId="TEST")],
    )


def signed(obj, **kwargs):
    p = dict(obj, **kwargs)
    p.pop("protocol_id", None)
    return dict(p, protocol_id=identity(p))


def plan(n=3, sparse=False):
    obj = dict(
        steps=144,
        eval_steps=list(range(0, 145, 16)),
        frozen_at_ns=1,
        smoke={
            k: str(i) * 64 for i, k in enumerate(("S1", "I1-k1-s1", "I1-k4-s1", "eval"))
        },
        pairs=n,
        seeds=list(range(1, n + 1)),
        execution_order=[f"I1-k{k}-s{s}" for k, s in design(n)],
    )
    if sparse:
        obj.update(eval_steps=[0, 16, 144], schedule="sparse")
    return signed(obj)


class Rules(unittest.TestCase):
    def test_order(self):
        a = product("RTX A5000", 0.27)
        b = product("RTX 3090", 0.25)
        c = product("A40", 0.25)
        self.assertEqual(
            [x["model"] for x in ranked([b, c, a], OPEN - 1)], ["RTX A5000"]
        )
        self.assertEqual(
            [x["model"] for x in ranked([b, c, a], OPEN)],
            ["RTX A5000", "A40", "RTX 3090"],
        )
        a["securePricePerHr"] = 0.28
        self.assertEqual(ranked([a], OPEN - 1), [])
        self.assertEqual(
            [x["model"] for x in ranked([a, c, b], OPEN)],
            ["A40", "RTX 3090", "RTX A5000"],
        )
        self.assertFalse(ranked([a], OPEN)[0]["primary"])
        self.assertFalse(ranked([a, b, c], END))

    def test_reject_unqualified(self):
        a = product("A40", 0.60)
        for k, v in dict(
            available=False,
            secureCloud=False,
            securePricePerHr=0.601,
            memoryInGb=24,
            dataCenterAvailability=[],
            gpuId="NVIDIA L4",
        ).items():
            self.assertFalse(ranked([{**a, k: v}], OPEN))
        for change in [
            dict(stockStatus="Unavailable"),
            dict(secureCloud=False),
            dict(cloudType="COMMUNITY"),
        ]:
            self.assertFalse(
                ranked(
                    [
                        dict(
                            a,
                            dataCenterAvailability=[
                                dict(a["dataCenterAvailability"][0], **change)
                            ],
                        )
                    ],
                    OPEN,
                )
            )
        self.assertFalse(ranked([a, a], OPEN))
        self.assertTrue(ranked([a], OPEN))

    def test_validate(self):
        cfg = dict(
            config(),
            revision="e535c",
            meter=vars(meter()),
            secure_cloud=True,
            balance_at_start_usd=20 - PRIOR,
        )
        self.assertEqual(validate(cfg, OPEN), meter())
        for change in (
            dict(gpu="L4"),
            dict(gpu="RTX A5000", meter=vars(meter(0.27))),
            dict(automatic_refill=True),
            dict(secure_cloud=False),
            dict(balance_at_start_usd=20),
            dict(meter=vars(meter(0.601))),
            dict(meter=vars(replace(meter(), started=OPEN - 1))),
            dict(meter=vars(replace(meter(), total_disk_gb=238))),
        ):
            with self.assertRaises(ValueError):
                validate(dict(cfg, **change), OPEN)
        with self.assertRaises(ValueError):
            validate(cfg, OPEN + 3600)

    def test_choices_and_debits(self):
        for price, pairs, schedule in (
            (0.23, 3, "full"),
            (0.34, 2, "full"),
            (0.59, 2, "sparse"),
        ):
            result, opt = choose(meter(price), OPEN + 3600, example(), 110)
            self.assertEqual((result["pairs"], result["schedule"]), (pairs, schedule))
            self.assertEqual(opt.close, 9000)
            self.assertEqual(result["additional_s"], 390)
        self.assertAlmostEqual(
            result["projected_usd"]["sparse_2"],
            PRIOR + (0.59 + 24 / 672) * (1 + (opt.remaining(2) + 390) / 3600),
        )
        fail, empty = choose(meter(0.60), OPEN + 3600, example(), 1300)
        self.assertIsNone(empty)
        self.assertGreater(fail["projected_usd"]["sparse_2"], 17.50)
        self.assertAlmostEqual(fail["close_s_by_pairs"]["2"], 1300 * 29 * 1.1)
        with self.assertRaises(ValueError):
            choose(meter(), OPEN + 3599, example(), 100)

    def test_freeze_line_and_performance(self):
        e = example()
        seconds = 3600 + replace(e, middle_count=1).remaining(2) + 390
        price = (17.5 - PRIOR) * 3600 / seconds - 24 / 672
        for shift, admit in ((-1e-8, True), (1e-8, False)):
            result, opt = choose(meter(price + shift), OPEN + 3600, e, 100)
            self.assertEqual(bool(opt), admit)
        self.assertEqual(adjusted(e, [50] * 8, 4300, 40)[2], 1)
        self.assertEqual(adjusted(e, [55] * 8, 4300, 40)[2], 1.375)
        self.assertEqual(adjusted(e, [55] * 8, 4300, 50)[2], 1)
        with self.assertRaises(ValueError):
            adjusted(e, [0] * 8, 4300, 40)

    def test_protocol(self):
        old = plan()
        with patch("pilot06_tier.stage.OLD_PLAN", old["protocol_id"]):
            for n, short in ((3, False), (2, False), (2, True)):
                new = signed(
                    plan(n, short),
                    frozen_at_ns=2,
                    smoke={k: v[:-1] + "a" for k, v in old["smoke"].items()},
                )
                verify_plan(old, new)
                for change in (
                    dict(steps=143),
                    dict(smoke=old["smoke"]),
                    dict(pairs=3.0),
                    dict(frozen_at_ns=1),
                    dict(execution_order=[]),
                    dict(eval_steps=[0, 144]),
                ):
                    with self.assertRaises(ValueError):
                        verify_plan(old, signed(new, **change))

    def test_no_import(self):
        with self.assertRaises(ValueError):
            TierPod.job(None, "import-timing", ["import-timing"], 30)


class SimPod(FakePod):
    gpu = "A40"

    def __init__(self, clock, root):
        super().__init__(clock)
        self.root = root

    def export(self, label, seconds, weights=False):
        super().export(label, seconds, weights)
        path = self.root / f"snapshot-{label}.tar.gz"
        path.write_bytes(b"synthetic")
        return dict(
            name=path.name,
            sha256=digest(path),
            bytes=path.stat().st_size,
            weights=weights,
        )

    def read(self, path):
        if path.endswith("terminal.json"):
            return dict(super().read(path), label=path)
        if path == "protocol.json":
            return signed(
                plan(self.pairs, self.sparse), frozen_at_ns=2, smoke=self.hashes
            )
        if path == "evidence/freeze.json":
            return dict(protocol_id=self.read("protocol.json")["protocol_id"])
        return super().read(path)

    def supply(self, *args):
        self.hashes = {}
        for k in plan()["smoke"]:
            folder = self.root / "verified-snapshot-timing" / "smoke" / k
            folder.mkdir(parents=True)
            record(folder / "terminal.json", self.read(f"smoke/{k}/terminal.json"))
            record(folder / "timing.json", self.read(f"smoke/{k}/timing.json"))
            self.hashes[k] = digest(folder / "terminal.json")
        return dict(release_verified=True)


class Flow(unittest.TestCase):
    def test_hour_before_freeze_and_base_stop(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            clock = Clock()
            clock.now = OPEN + 19
            pod = SimPod(clock, root)
            ctl = Alternate(pod, root, None, meter(), clock=clock)
            ctl.original = plan()
            with (
                patch(
                    "pilot06_tier.controller.check_devices",
                    return_value={"name": "NVIDIA A40"},
                ),
                patch("pilot06_tier.controller.verify_full", side_effect=pod.supply),
                patch("pilot06_tier.stage.OLD_PLAN", ctl.original["protocol_id"]),
            ):
                self.assertTrue(ctl.smoke())
            self.assertEqual(
                [t for name, t in pod.history if name == "freeze"], [OPEN + 3600]
            )
            self.assertEqual(
                sum(name.startswith("smoke-") for name, _ in pod.history), 4
            )
            with patch(
                "pilot06_tier.controller.replay_base", return_value=dict(passed=False)
            ):
                with self.assertRaisesRegex(ValueError, "base mismatch"):
                    ctl.formal()
            self.assertTrue((root / "base-comparison.json").exists())
            self.assertNotIn("train-S1", dict(pod.history))
            self.assertFalse(ctl.dirty)

    def test_full_and_sparse_inherit_every_approved_point(self):
        from .stage import lineage
        from unittest.mock import Mock
        import json

        for sparse in (False, True):
            with TemporaryDirectory() as td:
                root = Path(td)
                clock = Clock()
                clock.now = OPEN + 3601
                pod = SimPod(clock, root)
                task = Alternate(pod, root, None, meter(), clock=clock)
                task.device = {"name": "NVIDIA A40"}
                task.pairs = 2 if sparse else 3
                task.plan = plan(task.pairs, sparse)
                task.steps = task.plan["eval_steps"]
                task.est = replace(example(), middle_count=1 if sparse else 8)
                task.smoke_mean = 40
                pod.command = Mock(
                    return_value="\n".join(
                        json.dumps({"step": i, "step_elapsed_seconds": 51})
                        for i in range(1, 9)
                    )
                )
                receipt = dict(
                    lineage(task.plan, task.device["name"]), s1_source_id="new"
                )
                read = pod.read
                pod.read = (
                    lambda path: receipt
                    if path == "evidence/e535-source.json"
                    else read(path)
                )
                task.snapshot = Mock(return_value=True)
                with patch(
                    "pilot06_tier.controller.replay_base",
                    return_value=dict(passed=True),
                ):
                    self.assertEqual(task.formal(), "complete")
                self.assertEqual(task.completed, design(task.pairs))
                self.assertGreater(task.est.i1_k4, example().i1_k4)
                self.assertEqual(task.snapshot.call_count, 1 + 2 * task.pairs)
                history = [label for label, _ in pod.history]
                self.assertEqual(
                    history[:7],
                    [
                        "base",
                        "copy-baseline",
                        "train-S1",
                        "merge",
                        "bind",
                        "bank",
                        "S1-000",
                    ],
                )
                self.assertEqual(
                    [x for x in history if x.startswith("I1-")],
                    [
                        f"I1-k{k}-s{s}-{step:03d}"
                        for k, s in design(task.pairs)
                        for step in task.steps[1:]
                    ],
                )

    def test_refusal_label(self):
        self.assertEqual(
            Alternate.reason("minimum_exceeds_17"), "minimum_exceeds_17.50"
        )
        self.assertEqual(Alternate.reason("complete"), "complete")
