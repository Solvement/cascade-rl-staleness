"""SYNTHETIC attacks on the EXPERIMENT reader. Never persist reports."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .e0 import convert
from .formal import HOLDOUTS, SOURCE_ID
from .records import read
from .synthetic import synthetic_plan, synthetic_protocol
from .test_e0 import make, write, MODEL_ID, lines, update


class SyntheticFormal(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(prefix="SYNTHETIC-contract-")
        self.addCleanup(tmp.cleanup)
        root = self.root = Path(tmp.name)
        path = self.path = make(root)
        spec = json.loads(path.read_text())
        spec.update(
            kind="EXPERIMENT", plan=synthetic_plan(MODEL_ID), merge="merge.json"
        )
        write(path, spec)
        write(
            root / "merge.json",
            dict(
                model_id=MODEL_ID,
                source_id=SOURCE_ID,
                merged_to_reload_max_abs=0,
                repeat_max_abs=0,
                premerge_to_reload_mean_abs=0.001,
                premerge_to_reload_max_abs=0.003,
            ),
        )
        base = root / "fake-1"
        cfg = base / "run.json"
        write(cfg, dict(json.loads(cfg.read_text()), learning_rate=1e-5))
        start, end = [
            json.loads(line)
            for line in (base / "events.jsonl").read_text().splitlines()
        ]
        start["started_ns"] = end["started_ns"] = 2
        lines(base / "events.jsonl", [start, end])
        write(base / "execution.json", end)
        for stage, step in [(0, 0), (1, 16)]:
            for kind in ("eval", "kl"):
                file = root / f"fake-{stage}-{step}-{kind}" / "summary.json"
                data = json.loads(file.read_text())
                data.update(formal=True, step=step)
                if kind == "kl":
                    data.update(scope="dual", savings_sha256=None)
                    data["reference"].update(
                        formal=True,
                        token_sha256="f" * 64,
                        sources_sha256=HOLDOUTS,
                        max_new_tokens=2048,
                        chat_template=None,
                        repetition_penalty=1.0,
                    )
                write(file, data)

    def balanced_case(self, stage, k, seed):
        # All logs are disposable SYNTHETIC inputs, including the formal flags.
        spec = json.loads(self.path.read_text())
        plan = synthetic_plan(MODEL_ID, "balanced")
        p, digest = synthetic_protocol(plan)
        write(self.root / "frozen.json", p)
        spec.update(plan=plan, protocol="frozen.json", protocol_id=digest)
        write(self.path, spec)
        base = self.root / "fake-1"
        conf = base / "run.json"
        data = json.loads(conf.read_text())
        data.update(
            protocol="2.2",
            protocol_id=digest,
            reference_model_id=MODEL_ID,
            k=k,
            stage=stage,
            seed=seed,
            repeat=stage == "R",
        )
        write(conf, data)
        log = base / "events.jsonl"
        events = [json.loads(line) for line in log.read_text().splitlines()]
        for e in events:
            e.update(k=k, stage=stage, seed=seed)
        lines(log, events)
        write(base / "execution.json", events[-1])
        rows = [
            dict(
                update(t, k),
                seed=seed,
                stage=stage,
                repeat=stage == "R",
                reuse=(t - 1) % 8 + 1 if stage == "R" else 1,
            )
            for t in range(1, 17)
        ]
        lines(base / "metrics.jsonl", rows)
        return base, data, rows

    def test_balanced_new_interior_seed(self):
        base, data, rows = self.balanced_case("I1", 4, 5)
        doc = convert(self.path)
        self.assertEqual(doc["schema"], "cascade-balanced-1")
        self.assertEqual(len(doc["missing_arms"]), 23)
        self.assertNotIn("I1-k4-s5", doc["missing_arms"])
        self.assertTrue(read(doc)["I1", 4, 5]["failed"])
        for obj, key in (
            (doc, "stage2_protocol"),
            (doc["runs"][0], "protocol_id"),
            (doc["runs"][0], "training_audit"),
            (doc["runs"][0], "execution"),
            (doc["runs"][0]["evals"][0], "kl_evidence"),
        ):
            old = obj.pop(key)
            with self.assertRaises(ValueError):
                read(doc)
            obj[key] = old
        for key in ("protocol_id", "reference_model_id"):
            write(base / "run.json", {f: v for f, v in data.items() if f != key})
            with self.assertRaises(ValueError):
                convert(self.path)
        write(base / "run.json", data)
        rows[0]["seed"] = 4
        lines(base / "metrics.jsonl", rows)
        with self.assertRaisesRegex(ValueError, "inconsistent seed"):
            convert(self.path)

    def test_balanced_r_reuse(self):
        base, _, rows = self.balanced_case("R", 8, 2)
        doc = convert(self.path)
        self.assertNotIn("R-k8-s2", doc["missing_arms"])
        self.assertTrue(read(doc)["R", 8, 2]["present"])
        rows[7]["reuse"] = 1
        lines(base / "metrics.jsonl", rows)
        with self.assertRaisesRegex(ValueError, "reuse"):
            convert(self.path)
        doc["runs"][0]["training_audit"]["observations"][7]["reuse"] = 1
        with self.assertRaisesRegex(ValueError, "training audit"):
            read(doc)

    def test_summary_joins(self):
        doc = convert(self.path)
        read(doc)
        row = doc["runs"][0]["training_audit"]["observations"][0]
        row["model_id"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "training audit"):
            read(doc)
        row["model_id"] = MODEL_ID
        for base in ("fake-0-0-", "fake-1-16-"):
            for kind in ("eval", "kl"):
                file = self.root / (base + kind) / "summary.json"
                data = json.loads(file.read_text())
                for change in (dict(formal=False), dict(step=32), dict(step=None)):
                    write(file, dict(data, **change))
                    with self.assertRaisesRegex(ValueError, "diagnostic"):
                        convert(self.path)
                write(file, data)
        for patch in (
            dict(formal=False),
            dict(token_sha256="wrong"),
            dict(token_sha256="e" * 64),
            dict(sources_sha256=dict(HOLDOUTS, math="e" * 64)),
        ):
            file = self.root / "fake-1-16-kl" / "summary.json"
            data = json.loads(file.read_text())
            write(file, dict(data, reference=dict(data["reference"], **patch)))
            with self.assertRaises(ValueError):
                convert(self.path)
            write(file, data)
        doc["runs"][0]["evals"][0]["kl_evidence"]["token_sha256"] = "1" * 64
        with self.assertRaisesRegex(ValueError, "hash drift"):
            read(doc)

    def test_scope(self):
        file = self.root / "fake-1-16-kl" / "summary.json"
        data = json.loads(file.read_text())
        for scope in ("diagnostic", "i1_savings", None):
            write(file, dict(data, scope=scope))
            with self.assertRaisesRegex(ValueError, "scope"):
                convert(self.path)
        data.update(scope="i1_savings", savings_sha256="e" * 64)
        del data["metrics"]["if"]
        write(file, data)
        self.assertEqual(convert(self.path)["schema"], "cascade-e0-partial-1")
        spec = json.loads(self.path.read_text())
        spec["plan"]["if_cadence"] = "sparse"
        write(self.path, spec)
        doc = convert(self.path)
        read(doc)
        doc["runs"][0]["evals"][0]["kl_evidence"]["scope"] = "dual"
        with self.assertRaisesRegex(ValueError, "scope"):
            read(doc)
