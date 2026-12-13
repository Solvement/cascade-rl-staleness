"""SYNTHETIC attacks on the EXPERIMENT reader. Never persist reports."""

import json
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from .e0 import convert
from . import synthetic_evidence as sim
from .formal import HOLDOUTS, SOURCE_ID
from .records import read
from .s1 import S1Files
from .synthetic import synthetic_plan, synthetic_protocol
from .test_e0 import make, write, MODEL_ID, lines, update
from .test_protocol import digest as protocol_digest
from .verify_s1 import base_fingerprint


def bind_downstream(root, source_id):
    """Carry the temporary producer binding into simulated training, eval and KL files."""
    for path in [root / "fake-1" / "run.json", *root.glob("fake-*/summary.json")]:
        data = json.loads(path.read_bytes())
        if "reference" in data:
            sim.kl(path.parent, data, source_id)
        elif "metrics" in data:
            sim.evaluation(path.parent, data, source_id, full=data["step"] == 0)
        else:
            data["s1_source_id"] = source_id
        write(path, data)
    sim.archive_protocol(root, source_id)


def add_secondary(directory, summary):
    """SYNTHETIC full-panel extension for the two-benchmark CPU checkpoints."""
    sim.evaluation(directory, summary, summary["s1_source_id"], full=True)


def synthetic_source(files, merge, job="900001"):
    """Disposable CPU files for exercising the formal boundary in isolation."""
    base = files.run
    root = str(base.resolve())
    cp = base / "checkpoint-96"
    identity = dict(
        stage="S1",
        k=1,
        seed=100,
        model_id=SOURCE_ID,
        data_sha256="514ba66be50175e3e63adfea2004ff1955628c3d3df4fe6f60dd6f71b42ecb02",
    )
    write(
        base / "run.json",
        dict(
            identity,
            domain="if",
            batch=8,
            microbatch=2,
            model_sha256=base_fingerprint(),
            full=False,
            repeat=False,
            beta=0.0,
            learning_rate=1e-5,
            length=2048,
            warmup_steps=10,
        ),
    )
    write(
        base / "execution.json",
        dict(
            identity,
            schema="cascade-execution-v2.1",
            job_id=job,
            adapter_root=root,
            status="complete",
            steps=96,
            started_ns=1_797_080_520_000_000_000,
            ended_ns=1_797_080_550_000_000_000,
            resume=None,
        ),
    )
    done = json.loads((base / "execution.json").read_bytes())
    initial = dict(done, status="incomplete")
    del initial["ended_ns"]
    lines(base / "events.jsonl", [initial, done])
    write(cp / "adapter_config.json", {"r": 64})
    (cp / "adapter_model.safetensors").write_bytes(b"SYNTHETIC bytes only")

    def checksum(path):
        return sha256(path.read_bytes()).hexdigest()

    adapter = {f.name: checksum(f) for f in cp.glob("adapter*")}
    adapter_id = protocol_digest(adapter)
    write(
        cp / "checkpoint.json",
        dict(
            step=96,
            model_id=SOURCE_ID,
            adapter_id=adapter_id,
            adapter=str(cp.resolve()),
        ),
    )
    write(cp / "trainer_state.json", dict(global_step=96, max_steps=96, save_steps=8))
    for filename in (
        "scheduler.pt",
        "optimizer.pt",
        "rng_state.pth",
        "cascade_rollout.pt",
    ):
        (cp / filename).write_bytes(b"SYNTHETIC")
    files.sacct.write_bytes(
        (
            f"{job}|15404150966017281024|COMPLETED|0:0|2026-12-12T13:00:00|2026-12-12T14:00:00\n"
            f"{job}.batch||COMPLETED|0:0|2026-12-12T13:01:00|2026-12-12T14:00:00\n"
        ).encode()
    )
    files.log.parent.mkdir(exist_ok=True)
    files.log.write_bytes(
        (
            f"Job {job} {base.name} node=test restarts=0 SYNTHETIC\n"
            "Closed 2 vLLM V0 pools with zero outstanding blocks\n"
        ).encode()
    )
    source = dict(
        schema="cascade-s1-source-v1",
        run_name=base.name,
        job_id=job,
        step=96,
        base_id=SOURCE_ID,
        model_id=MODEL_ID,
        adapter_id=adapter_id,
        checkpoint_sha256=protocol_digest({p.name: checksum(p) for p in cp.iterdir()}),
        run_sha256=checksum(base / "run.json"),
        execution_sha256=checksum(base / "execution.json"),
        sacct_sha256=checksum(files.sacct),
        log_sha256=checksum(files.log),
        job=dict(job_id=job, state="COMPLETED", exit_code="0:0"),
        batch=dict(job_id=job + ".batch", state="COMPLETED", exit_code="0:0"),
    )
    freeze = protocol_digest(source)
    files.expected.write_text(freeze + "\n", encoding="ascii")
    return dict(
        merge,
        diagnostic_only=False,
        s1_source=source,
        s1_source_id=freeze,
        adapter_sha256=adapter["adapter_model.safetensors"],
    )


class SyntheticFormal(unittest.TestCase):
    def setUp(self):
        self.enterContext(sim.synthetic_roster())
        tmp = TemporaryDirectory(prefix="SYNTHETIC-contract-")
        self.addCleanup(tmp.cleanup)
        root = self.root = Path(tmp.name) / "candidate"
        root.mkdir()
        run = root / "runs" / "test-stage1"
        self.files = S1Files(
            root.parent / "trusted.txt",
            run,
            run / "s1-terminal.sacct",
            root / "logs" / "900001.out",
            root,
            archive=True,  # Pre-e401 synthetic producer, never evidence of continuity.
        )
        path = self.path = make(root)
        spec = json.loads(path.read_text())
        spec.update(
            kind="EXPERIMENT",
            plan=synthetic_plan(MODEL_ID),
            merge="merge.json",
            protocol="frozen.json",
        )
        spec["plan"]["p1_step48_means_pp"]["1"] = 6.4
        p, _ = synthetic_protocol(spec["plan"])
        for field in (
            "kind",
            "design",
            "i1_counts",
            "i1_seeds",
            "i1_seeds_per_k",
            "r_count",
            "if_cadence",
        ):
            del p[field]
        write(root / "frozen.json", p)
        write(path, spec)
        write(
            root / "merge.json",
            synthetic_source(
                self.files,
                dict(
                    model_id=MODEL_ID,
                    source_id=SOURCE_ID,
                    merged_to_reload_max_abs=0,
                    repeat_max_abs=0,
                    premerge_to_reload_mean_abs=0.001,
                    premerge_to_reload_max_abs=0.003,
                ),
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
        bind_downstream(root, self.files.expected.read_text().strip())

    def balanced_case(self, stage, k, seed, *, formal=False):
        # All logs are disposable SYNTHETIC inputs, including the formal flags.
        spec = json.loads(self.path.read_text())
        plan = synthetic_plan(MODEL_ID, "balanced")
        p, digest = synthetic_protocol(plan)
        if formal:
            # Disposable negative tests mimic the producer's unmarked formal file.
            del p["kind"]
            p["s1_source_id"] = self.files.expected.read_text().strip()
            path = self.root / "fake-1-16-eval" / "summary.json"
            write(path, dict(json.loads(path.read_bytes()), stage=stage))
            digest = protocol_digest(p)
        else:
            spec["kind"] = "SYNTHETIC"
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
            beta=0.05 if stage == "I2" else 0,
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
                beta=data["beta"],
                bias_corrected=stage == "I2",
                repeat=stage == "R",
                reuse=(t - 1) % 8 + 1 if stage == "R" else 1,
            )
            for t in range(1, 17)
        ]
        lines(base / "metrics.jsonl", rows)
        return base, data, rows

    def test_balanced_new_interior_seed(self):
        base, data, rows = self.balanced_case("I1", 4, 5, formal=True)
        doc = convert(self.path, s1_files=self.files)
        self.assertEqual(doc["schema"], "cascade-balanced-1")
        self.assertEqual(len(doc["missing_arms"]), 23)
        self.assertNotIn("I1-k4-s5", doc["missing_arms"])
        self.assertTrue(read(doc, s1_files=self.files)["I1", 4, 5]["failed"])
        for obj, key in (
            (doc, "stage2_protocol"),
            (doc["runs"][0], "protocol_id"),
            (doc["runs"][0], "training_audit"),
            (doc["runs"][0], "execution"),
            (doc["runs"][0]["evals"][0], "kl_evidence"),
        ):
            old = obj.pop(key)
            with self.assertRaises(ValueError):
                read(doc, s1_files=self.files)
            obj[key] = old
        for key in ("protocol_id", "reference_model_id"):
            write(base / "run.json", {f: v for f, v in data.items() if f != key})
            with self.assertRaises(ValueError):
                convert(self.path, s1_files=self.files)
        write(base / "run.json", data)
        rows[0]["seed"] = 4
        lines(base / "metrics.jsonl", rows)
        with self.assertRaisesRegex(ValueError, "inconsistent seed"):
            convert(self.path, s1_files=self.files)

    def test_balanced_r_reuse(self):
        base, _, rows = self.balanced_case("R", 8, 2, formal=True)
        doc = convert(self.path, s1_files=self.files)
        self.assertNotIn("R-k8-s2", doc["missing_arms"])
        self.assertTrue(read(doc, s1_files=self.files)["R", 8, 2]["present"])
        rows[7]["reuse"] = 1
        lines(base / "metrics.jsonl", rows)
        with self.assertRaisesRegex(ValueError, "reuse"):
            convert(self.path, s1_files=self.files)
        doc["runs"][0]["training_audit"]["observations"][7]["reuse"] = 1
        with self.assertRaisesRegex(ValueError, "training audit"):
            read(doc, s1_files=self.files)

    def test_protocol_kind_rehash_and_first_attempt(self):
        base, config, _ = self.balanced_case("I1", 2, 4)
        spec = json.loads(self.path.read_bytes())
        freeze = self.root / "frozen.json"
        p = json.loads(freeze.read_bytes())
        doc = convert(self.path, s1_files=self.files)
        self.assertEqual(doc["stage2_protocol"], p)
        with self.assertRaisesRegex(ValueError, "protocol kind"):
            read(dict(doc, kind="EXPERIMENT"))
        write(self.path, dict(spec, kind="EXPERIMENT"))
        with self.assertRaisesRegex(ValueError, "protocol kind"):
            convert(self.path, s1_files=self.files)
        exported = self.root / "SYNTHETIC-forged.json"
        write(exported, dict(doc, kind="EXPERIMENT"))
        for flag, path in (("--e0", self.path), ("--experiment-input", exported)):
            result = subprocess.run(
                [sys.executable, "-m", "analysis", flag, path], capture_output=True
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn(b"protocol kind", result.stderr)
            self.assertFalse(result.stdout)

        def rebind(new):
            digest = protocol_digest(new)
            write(freeze, new)
            write(self.path, dict(spec, protocol_id=digest))
            write(base / "run.json", dict(config, protocol_id=digest))

        for key in ("design", "i1_seeds", "i1_seeds_per_k", "r_count", "frozen_at_ns"):
            rebind({f: v for f, v in p.items() if f != key})
            with self.assertRaisesRegex(ValueError, "balanced producer"):
                convert(self.path, s1_files=self.files)
        rebind(dict(p, i1_seeds_per_k=3))
        with self.assertRaisesRegex(ValueError, "balanced producer"):
            convert(self.path, s1_files=self.files)
        # A later resume cannot hide that the first attempt predates the freeze.
        spec["plan"]["frozen_at_ns"] = 3
        rebind(dict(p, frozen_at_ns=3))
        log = base / "events.jsonl"
        events = [json.loads(line) for line in log.read_text().splitlines()]
        resume = [
            dict(event, started_ns=4, resume="/fake-k1/checkpoint-16")
            for event in events
        ]
        resume[-1]["ended_ns"] = 5
        lines(log, events + resume)
        write(base / "execution.json", resume[-1])
        with self.assertRaisesRegex(ValueError, "first attempt"):
            convert(self.path, s1_files=self.files)

    def test_unmarked_22_freeze_stays_archived(self):
        base, config, _ = self.balanced_case("I1", 1, 1, formal=True)
        spec = json.loads(self.path.read_bytes())
        plan = spec["plan"]
        plan.update(design="standard", i1_counts=[5, 3, 3, 5])
        del plan["i1_seeds"], plan["r_count"]
        freeze = self.root / "frozen.json"
        p = json.loads(freeze.read_bytes())
        for field in (
            "design",
            "i1_seeds",
            "i1_seeds_per_k",
            "i1_counts",
            "i2_count",
            "r_count",
            "if_cadence",
            "frozen_at_ns",
        ):
            del p[field]
        for marked in (False, True):
            if marked:
                p["i1_seeds_per_k"] = 5
            digest = protocol_digest(p)
            write(self.path, dict(spec, protocol_id=digest))
            write(base / "run.json", dict(config, protocol_id=digest))
            write(freeze, p)
            if marked:
                with self.assertRaisesRegex(ValueError, "archived schedule"):
                    convert(self.path, s1_files=self.files)
            else:
                out = convert(self.path, s1_files=self.files)
                self.assertEqual(out["schema"], "cascade-v2.2-1")
                self.assertEqual(len(out["missing_arms"]), 17)
                self.assertNotIn(("I1", 2, 4), read(out, s1_files=self.files))

    def test_summary_joins(self):
        doc = convert(self.path, s1_files=self.files)
        read(doc, s1_files=self.files)
        row = doc["runs"][0]["training_audit"]["observations"][0]
        row["model_id"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "training audit"):
            read(doc, s1_files=self.files)
        row["model_id"] = MODEL_ID
        for base in ("fake-0-0-", "fake-1-16-"):
            for kind in ("eval", "kl"):
                file = self.root / (base + kind) / "summary.json"
                data = json.loads(file.read_text())
                for change in (dict(formal=False), dict(step=32), dict(step=None)):
                    write(file, dict(data, **change))
                    with self.assertRaisesRegex(ValueError, "diagnostic"):
                        convert(self.path, s1_files=self.files)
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
                convert(self.path, s1_files=self.files)
            write(file, data)
        doc["runs"][0]["evals"][0]["kl_evidence"]["token_sha256"] = "1" * 64
        with self.assertRaisesRegex(ValueError, "hash drift"):
            read(doc, s1_files=self.files)

    def test_scope(self):
        file = self.root / "fake-1-16-kl" / "summary.json"
        data = json.loads(file.read_text())
        for scope in ("diagnostic", "i1_savings", None):
            write(file, dict(data, scope=scope))
            with self.assertRaisesRegex(ValueError, "scope"):
                convert(self.path, s1_files=self.files)
        data.update(scope="i1_savings", savings_sha256="e" * 64)
        del data["metrics"]["if"]
        write(file, data)
        self.assertEqual(
            convert(self.path, s1_files=self.files)["schema"], "cascade-e0-partial-1"
        )
        spec = json.loads(self.path.read_text())
        spec["plan"]["if_cadence"] = "sparse"
        write(self.path, spec)
        (file.parent / "traces.jsonl").write_bytes(sim.trace("math", 16))
        doc = convert(self.path, s1_files=self.files)
        read(doc, s1_files=self.files)
        doc["runs"][0]["evals"][0]["kl_evidence"]["scope"] = "dual"
        with self.assertRaisesRegex(ValueError, "scope"):
            read(doc, s1_files=self.files)
