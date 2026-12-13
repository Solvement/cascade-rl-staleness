"""SYNTHETIC E0-style local files. No training modules or real prompt data."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from .e0 import convert, diagnostic, metrics
from .report import analyze

MODEL_ID = "3851b718c6e625e2c74c8010e5fd6d3a2368d38b69569da572248273f70c38fd"


def write(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def lines(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def update(t, k):
    lag = (t - 1) % k
    return dict(
        schema="cascade-train-v2.1",
        stage="I1",
        seed=1,
        k=k,
        model_id=MODEL_ID,
        repeat=False,
        beta=0,
        bias_corrected=False,
        step=t,
        reward_sum=32.0,
        reward_count=64,
        reward=0.5,
        active_tokens=99,
        grad_norm=0.25,
        finite=True,
        loss=-0.1235,
        dapo_loss=-0.123456,
        policy_lag=lag,
        generation_policy_step=t - 1 - lag,
        reuse=1,
        kl_sum=None,
    )


def checkpoint(folder, step, k):
    base = f"fake-{k}-{step}"
    adapter = f"/fake-k{k}/checkpoint-{step}" if step else None
    adapter_id = f"{k * 1000 + step:064x}" if step else None
    ev, kl = folder / (base + "-eval"), folder / (base + "-kl")
    summary = dict(
        schema="cascade-eval-v2.1",
        model_id=MODEL_ID,
        adapter_id=adapter_id,
        model="/SYNTHETIC",
        adapter=adapter,
        temperature=0,
        enable_thinking=False,
        max_new_tokens=2048,
        chat_template=None,
        metrics={},
    )
    rows = []
    for name, n, wins, digest in (
        ("ifeval", 541, 400 - step // 16 * k, "a"),
        ("math500", 500, 200 + step // 4, "b"),
    ):
        summary["metrics"][name] = dict(
            n=n, correct=wins, accuracy=wins / n, dataset_sha256=digest * 64
        )
        for i in range(n):
            row = dict(benchmark=name, id=str(i), correct=i < wins)
            if name == "ifeval":
                row.update(key=i, instruction_correct=[True, i < wins])
            rows.append(row)
    write(ev / "summary.json", summary)
    lines(ev / "traces.jsonl", reversed(rows) if step else rows)
    ref = dict(
        schema_version=3,
        model_id=MODEL_ID,
        model="/SYNTHETIC",
        num_prompts_per_domain=256,
        responses_per_prompt=4,
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        responses_sha256="c" * 64,
        holdouts={"math": "fake-math", "if": "fake-if"},
        enable_thinking=False,
    )
    m = dict(
        n_responses=1024,
        n_active_tokens=4096,
        forward_kl_nats_sum=step,
        forward_kl_nats_per_active_token=step / 4096,
        forward_kl_nats_per_response=step / 1024,
    )
    write(
        kl / "summary.json",
        dict(
            schema="cascade-kl-v2.1",
            adapter_id=adapter_id,
            estimator="exact",
            current_adapter=adapter,
            reference=ref,
            metrics={
                "math": m,
                "if": dict(
                    n_responses=1024,
                    n_active_tokens=2048,
                    forward_kl_nats_sum=2 * step,
                    forward_kl_nats_per_active_token=step / 1024,
                    forward_kl_nats_per_response=step / 512,
                ),
            },
        ),
    )
    return dict(step=step, evaluation=ev.name, kl=kl.name)


def execution(folder, k, status, stage="I1"):
    start = dict(
        schema="cascade-execution-v2.1",
        adapter_root=f"/fake-k{k}",
        steps=144,
        job_id=None,
        started_ns=1,
        resume=None,
        stage=stage,
        k=k,
        seed=1,
        model_id=MODEL_ID,
        data_sha256="d" * 64,
        status="incomplete",
    )
    rows = [start]
    if status != "incomplete":
        terminal = dict(start, status=status, ended_ns=2)
        if status != "complete":
            terminal["error_type"] = (
                "FloatingPointError" if status == "nonfinite" else "RuntimeError"
            )
        rows.append(terminal)
    lines(folder / "events.jsonl", rows)
    write(folder / "execution.json", rows[-1])


def make(folder, full=False):
    spec = dict(
        kind="SYNTHETIC",
        schema="cascade-e0-1",
        s1=checkpoint(folder, 0, 0),
        runs=[],
    )
    for k in (1, 8) if full else (1,):
        file = folder / f"fake-{k}" / "metrics.jsonl"
        write(
            file.parent / "run.json",
            dict(
                protocol="2.1",
                stage="I1",
                k=k,
                seed=1,
                beta=0,
                domain="math",
                repeat=False,
                full=False,
                batch=8,
                data_sha256="d" * 64,
                model_id=MODEL_ID,
                model_sha256={"config.json": "a" * 64, "model.safetensors": "b" * 64},
            ),
        )
        steps = range(16, 145, 16) if full else [16]
        execution(file.parent, k, "complete" if full else "crashed")
        for t in steps:
            write(
                file.parent / f"checkpoint-{t}" / "checkpoint.json",
                dict(
                    step=t,
                    adapter=f"/fake-k{k}/checkpoint-{t}",
                    model_id=MODEL_ID,
                    adapter_id=f"{k * 1000 + t:064x}",
                ),
            )
        lines(file, (update(i, k) for i in range(1, max(steps) + 1)))
        spec["runs"].append(
            dict(
                training=file.parent.name,
                evals=[checkpoint(folder, t, k) for t in steps],
            )
        )
    path = folder / "SYNTHETIC.json"
    write(path, spec)
    return path


class SyntheticE0(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(prefix="SYNTHETIC-E0-")
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def test_roundtrip_losses_and_units(self):
        path = make(self.folder, True)
        converted = self.folder / "SYNTHETIC-export.json"
        subprocess.check_call(
            [sys.executable, "-m", "analysis", "--e0", path, "--output", converted]
        )
        data = json.loads(converted.read_text())
        self.assertEqual(data["kind"], "SYNTHETIC")
        self.assertEqual(len(data["missing_arms"]), 12)
        self.assertEqual(data["cache_id"], "c" * 64)
        first = data["runs"][0]
        self.assertEqual(
            first["updates"][0], dict(step=1, reward_sum=32, responses=64, finite=True)
        )
        stats = first["training_audit"]["observations"][0]
        self.assertEqual((stats["loss"], stats["dapo_loss"]), (-0.1235, -0.123456))
        report = json.loads(
            subprocess.check_output(
                [sys.executable, "-m", "analysis", "--synthetic-input", converted]
            )
        )
        self.assertEqual(report["I1"]["completion"]["complete"], 2)
        point = report["runs"][0]["points"][1]
        self.assertAlmostEqual(point["loss"], 100 / 541)
        self.assertAlmostEqual(point["gain"], 0.8)
        self.assertAlmostEqual(point["kl"], 16 / 4096)
        self.assertAlmostEqual(point["kl_if"], 16 / 1024)
        self.assertEqual(point["transitions_from_s1"]["10"], 1)
        pair = report["I1"]["fixed"][0]["rows"][-1]
        self.assertAlmostEqual(pair["loss"], 6300 / 541)
        self.assertEqual(pair["transitions"]["10"], 63)
        self.assertEqual(report["H1"]["status"], "unavailable")

    def test_partial_diagnostics_never_promoted(self):
        path = make(self.folder)
        raw = self.folder / "fake-1" / "metrics.jsonl"
        lines(raw, [dict(step=1, reward=0.5, loss=-0.001, prompt="private", kl_sum=45)])
        audit = diagnostic(raw)
        self.assertEqual(audit["missing_fields"]["finite"], [1])
        self.assertNotIn("private", json.dumps(audit))
        self.assertNotIn("reward_sum", audit["observations"][0])
        (self.folder / "fake-1-16-kl" / "summary.json").unlink()
        res = subprocess.run(
            [sys.executable, "-m", "analysis", "--e0", path], capture_output=True
        )
        self.assertEqual(res.returncode, 1, res.stderr)
        out = json.loads(res.stdout)
        self.assertEqual(out["schema"], "cascade-e0-partial-1")
        self.assertEqual(out["runs"][0]["updates"], [{"step": 1}])
        self.assertNotIn("kl_sum", out["runs"][0]["evals"][0])
        self.assertIn("reward_count", str(out["issues"]))
        with self.assertRaises(ValueError):
            analyze(out)

    def test_declared_failure(self):
        path = make(self.folder)
        report = analyze(convert(path))
        self.assertEqual(report["I1"]["completion"]["failed"], ["I1-k1-s1"])
        self.assertEqual(report["runs"][0]["points"][-1]["step"], 16)

    def test_training_joins(self):
        path = make(self.folder)
        source = self.folder / "fake-1" / "metrics.jsonl"
        row = update(1, 1)
        for patch in (
            dict(stage="G0"),
            dict(seed=2),
            dict(model_id="3" * 64),
            dict(beta=0.05),
            dict(repeat=True),
            dict(bias_corrected=True),
            dict(k=8),
            dict(reward_count=128, reward_sum=64),
        ):
            lines(source, [dict(row, **patch)])
            with self.assertRaisesRegex(ValueError, "inconsistent"):
                convert(path)
        lines(source, [dict(row, finite=False)])
        failed = analyze(convert(path))["runs"][0]
        self.assertIn("nonfinite", str(failed["errors"]))
        config = source.parent / "run.json"
        mismatch = json.loads(config.read_text())
        mismatch["model_sha256"]["config.json"] = "0" * 64
        write(config, mismatch)
        with self.assertRaisesRegex(ValueError, "model ID mismatch"):
            convert(path)
        config.unlink()
        self.assertIn("training metadata", str(convert(path)["issues"]))

    def test_i2_does_not_import_penalty_as_predictor(self):
        path = make(self.folder, True)
        spec = json.loads(path.read_text())
        i2 = spec["runs"][-1]
        for entry in i2["evals"]:
            del entry["kl"]
        write(path, spec)
        folder = self.folder / i2["training"]
        config = folder / "run.json"
        execution(folder, 8, "complete", "I2")
        write(config, dict(json.loads(config.read_text()), stage="I2", beta=0.05))
        lines(
            folder / "metrics.jsonl",
            (
                dict(
                    update(t, 8),
                    stage="I2",
                    beta=0.05,
                    bias_corrected=True,
                    kl_sum=123.0,
                )
                for t in range(1, 145)
            ),
        )
        out = convert(path)
        self.assertTrue(out["runs"][-1]["bias_corrected"])
        self.assertNotIn("kl_sum", out["runs"][-1]["evals"][0])
        self.assertEqual(analyze(out)["I2"]["completion"]["complete"], 1)

    def test_metrics_integrity(self):
        source = self.folder / "SYNTHETIC.jsonl"
        row = update(1, 8)
        lines(source, [row, row])
        self.assertEqual(metrics(source, 8)["duplicates"], 1)
        lines(source, [row, dict(row, loss=1)])
        with self.assertRaisesRegex(ValueError, "conflicting duplicate"):
            metrics(source)
        for patch in (
            dict(reward_count=0),
            dict(reward_sum=32.1),
            dict(reward=0.1),
            dict(grad_norm=float("nan")),
            dict(loss=True),
            dict(finite=1),
            dict(policy_lag=7),
            dict(reuse=2),
            dict(step=0),
        ):
            lines(source, [dict(row, **patch)])
            with self.assertRaises(ValueError):
                metrics(source, 8)

    def test_execution_and_checkpoint_bindings(self):
        path = make(self.folder)
        run = self.folder / "fake-1"
        for status in ("nonfinite", "incomplete", "crashed"):
            execution(run, 1, status)
            out = convert(path)
            self.assertEqual(out["runs"][0]["status"], status)
            self.assertTrue(analyze(out)["runs"][0]["failed"])
        spec = json.loads(path.read_text())
        spec["runs"][0]["status"] = "complete"
        write(path, spec)
        with self.assertRaisesRegex(ValueError, "contradicts"):
            convert(path)
        del spec["runs"][0]["status"]
        write(path, spec)
        rec = run / "checkpoint-16" / "checkpoint.json"
        old = json.loads(rec.read_text())
        for change in (
            dict(step=32),
            dict(adapter="/other/checkpoint-16"),
            dict(model_id="2" * 64),
            dict(adapter_id="3" * 64),
        ):
            write(rec, dict(old, **change))
            with self.assertRaisesRegex(ValueError, "checkpoint mapping|adapter ID"):
                convert(path)
        rec.unlink()
        self.assertIn("checkpoint evidence", str(convert(path)["issues"]))
        write(rec, old)
        end = run / "execution.json"
        write(end, dict(json.loads(end.read_text()), status="complete"))
        with self.assertRaisesRegex(ValueError, "last event"):
            convert(path)
        end.unlink()
        self.assertIn("execution evidence", str(convert(path)["issues"]))

    def test_bad_evaluation_or_kl_join(self):
        path = make(self.folder)
        ev = self.folder / "fake-1-16-eval" / "summary.json"
        kl = self.folder / "fake-1-16-kl" / "summary.json"
        for file, keys, value in (
            (ev, ["adapter"], "/fake-k8/checkpoint-16"),
            (ev, ["model_id"], "0" * 64),
            (ev, ["adapter_id"], "1" * 64),
            (kl, ["reference", "schema_version"], 2),
            (ev, ["metrics", "ifeval", "accuracy"], 100 * 399 / 541),
            (ev, ["metrics", "math500", "dataset_sha256"], "e" * 64),
            (kl, ["current_adapter"], None),
            (kl, ["estimator"], "sampled"),
            (kl, ["reference", "responses_sha256"], "d" * 64),
            (kl, ["metrics", "math", "forward_kl_nats_per_active_token"], 16 / 1024),
            (kl, ["metrics", "math", "n_responses"], 256),
        ):
            old = json.loads(file.read_text())
            dest = old
            for key in keys[:-1]:
                dest = dest[key]
            original = dest[keys[-1]]
            dest[keys[-1]] = value
            write(file, old)
            with self.assertRaises(ValueError, msg=keys):
                convert(path)
            dest[keys[-1]] = original
            write(file, old)

    def test_trace_id_pairing(self):
        path = make(self.folder)
        file = self.folder / "fake-1-16-eval" / "traces.jsonl"
        rows = list(map(json.loads, file.read_text().splitlines()))
        for patch in (
            dict(id="0", key=0),
            dict(key=900),
            dict(key=900, id="900"),
            dict(correct=1),
            dict(instruction_correct=[False]),
            dict(instruction_ids=["only-one"]),
            dict(response="scratch</think> answer", answer="scratch"),
        ):
            altered = rows[:]
            altered[-2] = dict(rows[-2], **patch)
            lines(file, altered)
            with self.assertRaises(ValueError):
                convert(path)
        lines(file, rows[:-1])
        self.assertIn("prompt records missing", str(convert(path)["issues"]))
