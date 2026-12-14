"""SYNTHETIC integrations through the unchanged primary verifier and companion CLI."""

import io
import json
import shutil
import tarfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from pilot06_analysis.common import file_hash, read, digest, canonical
from pilot06_analysis.report import analyze
from pilot06_analysis.synthetic import fixture, start, arm, put

from .__main__ import main
from .report import build, new_source, OLD_PLAN, OLD_SOURCE, optional_prefix, replay


class Export(unittest.TestCase):
    def setUp(self):
        workspace = TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(workspace.cleanup)
        self.work = Path(workspace.name)
        self.root = self.work / "SYNTHETIC"
        self.primary = self.work / "study.json"

    def start(self, pairs=2, sparse=True, gain=28):
        self.plan = fixture(self.root, pairs, sparse=sparse)
        self.ms = start(self.root, self.plan, gain)

    def arm(self, k, s):
        arm(self.root, self.plan, *self.ms, k, s)

    def verified(self):
        a = analyze(self.root, synthetic=True)
        put(self.primary, a)
        return a

    def cli(self, *extra, code=2, synthetic=True):
        argv = ["--root", str(self.root), "--main", str(self.primary), *map(str, extra)]
        if synthetic:
            argv.append("--synthetic")
        log, err = io.StringIO(), io.StringIO()
        with redirect_stdout(log), redirect_stderr(err):
            self.assertEqual(main(argv), code)
        for sensitive in (
            "SYNTHETIC-I1-",
            "SYNTHETIC-S1",
            self.work.name,
            '"instruction_ids"',
            '"id"',
            '"if_ids"',
            '"answer"',
            '"prompt"',
            '"if_difference_by_prompt"',
            '"attempt_id"',
            '"cost_usd"',
        ):
            self.assertNotIn(sensitive, log.getvalue() + err.getvalue())
        return json.loads(log.getvalue()) if log.getvalue() else None

    def test_full_three_seeds(self):
        self.start(3, False)
        for s in (1, 2, 3):
            for k in (4, 1):
                self.arm(k, s)
        self.assertEqual(self.verified()["status"], "complete")
        out = self.cli(code=0)
        self.assertEqual((out["schedule"], out["kind"]), ("full", "SYNTHETIC"))
        self.assertEqual(out["eval_steps"], list(range(0, 145, 16)))
        self.assertEqual(len(out["logged_cross_seed_overlap"]), 8)
        self.assertTrue(
            all(r["intersection"] == 1152 for r in out["logged_cross_seed_overlap"])
        )
        for seed, pair in enumerate(out["pairs"], 1):
            self.assertEqual(pair["seed"], seed)
            v = pair["contrast"]
            self.assertEqual(v["if_loss_k4_minus_k1"]["count"], 2 * seed)
            self.assertEqual(v["if_k1_to_k4"][0]["counts"]["10"], 2 * seed)
            self.assertEqual(
                v["if_k1_to_k4"][2]["if_loss_k4_minus_k1"]["pp"], 200 * seed / 29
            )
            self.assertEqual(v["math_gain_k4_minus_k1"]["pp"], 0.6)
            for k in (4, 1):
                a = out["arms"][f"I1-k{k}-s{seed}"]
                self.assertEqual(len(a["checkpoints"]), 9)
                self.assertEqual(len(a["training"]["intervals"]), 18)
                self.assertEqual(len(a["training"]["by_lag"]), k)
                self.assertIsNone(
                    a["training"]["overall"]["token_counts"]["clip"]["fraction"]
                )
                self.assertEqual(a["endpoint"]["math_gain"]["count"], 10 + k + seed)

    def test_sparse_file_exclusive_and_conflicting_report(self):
        self.start()
        for s in (1, 2):
            for k in (4, 1):
                self.arm(k, s)
        original = self.verified()
        target = self.work / "aggregate.json"
        self.cli("--output", target, code=0)
        out = read(target)
        self.assertEqual(out["status"], "complete")
        self.assertEqual(out["schedule"], "sparse")
        unchanged = self.cli("--light-main", self.primary, code=0)
        self.assertEqual(unchanged.pop("light_diagnostic")["status"], "rejected")
        self.assertEqual(unchanged, out)
        k4 = out["arms"]["I1-k4-s1"]
        self.assertEqual(set(k4["checkpoints"]), {"016", "144"})
        self.assertEqual(
            k4["endpoint"]["groups"]["010"]["loss"],
            dict(n=29, count=12, fraction=12 / 29),
        )
        self.assertEqual(k4["endpoint"]["groups"]["110"]["retention"]["count"], 371)
        kl = k4["checkpoints"]["016"]["kl"]
        for domain, n in (("if", 8192), ("math", 4096)):
            self.assertEqual(kl[domain]["n_active_tokens"], n)
            self.assertEqual(kl[domain]["forward_kl_nats_per_active_token"], 16 / n)
        self.assertIsNone(out["base"]["kl"])
        self.cli("--output", target)
        self.assertEqual(read(target), out)
        self.assertEqual(self.cli(synthetic=False)["status"], "rejected")
        pairs = original["effects"]["pairs"]
        pairs[0]["if_loss_k4_minus_k1"]["count"] = -2
        put(self.primary, original)
        self.assertEqual(self.cli()["status"], "rejected")
        pairs[0]["if_loss_k4_minus_k1"]["count"] = 2
        pairs[0]["arms"]["4"] = pairs[1]["arms"]["4"]
        put(self.primary, original)
        self.assertEqual(self.cli()["status"], "rejected")

    def test_half_pair_then_missing_and_mixed_protocol(self):
        self.start()
        self.arm(4, 1)
        self.verified()
        out = self.cli()
        self.assertEqual(out["status"], "diagnostic")
        self.assertEqual(out["pairs"][0]["reason"], "half_pair")
        self.assertIsNone(out["pairs"][0]["contrast"])
        self.assertTrue(out["arms"]["I1-k4-s1"]["diagnostic_only"])
        self.assertIsNone(out["logged_cross_seed_overlap"][1]["intersection"])
        self.assertEqual(out["arms"]["I1-k1-s1"]["reason"], "not_started_in_export")
        self.assertIsNone(out["arms"]["I1-k1-s1"]["endpoint"])
        self.arm(1, 1)
        self.verified()
        out = self.cli()
        self.assertEqual(out["pairs"][0]["basis"], "partial_effects")
        summary = self.root / "eval/I1-k1-s1/144/summary.json"
        put(summary, dict(read(summary), protocol_id="wrong"))
        self.assertEqual(self.cli()["status"], "rejected")
        self.verified()
        out = self.cli()
        self.assertIsNone(out["pairs"][0]["contrast"])
        self.assertIsNone(out["arms"]["I1-k1-s1"]["checkpoints"]["144"])
        self.assertEqual(
            out["arms"]["I1-k1-s1"]["reason"], "missing_or_unverified_panel"
        )
        summary.unlink()
        self.verified()
        self.assertIsNone(self.cli()["arms"]["I1-k1-s1"]["endpoint"])

    def test_failed_gate(self):
        self.start(gain=27)
        self.verified()
        out = self.cli()
        self.assertFalse(out["gate_passed"])
        self.assertEqual(out["primary_status"], "gate_failed")
        self.assertEqual(out["arms"]["I1-k4-s1"]["reason"], "gate_failed")
        self.assertTrue(all(p["contrast"] is None for p in out["pairs"]))

    def test_failure_suppresses_and_requires_independent_prefix(self):
        self.start()
        self.arm(4, 1)
        self.arm(1, 1)
        before = self.verified()
        self.assertEqual(before["completed_pairs"], [1])
        prior = self.work / "prefix.json"
        put(prior, before)
        # Model the independent full stream with fixture-only symbolic weight bytes.
        payload = {
            p.relative_to(self.root).as_posix(): p.read_bytes()
            for p in self.root.rglob("*")
            if p.is_file()
        }
        payload["merged/SYNTHETIC"] = canonical("SYNTHETIC merged")
        for name, steps in (("S1", 96), ("I1-k1-s1", 144), ("I1-k4-s1", 144)):
            for t in range(8, steps + 1, 8):
                prefix = f"runs/{name}/checkpoint-{t}/"
                payload[prefix + "checkpoint.json"] = canonical([name, t])
                for filename in ("adapter_model.safetensors", "adapter_config.json"):
                    payload[prefix + filename] = canonical([name, t, filename])
        index = self.work / "SYNTHETIC-prefix.tar.gz"

        def pack():
            with tarfile.open(index, "w:gz", compresslevel=1) as stream:
                for name, data in payload.items():
                    item = tarfile.TarInfo(name)
                    item.size = len(data)
                    stream.addfile(item, io.BytesIO(data))

        pack()
        anchor = file_hash(index)
        self.arm(4, 2)
        term = self.root / "runs/I1-k4-s2/terminal.json"
        put(term, dict(read(term), returncode=1, status="algorithm_outcome"))
        current = self.verified()
        self.assertEqual(current["completed_pairs"], [])
        self.assertNotIn("effects", current)
        self.assertNotIn("partial_effects", current)
        out = self.cli()
        self.assertEqual(
            out["arms"]["I1-k4-s2"]["reason"], "reported_algorithm_outcome"
        )
        self.assertIsNone(out["pairs"][0]["contrast"])

        def restore(key):
            return build(
                self.root,
                self.primary,
                synthetic=True,
                prefix_main=prior,
                prefix_archive=index,
                prefix_sha256=key,
            )

        recovered = restore(anchor)
        self.assertEqual(recovered["status"], "diagnostic")
        self.assertEqual(recovered["primary_status"], "diagnostic")
        self.assertEqual(
            recovered["pairs"][0]["contrast"]["if_loss_k4_minus_k1"]["count"], 2
        )
        self.assertTrue(recovered["pairs"][0]["diagnostic_only"])
        self.assertIsNone(recovered["pairs"][1]["contrast"])
        self.assertEqual(
            recovered["arms"]["I1-k4-s2"]["reason"], "reported_algorithm_outcome"
        )
        self.assertEqual(current, read(self.primary))
        no_prior = self.cli("--prefix-archive", index, "--prefix-sha256", anchor)
        self.assertEqual(
            no_prior["pairs"][0]["contrast"], recovered["pairs"][0]["contrast"]
        )
        self.assertEqual(no_prior["pairs"][0]["basis"], "reconstructed_frozen_effects")

        def refused(key):
            report = restore(key)
            self.assertEqual(report["prefix_check"]["status"], "rejected")
            self.assertNotIn("light_diagnostic", report)
            self.assertEqual(report["arms"], out["arms"])
            self.assertEqual(report["pairs"], out["pairs"])

        before["partial_effects"]["pairs"][0]["if_difference_by_prompt"][0] = 1
        put(prior, before)
        refused(anchor)
        before["partial_effects"]["pairs"][0]["if_difference_by_prompt"][0] = 0
        put(prior, before)
        original = payload["protocol.json"]
        payload["protocol.json"] = b"{}"
        pack()
        refused(file_hash(index))
        payload["protocol.json"] = original
        payload["runs/I1-k1-s1/checkpoint-144/adapter_model.safetensors"] = (
            b"SYNTHETIC-altered"
        )
        pack()
        refused(file_hash(index))
        del payload["runs/I1-k1-s1/checkpoint-144/adapter_model.safetensors"]
        pack()
        for key in (anchor, file_hash(index)):
            refused(key)

    def test_light_snapshot_is_separate_and_requires_prior_replay(self):
        self.start()
        self.arm(4, 1)
        self.arm(1, 1)
        before = self.verified()
        prior = self.work / "before.json"
        put(prior, before)
        earlier = shutil.copytree(self.root, self.work / "SYNTHETIC-received")
        index = self.work / "SYNTHETIC-light.tar.gz"

        def pack():
            with tarfile.open(index, "w:gz", compresslevel=1) as stream:
                for p in earlier.rglob("*"):
                    if p.is_file():
                        stream.add(
                            p,
                            arcname=p.relative_to(earlier).as_posix(),
                            recursive=False,
                        )
            return file_hash(index)

        anchor = pack()
        self.arm(4, 2)
        term = self.root / "runs/I1-k4-s2/terminal.json"
        put(term, dict(read(term), returncode=1, status="algorithm_outcome"))
        current = self.verified()
        self.assertEqual(current["completed_pairs"], [])
        self.assertNotIn("partial_effects", current)
        base = self.cli()
        args = (
            "--light-root",
            earlier,
            "--light-main",
            prior,
            "--light-archive",
            index,
            "--light-sha256",
            anchor,
        )
        report = self.cli(*args)
        diagnostic = report.pop("light_diagnostic")
        self.assertEqual(report, base)
        self.assertIsNone(report["pairs"][0]["contrast"])
        self.assertEqual(
            report["arms"]["I1-k4-s2"]["reason"], "reported_algorithm_outcome"
        )
        self.assertTrue(diagnostic["diagnostic_only"])
        self.assertFalse(diagnostic["actual_weights_verified"])
        self.assertEqual(diagnostic["reason"], "light_snapshot_no_weight_bytes")
        self.assertEqual([p["seed"] for p in diagnostic["pairs"]], [1])
        self.assertEqual(
            diagnostic["pairs"][0]["contrast"]["if_loss_k4_minus_k1"]["count"], 2
        )
        self.assertEqual(current, read(self.primary))
        self.assertEqual(before, read(prior))

        # A light archive can never satisfy the full recovery option. No fallback.
        for extra in ((), args):
            result = self.cli(
                "--prefix-archive", index, "--prefix-sha256", anchor, *extra
            )
            self.assertEqual(result.pop("prefix_check")["status"], "rejected")
            self.assertEqual(result, base)
        supplied = replay(self.root, self.primary, True)

        def refused(key, previous=prior):
            evidence = {}
            self.assertEqual(
                optional_prefix(
                    self.root,
                    supplied,
                    None,
                    (None,) * 3,
                    (earlier, previous, index, key),
                    evidence,
                ),
                (None, None),
            )
            denial = evidence["light_diagnostic"]
            self.assertEqual(denial["status"], "rejected")
            self.assertTrue(denial["reason"])
            self.assertNotIn("pairs", denial)

        refused(None)
        refused("0" * 64)
        refused(anchor, None)
        put(prior, dict(before, protocol_id="other"))
        refused(anchor)
        put(prior, before)
        trace = earlier / "eval/I1-k4-s1/144/traces.jsonl"
        original = trace.read_bytes()
        trace.unlink()
        refused(anchor)
        trace.write_bytes(original)
        # A new valid transfer digest alone cannot make these inconsistent panels valid.
        for folder, field, value in (
            ("I1-k4-s1/144", "k", 1),
            ("I1-k1-s1/144", "step", 16),
            ("I1-k4-s1/144", "seed", 2),
            ("S1/000", "s1_source_id", "other"),
            ("base/000", "ifeval_protocol_id", "other"),
        ):
            with self.subTest(folder=folder, field=field):
                path = earlier / "eval" / folder / "summary.json"
                old = path.read_bytes()
                put(path, dict(read(path), **{field: value}))
                refused(pack())
                path.write_bytes(old)
        # Equal scores and a valid, internally consistent replay are insufficient.
        # Re-encode the earlier endpoint and refresh the SYNTHETIC checksums only.
        trace.write_bytes(b" " + original)
        summary = trace.with_name("summary.json")
        row = read(summary)
        row["traces_sha256"] = row["ifeval_replay"]["traces_sha256"] = file_hash(trace)
        put(summary, row)
        terminal = trace.with_name("terminal.json")
        row = read(terminal)
        for path in (trace, summary):
            row["files"][path.name] = file_hash(path)
        put(terminal, row)
        alternate = analyze(earlier, synthetic=True)
        self.assertEqual(alternate["partial_effects"], before["partial_effects"])
        self.assertNotEqual(alternate, before)
        put(prior, alternate)
        refused(pack())

    def test_synthetic_analogue_of_source_join_only(self):
        # Exercise only the join, never register a synthetic archive as EXPERIMENT.
        self.start()
        primary = self.verified()
        base = primary["runs"]["base"]["evaluations"][0]
        comparison = self.work / "SYNTHETIC-comparison.json"
        p = dict(self.plan, smoke={})
        receipt = dict(
            protocol_id=p["protocol_id"],
            passed=True,
            new=base["correct"],
            n=base["n"],
            traces_sha256=base["traces_sha256"],
        )
        put(comparison, receipt)
        device = "SYNTHETIC"
        for name in ("base", "S1"):
            put(
                self.root / "evidence/eval" / name / "000/panel-device.json",
                dict(name=device),
            )
        put(
            self.root / "merged/merge.json",
            dict(model_sha256={"model.safetensors": digest(device)}),
        )
        binding = dict(
            amendment="e535c",
            original_protocol_id=OLD_PLAN,
            protocol_id=p["protocol_id"],
            imported_timing_only=False,
            old_formal_work_imported=False,
            s1_source_id=primary["gate"]["s1_source_id"],
            smoke={},
            kl_context=8192,
            max_new_tokens=2048,
            weights_sha256=digest(device),
            gpu=device,
        )
        path = self.root / "evidence/e535-source.json"
        put(path, binding)
        new_source(self.root, p, primary, comparison)
        for change in (
            dict(old_formal_work_imported=True),
            dict(s1_source_id=OLD_SOURCE),
            dict(protocol_id=OLD_PLAN),
            dict(weights_sha256="x"),
            dict(gpu="other"),
        ):
            put(path, dict(binding, **change))
            with self.assertRaises(ValueError):
                new_source(self.root, p, primary, comparison)
        put(path, binding)
        put(comparison, dict(receipt, new={}))
        with self.assertRaises(ValueError):
            new_source(self.root, p, primary, comparison)
