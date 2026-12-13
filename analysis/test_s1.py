"""SYNTHETIC challenges to the formal S1 boundary. No real run data or outputs."""

from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from importlib.util import find_spec
from itertools import permutations
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless

from . import pool, test_formal
from .e0 import convert
from .formal import check_merge, panel_scope, require_matched_panels
from .inputs import document
from .records import read
from .report import analyze
from .s1 import check_terminal
from .synthetic import fixture, synthetic_plan, synthetic_protocol
from .test_e0 import MODEL_ID, write
from .test_pool import producer_case
from .test_protocol import digest


# SYNTHETIC sacct -D -nP snapshot. DBIndex values need integer precision.
REQUEUES = (
    b"900001|15404150966017281021|REQUEUED|0:0|2026-12-12T12:00:00|2026-12-12T12:02:00",
    b"900001|15404150966017281022|REQUEUED|0:0|2026-12-12T12:05:00|2026-12-12T12:07:00",
    b"900001|15404150966017281023|REQUEUED|0:0|2026-12-12T12:10:00|2026-12-12T12:12:00",
)
PARENT = (
    b"900001|15404150966017281024|COMPLETED|0:0|2026-12-12T13:00:00|2026-12-12T14:00:00"
)
BATCH = b"900001.batch||COMPLETED|0:0|2026-12-12T13:01:00|2026-12-12T14:00:00"
EXTERN = b"900001.extern||COMPLETED|0:0|2026-12-12T13:01:00|2026-12-12T14:00:01"
HEADER = (
    b"Job 900001 test-stage1 node=test restarts=3 SYNTHETIC\n"
    b"Closed 2 vLLM V0 pools with zero outstanding blocks\n"
)


class SyntheticTerminal(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(prefix="SYNTHETIC-accounting-")
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.files = SimpleNamespace(sacct=root / "accounting", log=root / "log")

    def check(self, rows, log=HEADER, job="900001"):
        accounting = b"\n".join(rows) + b"\n"
        self.files.sacct.write_bytes(accounting)
        self.files.log.write_bytes(log)
        source = dict(
            job_id=job,
            run_name="test-stage1",
            sacct_sha256=sha256(accounting).hexdigest(),
            log_sha256=sha256(log).hexdigest(),
        )
        check_terminal(self.files, source, process=None)
        self.assertEqual(self.files.sacct.read_bytes(), accounting)
        self.assertEqual(self.files.log.read_bytes(), log)

    def test_zero_and_three_requeues(self):
        zero = HEADER.replace(b"restarts=3", b"restarts=0")
        self.check((BATCH, PARENT), zero)
        self.check((EXTERN, PARENT, BATCH, *REQUEUES))
        # Shuffle all parents including the successful allocation.
        for parents in permutations((*REQUEUES, PARENT)):
            self.check((parents[0], BATCH, *parents[1:], EXTERN))
        self.check((*REQUEUES, PARENT, BATCH.replace(b"||", b"|15404150966017281024|")))

    def test_pinned_writer_and_independent_oracle(self):
        target = (
            Path(__file__).with_name("examples") / "SYNTHETIC-e362-verification.json"
        )
        result = subprocess.check_output([sys.executable, "-m", "analysis.verify_s1"])
        self.assertEqual(json.loads(result), document(target))

    def test_step_clock_boundaries_and_ambiguous_blank_index(self):
        end = BATCH.replace(b"14:00:00", b"14:00:02")
        self.check((*REQUEUES, PARENT, end, EXTERN))
        with self.assertRaisesRegex(ValueError, "unbound"):
            self.check((*REQUEUES, PARENT, end + b".000001"))
        # A blank index on a short step at a shared second cannot select either parent.
        last = REQUEUES[-1].replace(b"12:12:00", b"13:00:00")
        short = BATCH.replace(b"13:01:00", b"13:00:00").replace(
            b"14:00:00", b"13:00:01"
        )
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            self.check((*REQUEUES[:2], last, PARENT, short))
        self.check((*REQUEUES[:2], last, PARENT, BATCH))

    def test_failed_after_config_requeues(self):
        # Same failure pattern under a different ID cannot bypass the terminal gate.
        for job in ("76343", "900001"):
            for parent, batch in ((False, True), (True, False), (True, True)):

                def outcome(line, failed):
                    if failed:
                        line = line.replace(b"COMPLETED|0:0", b"FAILED|1:0")
                    return line.replace(b"900001", job.encode())

                rows = [outcome(r, False) for r in REQUEUES]
                rows += [
                    outcome(BATCH, batch),
                    outcome(EXTERN, False),
                    outcome(PARENT, parent),
                ]
                with (
                    self.subTest(job=job, parent=parent, batch=batch),
                    self.assertRaises(ValueError),
                ):
                    self.check(rows, HEADER.replace(b"900001", job.encode()), job)

    def test_no_requeue_after_batch_or_ambiguous_steps(self):
        old_batch = BATCH.replace(b"13:01", b"12:00").replace(b"14:00", b"12:01")
        early_success = PARENT.replace(b"13:00", b"11:00").replace(b"14:00", b"11:59")
        for rows in (
            (*REQUEUES, PARENT, old_batch),
            (*REQUEUES, PARENT, old_batch, BATCH),
            (*REQUEUES, PARENT, BATCH, BATCH),
            (*REQUEUES, PARENT, BATCH, EXTERN, EXTERN),
            (*REQUEUES, PARENT, EXTERN),
            (*REQUEUES, PARENT, BATCH.replace(b"||", b"|15404150966017281021|")),
            (*REQUEUES, PARENT, BATCH, EXTERN.replace(b"||", b"|999|")),
            (*REQUEUES, PARENT, BATCH.replace(b"13:01:00", b"12:59:59")),
            (*REQUEUES, PARENT, BATCH.replace(b"14:00:00", b"14:01:00")),
            (*REQUEUES, PARENT, BATCH.replace(b"14:00:00", b"13:00:59")),
            (*REQUEUES, PARENT, BATCH.replace(b"900001", b"900002")),
            (
                *REQUEUES,
                early_success,
                BATCH.replace(b"13:01", b"11:01").replace(b"14:00", b"11:59"),
            ),
        ):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.check(rows)

    def test_parents_require_unique_dbindex_and_unambiguous_times(self):
        a, b, c = REQUEUES
        for bad in (
            a,
            b.replace(b"1022|", b"1021|"),
            b.replace(b"1022|", b"1024|"),
            b.replace(b"15404150966017281022", b""),
            b.replace(b"15404150966017281022", b"X"),
            b.replace(b"REQUEUED", b"FAILED"),
            b.replace(b"REQUEUED", b"COMPLETED"),
            b.replace(b"12:05:00", b"12:01:59"),
            b.replace(b"12:07:00", b"13:00:01"),
            b.replace(b"12:05:00", b"12:07:01"),
            b.replace(b"12:05:00", b"12:05"),
            b.replace(b"2026-12-12T12:05:00", b"Unknown"),
            b.replace(b"12:07:00", b"12:09:60"),
            b.replace(b"900001", b"900002"),
            b.replace(b"|0:0|", b"||"),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.check((PARENT, BATCH, c, a, bad))

    def test_full_record_and_header_required(self):
        rows = (*REQUEUES, PARENT, BATCH)
        for replacement in (
            b"",
            b"restarts=0",
            b"restarts=2",
            b"restarts=4",
            b"restarts=3x",
            b"restarts=-3",
            b"restarts=3 restarts=3",
        ):
            with self.subTest(replacement=replacement), self.assertRaises(ValueError):
                self.check(rows, HEADER.replace(b"restarts=3", replacement))
        for other in (
            rows[:-1],
            rows[1:],
            (*rows, b""),
            (*rows, b"900001|COMPLETED|0:0"),
            (*rows, PARENT),
            (*rows, PARENT + b"|extra"),
        ):
            with self.subTest(other=other), self.assertRaises(ValueError):
                self.check(other)
        with self.assertRaises(ValueError):
            self.check(
                (b"900001|COMPLETED|0:0", b"900001.batch|COMPLETED|0:0"),
                HEADER.replace(b"restarts=3", b"restarts=0"),
            )


class SyntheticSourceIsolation(TestCase):
    def setUp(self):
        fake = test_formal.SyntheticFormal()
        self.addCleanup(fake.doCleanups)
        fake.setUp()
        self.root = fake.root
        self.files = fake.files
        self.path = fake.path
        protocol = synthetic_protocol(synthetic_plan(MODEL_ID, "balanced"))[0]
        del protocol["kind"]
        protocol["s1_source_id"] = self.files.expected.read_text().strip()
        protocol["math_pool"] = pool.POOL
        producer_case(fake, "I1", 4, 5, protocol)
        # Retain a separate test export for direct reader attacks.
        self.doc = convert(self.path)
        self.report = analyze(self.doc)
        self.merge = document(self.root / "merge.json")
        self.doc.update(kind="EXPERIMENT", merge=self.merge)
        self.report.update(kind="EXPERIMENT", merge=self.merge)
        self.moved = self.root / "renamed.json"
        write(
            self.path,
            dict(document(self.path), kind="EXPERIMENT", merge=self.moved.name),
        )
        write(self.moved, self.merge)

    def test_formal_raw_downstream_identity(self):
        wrong = "b" * 64
        for directory, filename, field in (
            ("fake-1", "run.json", None),
            ("fake-0-0-eval", "summary.json", None),
            ("fake-1-16-eval", "summary.json", None),
            ("fake-0-0-kl", "summary.json", "reference"),
            ("fake-1-16-kl", "summary.json", "reference"),
        ):
            path = self.root / directory / filename
            original = path.read_bytes()
            for value in (None, wrong):
                with self.subTest(directory=directory, value=value):
                    obj = document(path)
                    target = obj[field] if field else obj
                    if value:
                        target["s1_source_id"] = value
                    else:
                        del target["s1_source_id"]
                    write(path, obj)
                    with self.assertRaisesRegex(ValueError, "S1 source ID"):
                        convert(self.path, s1_files=self.files)
                    path.write_bytes(original)
        path = self.root / "fake-1-16-kl" / "summary.json"
        for name in ("math", "if"):
            original = path.read_bytes()
            obj = document(path)
            obj["metrics"][name]["s1_source_id"] = wrong
            write(path, obj)
            with self.assertRaisesRegex(ValueError, "S1 source ID"):
                convert(self.path, s1_files=self.files)
            path.write_bytes(original)
        test_formal.bind_downstream(self.root, wrong)
        with self.assertRaisesRegex(ValueError, "S1 source ID"):
            convert(self.path, s1_files=self.files)

    def test_unrelated_evaluation_cannot_use_formal_pin(self):
        path = self.root / "fake-0-0-eval" / "summary.json"
        initial = document(path)
        for change in (
            {"formal": False, "s1_source_id": None},
            {"model_id": self.merge["source_id"]},
            {"schema": "cascade-b0-1"},
            {"kind": "SYNTHETIC"},
            {"diagnostic_only": True},
        ):
            with self.subTest(change=change):
                write(path, dict(initial, **change))
                with self.assertRaises(ValueError):
                    convert(self.path, s1_files=self.files)

    def test_recheck_normalized_downstream(self):
        doc = convert(self.path, s1_files=self.files)
        run = doc["runs"][0]
        point = run["evals"][0]
        for target in (
            doc["kl_reference"],
            doc["s1"]["eval_evidence"],
            doc["s1"]["kl_evidence"],
            run,
            point["eval_evidence"],
            point["kl_evidence"],
        ):
            original = target.pop("s1_source_id")
            for check in (read, analyze):
                with self.assertRaisesRegex(ValueError, "S1 source"):
                    check(doc, s1_files=self.files)
            target["s1_source_id"] = "f" * 64
            with self.assertRaisesRegex(ValueError, "S1 source"):
                analyze(doc, s1_files=self.files)
            target["s1_source_id"] = original
        for target in (
            point["forward_kl"]["if"],
            run["execution"],
            run["training_audit"]["observations"][0],
        ):
            target["s1_source_id"] = "e" * 64
            with self.assertRaisesRegex(ValueError, "S1 source"):
                analyze(doc, s1_files=self.files)
            del target["s1_source_id"]
        duplicate = deepcopy(point)
        duplicate["eval_evidence"]["s1_source_id"] = "e" * 64
        run["evals"].append(duplicate)
        with self.assertRaisesRegex(ValueError, "S1 source"):
            read(doc, s1_files=self.files)

    @skipUnless(find_spec("matplotlib"), "optional figure dependencies")
    def test_recheck_report_downstream(self):
        from .figure import display_data

        doc = convert(self.path, s1_files=self.files)
        report = analyze(doc, s1_files=self.files)
        display_data(report, s1_files=self.files)
        run = next(row for row in report["runs"] if row["present"])
        for target in (
            report,
            run,
            run["raw_evals"][0]["kl_evidence"],
            run["raw_evals"][0]["eval_evidence"],
            report["s1"]["eval_evidence"],
        ):
            original = target.pop("s1_source_id")
            with self.assertRaisesRegex(ValueError, "S1 source"):
                display_data(report, s1_files=self.files)
            target["s1_source_id"] = original
        run["present"] = False
        del run["s1_source_id"]
        with self.assertRaisesRegex(ValueError, "missing report run"):
            display_data(report, s1_files=self.files)

    def test_panel_coverage_and_labels(self):
        doc = convert(self.path, s1_files=self.files)
        s1 = doc["s1"]["eval_evidence"]
        core = doc["runs"][0]["evals"][0]["eval_evidence"]
        self.assertEqual((s1["panel_scope"], core["panel_scope"]), ("full", "core"))
        self.assertEqual(
            {k: r["n"] for k, r in s1["benchmarks"].items()},
            dict(ifeval=541, math500=500, ifbench=300, gsm8k=1319, mmlu_redux=300),
        )
        for step in (0, 144):
            self.assertEqual(panel_scope(s1["benchmarks"], step), "full")
            with self.assertRaisesRegex(ValueError, "incomplete"):
                panel_scope(core["benchmarks"], step)
        for target, key, value in (
            (s1, "panel_scope", "core"),
            (core, "panel_scope", "full"),
            (s1["benchmarks"]["ifbench"], "n", 299),
            (core["benchmarks"]["math500"], "ids_sha256", "b" * 64),
        ):
            old = target[key]
            target[key] = value
            with self.assertRaisesRegex(ValueError, "panel|roster"):
                read(doc, s1_files=self.files)
            target[key] = old
        path = self.root / "fake-1-16-eval" / "summary.json"
        data = document(path)
        for bad in (
            dict(data, panel_scope="full"),
            dict(data, metrics={"ifeval": data["metrics"]["ifeval"]}),
            dict(data, benchmark_sources={"ifeval": "SYNTHETIC"}),
        ):
            write(path, bad)
            with self.assertRaisesRegex(ValueError, "scope|panel|sources"):
                convert(self.path, s1_files=self.files)
        test_formal.add_secondary(path.parent, data)
        data["panel"] = dict(mean_accuracy=1, worst_accuracy=1)
        write(path, data)
        with self.assertRaisesRegex(ValueError, "panel aggregate"):
            convert(self.path, s1_files=self.files)
        accuracies = [m["accuracy"] for m in data["metrics"].values()]
        data["panel"] = dict(
            mean_accuracy=sum(accuracies) / 5, worst_accuracy=min(accuracies)
        )
        write(path, data)
        doc = convert(self.path, s1_files=self.files)
        self.assertEqual(
            doc["runs"][0]["evals"][0]["eval_evidence"]["panel_scope"], "full"
        )
        traces = path.with_name("traces.jsonl")
        rows = traces.read_bytes().splitlines(keepends=True)
        traces.write_bytes(b"".join(rows[:-1]))
        partial = convert(self.path, s1_files=self.files)
        self.assertEqual(partial["schema"], "cascade-e0-partial-1")
        self.assertIn("mmlu_redux", str(partial["issues"]))
        traces.write_bytes(b"".join(rows + [rows[-1]]))
        with self.assertRaisesRegex(ValueError, "duplicate ID"):
            convert(self.path, s1_files=self.files)

    def test_matched_full_panel_brackets(self):
        points = [dict(step=i * 16, gain=g) for i, g in enumerate((0, 2, 4, 1, 5))]
        evaluations = {
            step: dict(eval_evidence=dict(panel_scope="core"))
            for step in (16, 32, 48, 64)
        }
        for step in (16, 32):
            with self.assertRaisesRegex(ValueError, f"step {step}"):
                require_matched_panels(points, evaluations, [3])
            evaluations[step]["eval_evidence"]["panel_scope"] = "full"
        require_matched_panels(points, evaluations, [3, 4])

    def test_independent_pin_and_complete_join(self):
        files = self.files
        doc = convert(self.path, s1_files=files)
        self.assertEqual(doc["merge"]["s1_source"], self.merge["s1_source"])
        self.assertEqual(doc["merge"]["s1_source_id"], self.merge["s1_source_id"])
        self.assertIs(doc["merge"]["diagnostic_only"], False)
        report = analyze(doc, s1_files=files)
        self.assertEqual(report["merge"], doc["merge"])
        self.assertEqual(report["H1"]["status"], "unavailable")
        for check, arg in ((convert, self.path), (read, doc), (analyze, doc)):
            with (
                self.subTest(check=check.__name__),
                self.assertRaisesRegex(ValueError, "independent S1"),
            ):
                check(arg)
        # A candidate with its own matching ID cannot approve itself.
        for folder in (self.root, files.run):
            path = folder / "candidate-pin.txt"
            path.write_bytes(files.expected.read_bytes())
            with self.assertRaisesRegex(ValueError, "independently archived"):
                convert(self.path, s1_files=replace(files, expected=path))
        # Rebuild a consistent source bundle and digest. Keep the trusted ID.
        next_merge = test_formal.synthetic_source(
            replace(files, expected=self.root / "self-pin"), self.merge, job="900002"
        )
        write(self.moved, next_merge)
        with self.assertRaisesRegex(ValueError, "unexpected frozen"):
            convert(self.path, s1_files=files)
        with self.assertRaisesRegex(ValueError, "unexpected frozen"):
            read(dict(doc, merge=next_merge), s1_files=files)
        with self.assertRaisesRegex(ValueError, "unexpected frozen"):
            analyze(dict(doc, merge=next_merge), s1_files=files)

    def test_failed_job_cannot_be_promoted(self):
        # Even a separate ID, a full app event and fake clean accounting cannot admit 76343.
        merge = test_formal.synthetic_source(self.files, self.merge, job="76343")
        write(self.moved, merge)
        with self.assertRaisesRegex(ValueError, "ineligible"):
            convert(self.path, s1_files=self.files)

    def test_requeue_proof_binds_all_original_bytes(self):
        files = self.files
        # The input order, line endings and every auxiliary row affect the ID.
        raw = b"\r\n".join((PARENT, EXTERN, *reversed(REQUEUES), BATCH)) + b"\r\n"
        log = HEADER + b"SYNTHETIC test log\r\n"
        files.sacct.write_bytes(raw)
        files.log.write_bytes(log)
        source = self.merge["s1_source"]
        source.update(
            sacct_sha256=sha256(raw).hexdigest(), log_sha256=sha256(log).hexdigest()
        )
        self.merge["s1_source_id"] = digest(source)
        files.expected.write_bytes(digest(source).encode())
        write(self.moved, self.merge)
        test_formal.bind_downstream(self.root, digest(source))
        doc = convert(self.path, s1_files=files)
        report = analyze(doc, s1_files=files)
        self.assertEqual(report["merge"]["s1_source"], source)
        self.assertEqual(files.sacct.read_bytes(), raw)
        self.assertEqual(files.log.read_bytes(), log)
        for changed in (
            raw.replace(b"\r\n", b"\n"),
            raw.replace(EXTERN + b"\r\n", b""),
            b"\r\n".join(sorted(raw.splitlines())) + b"\r\n",
        ):
            files.sacct.write_bytes(changed)
            with self.assertRaisesRegex(ValueError, "terminal evidence mismatch"):
                read(doc, s1_files=files)
        files.sacct.write_bytes(raw)
        files.log.write_bytes(HEADER)
        with self.assertRaisesRegex(ValueError, "terminal evidence mismatch"):
            convert(self.path, s1_files=files)

    def test_formal_cli_rechecks_original_sources(self):
        files = self.files
        opts = [
            "--s1-run",
            files.run,
            "--s1-source-id-file",
            files.expected,
            "--s1-sacct",
            files.sacct,
            "--s1-log",
            files.log,
        ]
        cmd = [sys.executable, "-m", "analysis", *opts]
        tmp = self.root / "SYNTHETIC-join-test.json"
        # The unmodified CLI must reject the fake panel contract even with a test pin.
        denied = subprocess.run([*cmd, "--e0", self.path], capture_output=True)
        self.assertEqual(denied.returncode, 2)
        self.assertIn(b"panel", denied.stderr)
        synthetic = [
            sys.executable,
            "-c",
            "from analysis.synthetic_evidence import synthetic_roster\nfrom analysis.__main__ import main\nwith synthetic_roster(): main()",
            "--archive",
            *opts,
        ]
        subprocess.run([*synthetic, "--e0", self.path, "--output", tmp], check=True)
        report = json.loads(
            subprocess.check_output([*synthetic, "--experiment-input", tmp])
        )
        self.assertEqual(report["H1"]["status"], "unavailable")
        self.assertEqual(report["kind"], "HISTORICAL")
        self.assertEqual(report["merge"]["s1_source_id"], self.merge["s1_source_id"])
        if find_spec("matplotlib"):
            from .figure import display_data

            display_data(report, s1_files=files)
        files.log.write_bytes(files.log.read_bytes() + b"SIGABRT\n")
        result = subprocess.run([*cmd, "--experiment-input", tmp], capture_output=True)
        self.assertEqual(result.returncode, 2)
        self.assertFalse(result.stdout)
        if find_spec("matplotlib"):
            with self.assertRaises(ValueError):
                display_data(report, s1_files=files)

    @skipUnless(find_spec("jsonschema"), "optional schema checker")
    def test_schema(self):
        from jsonschema import Draft202012Validator

        schema = document(Path(__file__).with_name("input.schema.json"))
        validator = Draft202012Validator(schema)
        doc = convert(self.path, s1_files=self.files)
        validator.validate(doc)
        for target, key in (
            (doc["runs"][0], "s1_source_id"),
            (doc["kl_reference"], "s1_source_id"),
            (doc["s1"]["eval_evidence"], "panel_scope"),
            (doc["runs"][0]["evals"][0]["kl_evidence"], "s1_source_id"),
        ):
            old = target.pop(key)
            self.assertFalse(validator.is_valid(doc))
            target[key] = old
        for key in ("diagnostic_only", "s1_source", "s1_source_id", "adapter_sha256"):
            old = doc["merge"].pop(key)
            self.assertFalse(validator.is_valid(doc))
            doc["merge"][key] = old
        doc["merge"]["s1_source"]["batch"]["exit_code"] = "0:6"
        self.assertFalse(validator.is_valid(doc))

    def test_missing_source_files_and_unbound_metadata(self):
        for path in (
            self.files.sacct,
            self.files.log,
            self.files.expected,
            self.files.run / "run.json",
            self.files.run / "execution.json",
            self.files.run / "events.jsonl",
            self.files.run / "checkpoint-96" / "cascade_rollout.pt",
            self.files.run / "checkpoint-96" / "checkpoint.json",
        ):
            with self.subTest(file=path.name):
                data = path.read_bytes()
                path.unlink()
                with self.assertRaises(ValueError):
                    convert(self.path, s1_files=self.files)
                path.write_bytes(data)
        for field in ("adapter_sha256", "s1_source_id"):
            with self.assertRaises(ValueError):
                check_merge(dict(self.merge, **{field: "e" * 64}), s1_files=self.files)

    def test_source_fields_and_recomputed_id(self):
        for key in self.merge["s1_source"]:
            with self.subTest(key=key):
                obj = deepcopy(self.merge)
                del obj["s1_source"][key]
                self.assert_rejected_after_rehash(obj)
        for key, value in (
            ("job_id", 900001),
            ("job_id", "076343"),
            ("job_id", "76343"),
            ("schema", "legacy"),
            ("step", 96.0),
            ("step", 95),
            ("base_id", "e" * 64),
            ("model_id", "e" * 64),
            ("adapter_id", "e" * 64),
            ("run_name", "copied"),
            ("kind", "SYNTHETIC"),
            ("diagnostic_only", True),
        ):
            with self.subTest(key=key, value=value):
                obj = deepcopy(self.merge)
                obj["s1_source"][key] = value
                self.assert_rejected_after_rehash(obj)
        for part in ("job", "batch"):
            for field, value in (
                ("job_id", "777"),
                ("state", "FAILED"),
                ("exit_code", "0:6"),
                ("exit_code", "1:0"),
            ):
                with self.subTest(part=part, field=field, value=value):
                    obj = deepcopy(self.merge)
                    obj["s1_source"][part][field] = value
                    self.assert_rejected_after_rehash(obj)

    def assert_rejected_after_rehash(self, obj):
        # Test structural checks even with a matching but defective archive.
        obj["s1_source_id"] = digest(obj["s1_source"])
        self.files.expected.write_bytes(obj["s1_source_id"].encode())
        with self.assertRaises(ValueError):
            check_merge(obj, s1_files=self.files)

    def test_independent_file_bytes(self):
        files = self.files
        cp = files.run / "checkpoint-96"
        doc = convert(self.path, s1_files=files)
        for path in (
            files.run / "run.json",
            files.run / "execution.json",
            files.sacct,
            files.log,
            *cp.iterdir(),
        ):
            with self.subTest(file=path.name):
                original = path.read_bytes()
                path.write_bytes(original + b" ")
                with self.assertRaises(ValueError):
                    convert(self.path, s1_files=files)
                with self.assertRaises(ValueError):
                    analyze(doc, s1_files=files)
                path.write_bytes(original)
        (cp / "unlisted.bin").write_bytes(b"SYNTHETIC")
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            read(doc, s1_files=files)

    def test_accounting_and_log_semantics_after_rehash(self):
        files = self.files
        parent, batch = files.sacct.read_bytes().splitlines(keepends=True)
        for raw in (
            b"",
            parent,
            batch,
            parent + batch + batch,
            parent.replace(b"COMPLETED", b"FAILED") + batch,
            parent + batch.replace(b"COMPLETED", b"FAILED"),
            parent.replace(b"0:0", b"0:6") + batch,
            parent + batch.replace(b"0:0", b"1:0"),
            parent + batch.replace(b".batch", b".extern"),
        ):
            with self.subTest(raw=raw):
                files.sacct.write_bytes(raw)
                obj = deepcopy(self.merge)
                obj["s1_source"]["sacct_sha256"] = sha256(raw).hexdigest()
                self.assert_rejected_after_rehash(obj)
        files.sacct.write_bytes(parent + batch)
        log = files.log.read_bytes()
        for data in (
            b"",
            log.replace(b"900001", b"76343"),
            log + log,
            log.splitlines(keepends=True)[0],
            log + log.splitlines(keepends=True)[1],
            log.replace(b"restarts=0", b"restarts=1"),
            log + b"CUDA error\n",
            log + b"SIGABRT\n",
            log + b"raw_delete\n",
            log + b"Aborted (core dumped)\n",
        ):
            files.log.write_bytes(data)
            obj = deepcopy(self.merge)
            obj["s1_source"]["log_sha256"] = sha256(data).hexdigest()
            self.assert_rejected_after_rehash(obj)

    def test_wrong_process_or_checkpoint_after_rehash(self):
        run = self.files.run
        cp = run / "checkpoint-96"
        for path, key, value in (
            (run / "run.json", "seed", 101),
            (run / "run.json", "stage", "G0"),
            (run / "run.json", "microbatch", 1),
            (run / "run.json", "model_sha256", {}),
            (run / "execution.json", "status", "crashed"),
            (run / "execution.json", "steps", 95),
            (run / "execution.json", "job_id", "76343"),
            (run / "execution.json", "resume", "checkpoint-8"),
            (cp / "checkpoint.json", "step", 8),
            (cp / "checkpoint.json", "adapter_id", "f" * 64),
            (cp / "trainer_state.json", "global_step", 95),
            (cp / "trainer_state.json", "max_steps", 104),
            (cp / "adapter_config.json", "r", 16),
        ):
            with self.subTest(file=path.name, key=key):
                original = path.read_bytes()
                write(path, dict(document(path), **{key: value}))
                obj = deepcopy(self.merge)
                if path.parent == cp:
                    obj["s1_source"]["checkpoint_sha256"] = digest(
                        {
                            f.name: sha256(f.read_bytes()).hexdigest()
                            for f in cp.iterdir()
                        }
                    )
                else:
                    obj["s1_source"][path.stem + "_sha256"] = sha256(
                        path.read_bytes()
                    ).hexdigest()
                self.assert_rejected_after_rehash(obj)
                path.write_bytes(original)

    def test_renamed_merge_and_flag_only_relabel(self):
        for marker in (None, True, 0, "false", False):
            with self.subTest(marker=marker):
                merge = dict(self.merge)
                for key in ("diagnostic_only", "s1_source", "s1_source_id"):
                    merge.pop(key, None)
                if marker is not None:
                    merge["diagnostic_only"] = marker
                write(self.moved, merge)
                for check, arg in (
                    (check_merge, merge),
                    (convert, self.path),
                    (read, dict(self.doc, merge=merge)),
                    (analyze, dict(self.doc, merge=merge)),
                ):
                    with (
                        self.subTest(check=check.__name__),
                        self.assertRaisesRegex(ValueError, "diagnostic_only|S1 source"),
                    ):
                        check(arg)

    def test_no_import_or_export_via_cli(self):
        merge = dict(self.merge, diagnostic_only=True)
        write(self.moved, merge)
        path = self.root / "SYNTHETIC-forged.json"
        write(path, dict(self.doc, merge=merge))
        for flag, arg in (("--e0", self.path), ("--experiment-input", path)):
            with self.subTest(flag=flag):
                out = self.root / "SYNTHETIC-must-not-exist.json"
                result = subprocess.run(
                    [sys.executable, "-m", "analysis", flag, arg, "--output", out],
                    capture_output=True,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn(b"diagnostic_only", result.stderr)
                self.assertFalse(result.stdout)
                self.assertFalse(out.exists())

    def test_archive_cannot_promote_a_legacy_fixture(self):
        historical = fixture("kl")
        self.assertTrue(read(historical))
        with self.assertRaises(ValueError):
            read(dict(historical, kind="EXPERIMENT"))
        for name in ("kl", "v22", "balanced"):
            with self.subTest(name=name):
                path = self.root / "SYNTHETIC-archive.json"
                write(path, dict(fixture(name), kind="EXPERIMENT"))
                result = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "analysis",
                        "--archive",
                        "--experiment-input",
                        path,
                    ],
                    capture_output=True,
                )
                self.assertEqual(result.returncode, 2)
                self.assertFalse(result.stdout)

    @skipUnless(find_spec("matplotlib"), "optional renderer")
    def test_plot_rechecks_formal_source(self):
        from .figure import display_data

        self.report["merge"]["diagnostic_only"] = True
        with self.assertRaisesRegex(ValueError, "diagnostic_only"):
            display_data(self.report)
