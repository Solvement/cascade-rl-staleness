"""SYNTHETIC negative controls for 35fa992, including the raw-to-figure boundary."""

from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from . import banks, ifeval, panels, synthetic_evidence as sim, test_s1
from .e0 import convert, evaluation, forward_kl
from .formal import check_evidence, check_reference
from .inputs import document, records
from .records import read
from .report import analyze
from .test_e0 import write


@contextmanager
def restore(*paths):
    originals = [p.read_bytes() for p in paths]
    try:
        yield
    finally:
        for p, raw in zip(paths, originals, strict=True):
            p.write_bytes(raw)


class SyntheticDownstream(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture = cls.fixture = test_s1.SyntheticSourceIsolation()
        cls.addClassCleanup(fixture.doCleanups)
        fixture.setUp()
        cls.root = fixture.root
        cls.files = fixture.files
        cls.source = fixture.merge["s1_source_id"]
        cls.export = convert(fixture.path, s1_files=fixture.files)
        cls.report = analyze(cls.export, s1_files=fixture.files)

    def shared(self):
        return dict(
            formal=True, s1_source_id=self.source, model_id=self.export["s1_id"]
        )

    def test_pinned_producer(self):
        expected = document(
            Path(__file__).with_name("examples")
            / "SYNTHETIC-downstream-verification.json"
        )
        actual = json.loads(
            subprocess.check_output(
                [sys.executable, "-m", "analysis.verify_downstream"]
            )
        )
        self.assertEqual(actual, expected)

    def test_gate_partial_and_diagnostic_cannot_be_full(self):
        path = self.root / "fake-0-0-eval" / "summary.json"
        data = document(path)
        for field, value in (
            ("source_job", "76564"),
            ("twin", "Full-1"),
            ("panel_role", "s1_gate"),
            ("panel_role", "partial"),
            ("panel_role", "diagnostic"),
            ("panel_complete", False),
            ("panel_complete", 1),
            ("panel_scope", "core"),
            ("panel_contract_id", "e" * 64),
            ("formal", False),
            ("stage", "P1"),
            ("seed", 7),
            ("batch_size", 1),
            ("max_model_len", 2048),
            ("traces_sha256", "9" * 64),
        ):
            with self.subTest(field=field, value=value), restore(path):
                write(path, dict(data, **{field: value}))
                with self.assertRaises(ValueError):
                    evaluation(path.parent, None, self.shared())
        for field in (
            "panel_scope",
            "panel_role",
            "stage",
            "panel_complete",
            "panel_contract_id",
            "benchmark_sources",
            "traces_sha256",
            "chat_template",
        ):
            with self.subTest(missing=field), restore(path):
                write(path, {k: v for k, v in data.items() if k != field})
                with self.assertRaises(ValueError):
                    evaluation(path.parent, None, self.shared())
        for name in data["metrics"]:
            with self.subTest(name=name), restore(path):
                obj = deepcopy(data)
                obj["metrics"][name]["dataset_sha256"] = "f" * 64
                write(path, obj)
                with self.assertRaisesRegex(ValueError, "dataset"):
                    evaluation(path.parent, None, self.shared())
                obj = deepcopy(data)
                obj["benchmark_sources"][name][1] = "other"
                write(path, obj)
                with self.assertRaisesRegex(ValueError, "sources"):
                    evaluation(path.parent, None, self.shared())

    def test_rehashed_panel_traces(self):
        path = self.root / "fake-0-0-eval" / "summary.json"
        traces = path.with_name("traces.jsonl")
        for change in ("prompt", "s1_source_id", "reorder", "tokens"):
            with self.subTest(change=change), restore(path, traces):
                data = list(records(traces))
                if change == "reorder":
                    data[0], data[1] = data[1], data[0]
                elif change == "tokens":
                    data[0]["response_tokens"] = 2
                else:
                    del data[0][change]
                raw = sim.stream(data)
                traces.write_bytes(raw)
                write(path, dict(document(path), traces_sha256=sha256(raw).hexdigest()))
                with self.assertRaises(ValueError):
                    evaluation(path.parent, None, self.shared())

    def test_cadence_and_stage_boundaries(self):
        h = self.export["runs"][0]["evals"][0]["eval_evidence"]
        b = h["benchmarks"]
        for stage, end in (("P1", 48), ("I1", 144), ("R", 144), ("I2", 144)):
            meta = dict(h, stage=stage, step=end - 16)
            self.assertEqual(panels.check_header(meta, b, end - 16, stage), "core")
            for change in (
                dict(panel_role="matched"),
                dict(panel_complete=True),
                dict(panel_scope="partial"),
                dict(panel_role="partial"),
                dict(stage="S1"),
            ):
                with self.assertRaises(ValueError):
                    panels.check_header(dict(meta, **change), b, end - 16, stage)
            with self.assertRaises(ValueError):
                panels.check_header(dict(meta, step=end), b, end, stage)
            full = dict(
                self.export["s1"]["eval_evidence"],
                stage=stage,
                step=end,
                panel_role="matched",
            )
            self.assertEqual(
                panels.check_header(full, full["benchmarks"], end, stage), "full"
            )

    def test_reference_bindings_even_after_rehash(self):
        for d, other in (("if", "math"), ("math", "if")):
            for key, value in (
                ("domain", other),
                ("model_id", "9" * 64),
                ("s1_source_id", "e" * 64),
                ("responses", 1024.0),
                ("holdout_sha256", banks.HOLDOUTS[other]),
                ("token_sha256", "bad"),
                ("rows_sha256", "bad"),
            ):
                with self.subTest(domain=d, key=key):
                    ref = deepcopy(self.export["kl_reference"])
                    b = ref["domain_banks"][d]
                    del b["bank_id"]
                    b[key] = value
                    b["bank_id"] = sim.canonical(b)
                    with self.assertRaises(ValueError):
                        check_reference(ref, source_id=self.source)
        for field in ("domain_banks", "s1_source_id", "token_sha256"):
            ref = deepcopy(self.export["kl_reference"])
            del ref[field]
            with self.assertRaises(ValueError):
                check_reference(ref, source_id=self.source)

    def test_e440_rehashed_rows_cannot_switch_scorer(self):
        directory = self.root / "fake-0-0-eval"
        path = directory / "summary.json"
        trace = directory / "traces.jsonl"
        pin = sha256(b"SYNTHETIC scorer").hexdigest()
        shared = {**self.shared(), ifeval.ID: pin}
        config = directory / "ifeval_protocol.json"
        self.addCleanup(config.unlink, missing_ok=True)
        config.write_bytes(b"SYNTHETIC scorer")
        with restore(path, trace), patch.object(ifeval, "INSTRUCTIONS", 541 * 2):
            summary = {**document(path), ifeval.ID: pin}
            data = list(records(trace))
            cells = [row for row in data if row["benchmark"] == "ifeval"]
            for row in cells:
                row[ifeval.ID] = pin
                row["raw_response_sha256"] = sha256(
                    row["response"].encode()
                ).hexdigest()

            def read_panel():
                raw = sim.stream(data)
                trace.write_bytes(raw)
                digest = sha256(raw).hexdigest()
                proof = dict(
                    schema="ifeval-replay-e440-v1",
                    ifeval_protocol_id=pin,
                    traces_sha256=digest,
                    prompts=541,
                    instructions=1082,
                )
                write(path, dict(summary, traces_sha256=digest, ifeval_replay=proof))
                return evaluation(directory, None, shared)

            self.assertEqual(read_panel()["eval_evidence"][ifeval.ID], pin)
            # Only the explicit gate reader can use a one-task S1 summary.
            metric = summary["metrics"]["ifeval"]
            single = dict(
                summary,
                panel_role="s1_gate",
                panel_scope="s1_gate",
                panel_complete=False,
                metrics=dict(ifeval=metric),
                benchmark_sources=dict(ifeval=summary["benchmark_sources"]["ifeval"]),
                panel=dict(
                    mean_accuracy=metric["accuracy"], worst_accuracy=metric["accuracy"]
                ),
            )
            all_tasks = data
            with patch.dict(summary, single):
                data = cells
                with self.assertRaises(ValueError):
                    read_panel()
                only = evaluation(directory, None, shared, gate=True)
                self.assertNotIn("math_correct", only)
                self.assertEqual(only["if_correct"], metric["correct"])
            data = all_tasks
            for obj in (summary, cells[-1]):
                for other in (None, "9" * 64):
                    obj[ifeval.ID] = other
                    with self.assertRaisesRegex(ValueError, "mixed IFEval"):
                        read_panel()
                obj[ifeval.ID] = pin
            cells[0]["raw_response_sha256"] = "a" * 64
            with self.assertRaisesRegex(ValueError, "raw response"):
                read_panel()

    def test_e440_both_kl_domains_share_the_evaluation(self):
        point = deepcopy(self.export["s1"])
        pin = sha256(b"SYNTHETIC scorer").hexdigest()
        point["eval_evidence"][ifeval.ID] = pin
        point["eval_evidence"][ifeval.REPLAY] = dict(
            schema="ifeval-replay-e440-v1",
            ifeval_protocol_id=pin,
            traces_sha256=point["eval_evidence"]["traces_sha256"],
            prompts=541,
            instructions=834,
        )
        ref = self.export["kl_reference"]

        def check():
            check_evidence(point, 0, ref, allow_savings=False, require_kl=True)

        check()
        for domain in ("math", "if"):
            metric = point["forward_kl"][domain]
            metric[ifeval.ID] = "c" * 64
            proof = point["kl_evidence"]["domain_proofs"][domain]
            proof["metric_sha256"] = sim.canonical(metric)
            with (
                self.subTest(domain=domain),
                self.assertRaisesRegex(ValueError, "mixed IFEval"),
            ):
                check()
            metric[ifeval.ID] = pin
            proof["metric_sha256"] = sim.canonical(metric)
        check()

    def test_score_summary_metadata_and_rehashed_rows(self):
        path = self.root / "fake-0-0-kl" / "summary.json"
        for change in (
            "domain",
            "s1_source_id",
            "bank_id",
            "summary",
            "swap",
            "rows_sha256",
            "token_sha256",
            "responses_sha256",
            "shared_token",
            "roles",
            "totals",
        ):
            with self.subTest(change=change), restore(path):
                obj = document(path)
                ref = obj["reference"]
                m = obj["metrics"]
                if change == "summary":
                    del obj["s1_source_id"]
                elif change == "swap":
                    m["if"], m["math"] = m["math"], m["if"]
                elif change == "roles":
                    obj["roles"] = {"if": "primary", "math": "secondary"}
                elif change == "totals":
                    m["if"]["n_active_tokens"] += 1
                elif change in ("responses_sha256", "shared_token"):
                    ref["token_sha256" if change == "shared_token" else change] = (
                        "c" * 64
                    )
                elif change in ("token_sha256", "rows_sha256"):
                    bank = ref["domain_banks"]["if"]
                    del bank["bank_id"]
                    bank[change] = "c" * 64
                    m["if"]["bank_id"] = bank["bank_id"] = sim.canonical(bank)
                else:
                    del m["if"][change]
                write(path, obj)
                with self.assertRaises(ValueError):
                    forward_kl(path.parent, None, self.shared())

    def test_partial_scoring_requires_both_bank_bindings(self):
        path = self.root / "fake-1-16-kl" / "summary.json"
        traces = path.with_name("traces.jsonl")
        with restore(path, traces):
            obj = document(path)
            obj.update(scope="i1_savings", savings_sha256="c" * 64)
            del obj["metrics"]["if"]
            traces.write_bytes(sim.trace("math", 16))
            write(path, obj)
            adapter = obj["current_adapter"]
            self.assertEqual(
                set(
                    forward_kl(path.parent, adapter, self.shared(), sparse=True)[
                        "forward_kl"
                    ]
                ),
                {"math"},
            )
            del obj["reference"]["domain_banks"]["if"]
            write(path, obj)
            with self.assertRaises(ValueError):
                forward_kl(path.parent, adapter, self.shared(), sparse=True)

    def test_original_archive_and_optional_local_holdouts(self):
        path = self.fixture.path
        folder = self.root / "bank"
        folder.mkdir(exist_ok=True)
        ref = self.export["kl_reference"]
        write(folder / "reference.json", ref)
        raw = sim.stream(sim.rows("if") + sim.rows("math"))
        responses = folder / "responses.jsonl"
        responses.write_bytes(raw)
        with restore(path):
            spec = dict(document(path), reference_dir=folder.name)
            write(path, spec)
            self.assertEqual(convert(path, s1_files=self.files), self.export)
            responses.write_bytes(raw + b"\n")
            with self.assertRaisesRegex(ValueError, "byte hash"):
                convert(path, s1_files=self.files)
            responses.write_bytes(raw)
            write(
                path,
                dict(
                    spec,
                    holdout_files=dict.fromkeys(("math", "if"), "bank/responses.jsonl"),
                ),
            )
            with self.assertRaisesRegex(ValueError, "holdout file hash"):
                convert(path, s1_files=self.files)
            write(path, spec)
            write(folder / "reference.json", dict(ref, model_id="e" * 64))
            with self.assertRaisesRegex(ValueError, "standalone"):
                convert(path, s1_files=self.files)

    def test_changed_or_missing_trace_rows(self):
        path = self.root / "fake-1-16-kl" / "traces.jsonl"
        adapter = document(path.with_name("summary.json"))["current_adapter"]
        for change in (
            "reorder",
            "repeat",
            "empty",
            "swap",
            "value",
            "tokens",
            "request",
            "sample",
            "prompt",
            "drop",
        ):
            with self.subTest(change=change), restore(path):
                data = list(records(path))
                first = data[0]
                if change == "reorder":
                    data[0], data[1] = data[1], data[0]
                if change == "repeat":
                    data[0] = data[1]
                if change == "empty":
                    first["response_token_ids"] = []
                if change == "swap":
                    first["domain"] = "if"
                if change == "value":
                    first["token_forward_kl_nats"][0] += 1
                if change == "tokens":
                    first["response_token_ids"][0] += 1
                if change == "request":
                    first["request_seed"] += 1
                if change == "sample":
                    first["sample"] = False
                if change == "prompt":
                    first["prompt"] = "changed"
                if change == "drop":
                    data.pop()
                path.write_bytes(sim.stream(data))
                with self.assertRaises(ValueError):
                    forward_kl(path.parent, adapter, self.shared())

    def test_rehashed_protocol_must_join_verified_merge(self):
        spec = self.fixture.path
        p = self.root / "frozen.json"
        cfg = self.root / "fake-1" / "run.json"
        for value in (None, "d" * 64):
            with restore(spec, p, cfg):
                data = document(p)
                if value is None:
                    del data["s1_source_id"]
                else:
                    data["s1_source_id"] = value
                write(p, data)
                for path in (spec, cfg):
                    write(path, dict(document(path), protocol_id=sim.canonical(data)))
                with self.assertRaisesRegex(ValueError, "S1 source"):
                    convert(spec, s1_files=self.files)

    def test_exports_and_figures_recheck_all_joins(self):
        for change in (
            "protocol",
            "rehash",
            "run",
            "bank",
            "panel",
            "metric",
            "proof",
            "stage",
            "missing",
        ):
            for source, plot in ((self.export, False), (self.report, True)):
                with self.subTest(change=change, plot=plot):
                    doc = deepcopy(source)
                    arm = next(r for r in doc["runs"] if r.get("present", True))
                    point = arm["raw_evals" if plot else "evals"][0]
                    if change == "protocol":
                        del doc["stage2_protocol"]
                    if change == "rehash":
                        p = doc["stage2_protocol"]
                        p["s1_source_id"] = "d" * 64
                        doc["protocol_id"] = arm["protocol_id"] = sim.canonical(p)
                    if change == "run":
                        del arm["protocol_id"]
                    if change == "bank":
                        del doc["kl_reference"]["domain_banks"]["if"]
                    if change == "panel":
                        doc["s1"]["eval_evidence"]["panel_role"] = "s1_gate"
                    if change == "metric":
                        point["forward_kl"]["if"]["domain"] = "math"
                    if change == "proof":
                        point["kl_evidence"]["domain_proofs"]["if"]["token_sha256"] = (
                            "e" * 64
                        )
                    if change == "stage":
                        point["eval_evidence"]["stage"] = "R"
                    if change == "missing":
                        del point["eval_evidence"]["traces_sha256"]
                    if plot:
                        if find_spec("matplotlib") is None:
                            continue
                        from .figure import display_data

                        with self.assertRaises(ValueError):
                            display_data(doc, s1_files=self.files)
                    else:
                        for call in (read, analyze):
                            with self.assertRaises(ValueError):
                                call(doc, s1_files=self.files)

    @unittest.skipUnless(find_spec("matplotlib"), "optional figure dependency")
    def test_figure_rejects_changes_to_derived_results(self):
        from .figure import display_data

        for field in ("loss", "kl_if", "kl", "gain", "matched"):
            # A JSON round trip also breaks any Python object aliases.
            report = json.loads(json.dumps(self.report))
            run = next(r for r in report["runs"] if r["present"])
            if field == "matched":
                report["I1"]["matched"]["width"] = 99
            else:
                run["points"][-1][field] = 99
            with self.assertRaisesRegex(ValueError, "verified scores"):
                display_data(report, s1_files=self.files)
