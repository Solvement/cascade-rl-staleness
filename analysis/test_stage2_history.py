"""SYNTHETIC pre-e401 counterexamples. Historical replay cannot be promoted."""

from dataclasses import replace
from hashlib import sha256
from importlib.util import find_spec
from itertools import combinations
from unittest import TestCase

from . import pool, synthetic_evidence as sim, test_s1
from .e0 import convert, execution_record, metrics
from .inputs import document, records
from .report import analyze
from .synthetic import pool_run
from .test_e0 import MODEL_ID, checkpoint, lines, update, write


def history(cfg, protocol_id):
    """Synthetic G0/P1 coverage and a single I1 cell with the final job's identity."""
    runs, seeds = [], {}
    for stage, k, seed in [("G0", 8, 42), *pool.PILOT, ("I1", 4, 5)]:
        rows = pool_run(stage, k, seed, MODEL_ID)["observations"]
        ids = [i for r in rows for i in r["prompt_ids"]]
        if stage != "G0":
            seeds[str(seed)] = set(ids)

        def counts(items):
            return dict(
                zero=sum(8 - r["active_groups"] for r in items), groups=8 * len(items)
            )

        runs.append(
            dict(
                stage=stage,
                k=k,
                seed=seed,
                model_id=MODEL_ID,
                job="900003" if stage == "I1" else f"fixture-{stage}-{k}-{seed}",
                status="complete",
                terminal="COMPLETED",
                complete=True,
                protocol_id=protocol_id,
                steps=len(rows),
                fresh=ids,
                indices=ids,
                order_sha256=pool.digest(ids),
                run_sha256=sha256(cfg.read_bytes()).hexdigest()
                if stage == "I1"
                else pool.digest([stage, k, seed]),
                counts=dict(
                    initial=counts(rows[:k]),
                    updated=counts(rows[k:]),
                    consumed=counts(rows),
                ),
            )
        )
    return dict(
        kind="OBSERVED",
        math_pool=pool.POOL,
        complete_prompts=1920,
        runs=runs,
        intersections={
            f"{a}/{b}": len(seeds[a] & seeds[b])
            for a, b in combinations(sorted(seeds), 2)
        },
    )


def stream(grad):
    for obs in pool_run("I1", 4, 5, MODEL_ID)["observations"]:
        step = obs["step"]
        groups = [
            dict(prompt_id=i, group_id=g, exposure_ids=list(range(8 * g, 8 * g + 8)))
            for g, i in enumerate(obs.pop("prompt_ids"), 8 * (step - 1))
        ]
        yield dict(update(step, 4), **obs, seed=5, groups=groups, grad_norm=grad)


class SyntheticStage2History(TestCase):
    @classmethod
    def setUpClass(cls):
        case = cls.case = test_s1.SyntheticSourceIsolation()
        cls.addClassCleanup(case.doCleanups)
        case.setUp()
        root = case.root
        spec = document(case.path)
        folder = cls.folder = root / "fake-1"
        cfg = folder / "run.json"
        spec["pool_history"] = "SYNTHETIC-history.json"
        write(root / spec["pool_history"], history(cfg, spec["protocol_id"]))
        start = next(records(folder / "events.jsonl"))
        cls.first = dict(start, job_id="900002", started_ns=2)
        cls.last = dict(start, job_id="900003", started_ns=4)
        ref = document(root / "fake-0-0-kl" / "summary.json")["reference"]
        entries = spec["runs"][0]["evals"] = []
        for step in range(16, 145, 16):
            entry = checkpoint(root, step, 1)
            entries.append(entry)
            ev, kl = (root / entry[k] for k in ("evaluation", "kl"))
            summary = dict(document(ev / "summary.json"), step=step, formal=True)
            sim.evaluation(ev, summary, case.merge["s1_source_id"], full=True)
            write(ev / "summary.json", summary)
            score = dict(
                document(kl / "summary.json"),
                step=step,
                formal=True,
                scope="dual",
                savings_sha256=None,
                reference=ref,
            )
            sim.kl(kl, score, case.merge["s1_source_id"])
            write(kl / "summary.json", score)
            write(
                folder / f"checkpoint-{step}" / "checkpoint.json",
                dict(
                    step=step,
                    adapter=summary["adapter"],
                    model_id=MODEL_ID,
                    adapter_id=summary["adapter_id"],
                ),
            )
        write(case.path, spec)
        cls.a = list(stream(0.25))
        cls.b = list(stream(0.75))

    def attempts(self, *events):
        lines(self.folder / "events.jsonl", events)
        write(self.folder / "execution.json", events[-1])

    def run_cell(self, rows):
        lines(self.folder / "metrics.jsonl", rows)
        doc = convert(self.case.path, s1_files=self.case.files)
        self.assertEqual(doc["kind"], "HISTORICAL")
        self.assertEqual(doc["schema"], pool.EXPORT)
        result = analyze(doc, s1_files=self.case.files)
        self.assertEqual(result["kind"], "HISTORICAL")
        current = replace(self.case.files, archive=False)
        with self.assertRaisesRegex(ValueError, "resume|one Stage-2 start|e401"):
            convert(self.case.path, s1_files=current)
        with self.assertRaisesRegex(ValueError, "e401"):
            analyze(dict(doc, kind="EXPERIMENT"), s1_files=current)
        self.assertEqual(result["H1"]["status"], "unavailable")
        if find_spec("matplotlib"):
            from .figure import display_data

            display_data(result, s1_files=self.case.files)
            with self.assertRaisesRegex(ValueError, "e401"):
                display_data(dict(result, kind="EXPERIMENT"), s1_files=current)
        run = next(r for r in result["runs"] if r["present"])
        return doc, run

    def test_resume_preserved_in_export_but_not_excluded(self):
        crashed = dict(
            self.first, status="crashed", error_type="RuntimeError", ended_ns=3
        )
        resumed = dict(self.last, resume=self.last["adapter_root"] + "/checkpoint-64")
        self.attempts(
            self.first, crashed, resumed, dict(resumed, status="complete", ended_ns=5)
        )
        doc, run = self.run_cell(self.a[:64] + self.b[64:])
        raw = doc["runs"][0]
        self.assertEqual(raw["execution"]["resume"], resumed["resume"])
        self.assertEqual(raw["execution"]["job_id"], "900003")
        self.assertEqual((raw["started_ns"], raw["wall_seconds"]), (2, 2e-9))
        self.assertTrue(run["complete"])
        self.assertNotIn("events", raw)
        self.assertNotIn("execution", run)
        # No raw history is replayed by the normalized reader.
        del raw["execution"]["resume"]
        self.assertEqual(
            analyze(doc, s1_files=self.case.files)["I1"]["completion"]["complete"], 1
        )
        raw["s1_source_id"] = "e" * 64
        with self.assertRaisesRegex(ValueError, "S1 source"):
            analyze(doc, s1_files=self.case.files)

    def test_spliced_but_ordered_rows_no_resume_marker(self):
        self.attempts(self.last, dict(self.last, status="complete", ended_ns=5))
        doc, run = self.run_cell(self.a[:64] + self.b[64:])
        raw = doc["runs"][0]
        self.assertIsNone(raw["execution"]["resume"])
        rows = raw["training_audit"]["observations"]
        self.assertEqual([r["grad_norm"] for r in rows], [0.25] * 64 + [0.75] * 80)
        self.assertTrue(run["complete"])

    def test_multiple_starts(self):
        ended = dict(self.last, status="complete", ended_ns=5)
        self.attempts(self.first, self.last, ended)
        doc, run = self.run_cell(self.b)
        self.assertIsNone(doc["runs"][0]["wall_seconds"])
        self.assertFalse(run["complete"])
        self.assertIn("missing wall time", run["errors"])
        # A second paired attempt with no resume marker remains acceptable.
        self.attempts(
            self.first,
            dict(self.first, status="crashed", error_type="RuntimeError", ended_ns=3),
            self.last,
            ended,
        )
        doc, run = self.run_cell(self.b)
        self.assertTrue(run["complete"])
        self.assertEqual(
            (doc["runs"][0]["execution"]["resume"], run["wall_seconds"]), (None, 2e-9)
        )

    def test_wrong_resume_root_and_step_gaps(self):
        cfg = document(self.folder / "run.json")
        bad = dict(self.last, resume="/unrelated/checkpoint-64")
        self.attempts(bad, dict(bad, status="complete", ended_ns=5))
        with self.assertRaisesRegex(ValueError, "outside run"):
            execution_record(self.folder, cfg)
        for rows in (
            self.a[:63] + self.a[64:],
            self.a[:64] + self.a[63:],
            self.a[:63] + [self.a[64], self.a[63]] + self.a[65:],
        ):
            path = self.folder / "metrics.jsonl"
            lines(path, rows)
            with self.assertRaisesRegex(ValueError, "contiguous"):
                metrics(path, 4, cfg, e352=True)
