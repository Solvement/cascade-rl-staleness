"""SYNTHETIC unit-level P1 joins, with no register credentials or production roster."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from . import ifeval, pool, synthetic_evidence as sim
from .inputs import document, records
from .s1 import file_hash
from .snapshots import Archive, pilot_evidence
from .test_e0 import MODEL_ID, checkpoint, write


class SyntheticPilot(TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory(prefix="SYNTHETIC-pilot-")
        cls.addClassCleanup(tmp.cleanup)
        root = cls.root = Path(tmp.name)
        cls.path = root / "SYNTHETIC-manifest.json"
        pid, rid, sid, source = (pool.digest(["SYNTHETIC", i]) for i in range(4))
        cls.selected = {}
        cls.first = {"protocol_id": pid, "cells": {}}
        cls.archive = Archive(sid, {rid: 1}, {rid: sid}, {rid: {}})
        proof = dict(
            protocol_id=pid,
            register_id=rid,
            snapshot_id=sid,
            stage1_id=MODEL_ID,
            s1_source_id=source,
            cells=[],
        )
        cls.main = dict(p1_evidence=proof, p1=[], shared_lr=1e-5)
        cls.out = dict(
            s1_id=MODEL_ID,
            merge=dict(s1_source_id=source),
            s1=dict(math_correct=200, eval_evidence=dict(panel_role="full")),
        )
        cls.spec = dict(p1_evals=[], s1={})
        for n, key in enumerate([None, *pool.PILOT]):
            step = 48 if key else 0
            relative = checkpoint(root, step, n)["evaluation"]
            directory = root / relative
            summary = document(directory / "summary.json")
            summary.update(formal=True, step=step)
            wins = 200 + 20 * n
            summary["metrics"]["math500"]["correct"] = wins
            sim.evaluation(directory, summary, source, full=True)
            if key:
                summary["stage"] = "P1"
                aid, cid, tid = [
                    pool.digest(["SYNTHETIC", label, key])
                    for label in ("attempt", "cell", "terminal")
                ]
                reg = cls.selected[key] = dict(
                    attempt_id=aid, cell_id=cid, run_name=f"SYNTHETIC-{n}"
                )
                cls.archive.snapshots[rid][aid] = tid
                cls.first["cells"][pool.name(key)] = dict(
                    attempts=[dict(terminal_id=tid, collapse=None, outcome="complete")]
                )
                run = root / "runs" / reg["run_name"]
                cp = run / "checkpoint-48"
                record = {k: summary[k] for k in ("adapter_id", "adapter")}
                write(cp / "checkpoint.json", record)
                (run / "metrics.jsonl").write_bytes(b'{"kind":"SYNTHETIC"}\n')
                links = dict(
                    attempt_id=aid,
                    cell_id=cid,
                    terminal_id=tid,
                    register_id=rid,
                    snapshot_id=sid,
                )
                summary.update(links)
                trace = directory / "traces.jsonl"
                trace.write_bytes(
                    sim.stream(dict(row, **links) for row in records(trace))
                )
                summary["traces_sha256"] = file_hash(trace)
                data = dict(
                    **links,
                    k=key[1],
                    seed=key[2],
                    adapter_id=record["adapter_id"],
                    metrics_sha256=file_hash(run / "metrics.jsonl"),
                    checkpoint_sha256=pool.digest(
                        {"checkpoint.json": file_hash(cp / "checkpoint.json")}
                    ),
                )
                proof["cells"].append(data)
                cls.spec["p1_evals"].append(relative)
                cls.main["p1"].append(
                    dict(
                        k=key[1],
                        seed=key[2],
                        gain_pp=4.0 * n,
                        step=48,
                        lr=cls.main["shared_lr"],
                        complete=True,
                        collapse=False,
                    )
                )
            else:
                cls.spec["s1"]["evaluation"] = relative
                data = proof["baseline"] = {}
            write(directory / "summary.json", summary)
            data.update(
                math_correct=wins,
                summary_sha256=file_hash(directory / "summary.json"),
                traces_sha256=file_hash(directory / "traces.jsonl"),
            )

    def verify(self, main):
        with sim.synthetic_roster():
            pilot_evidence(
                self.path,
                self.spec,
                self.root,
                self.archive,
                main,
                deepcopy(self.first),
                self.selected,
                self.out,
            )

    def test_raw_four_cell_join(self):
        self.verify(self.main)
        for change in ("gain_pp", "collapse", "complete", "lr", "step"):
            corrupted = deepcopy(self.main)
            corrupted["p1"][0][change] = None
            with self.assertRaisesRegex(ValueError, "raw MATH"):
                self.verify(corrupted)

    def test_pilot_source_and_order(self):
        corrupt = deepcopy(self.main)
        corrupt["p1_evidence"]["cells"][1][ifeval.ID] = "f" * 64
        with self.assertRaisesRegex(ValueError, "mixed IFEval"):
            self.verify(corrupt)
        for field in (
            "protocol_id",
            "s1_source_id",
            "stage1_id",
            "register_id",
            "snapshot_id",
        ):
            corrupted = deepcopy(self.main)
            corrupted["p1_evidence"][field] = "a" * 64
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.verify(corrupted)
        for group in ("cells", "p1"):
            corrupted = deepcopy(self.main)
            (corrupted["p1_evidence"] if group == "cells" else corrupted)[
                group
            ].reverse()
            with self.assertRaisesRegex(ValueError, "order"):
                self.verify(corrupted)
        for field in (
            "attempt_id",
            "terminal_id",
            "register_id",
            "snapshot_id",
            "cell_id",
            "adapter_id",
            "checkpoint_sha256",
            "metrics_sha256",
            "traces_sha256",
            "summary_sha256",
            "math_correct",
        ):
            corrupted = deepcopy(self.main)
            corrupted["p1_evidence"]["cells"][0][field] = None
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.verify(corrupted)

    def test_ordered_trace_rehash_with_unchanged_count(self):
        from .verify_continuity import changed, encode

        directory = self.root / self.spec["p1_evals"][0]
        rows = (directory / "traces.jsonl").read_bytes().splitlines(keepends=True)
        # Swap two correct math answers. Aggregate counts and the ID set survive.
        rows[541], rows[542] = rows[542], rows[541]
        corrupted = deepcopy(self.main)
        meta = corrupted["p1_evidence"]["cells"][0]
        with changed(directory / "traces.jsonl", b"".join(rows)):
            meta["traces_sha256"] = file_hash(directory / "traces.jsonl")
            updated = dict(
                document(directory / "summary.json"),
                traces_sha256=meta["traces_sha256"],
            )
            with changed(directory / "summary.json", encode(updated)):
                meta["summary_sha256"] = file_hash(directory / "summary.json")
                with self.assertRaisesRegex(ValueError, "roster"):
                    self.verify(corrupted)
