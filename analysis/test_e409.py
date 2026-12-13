"""SYNTHETIC e409 exchange only. No live credentials, model, or scheduler."""

from contextlib import ExitStack, contextmanager
from copy import deepcopy
from importlib.util import find_spec
import json
import os
from pathlib import Path
from shutil import copyfile, copytree
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from . import design, e0, ledger, panels, pool, snapshots, synthetic_evidence as sim
from .continuity import digest
from .inputs import document, records
from .s1 import file_hash
from .verify_continuity import changed, encode

ORIGINAL = "82f169c4d1643fbdb8f540517f7ce54630a11396"
FIXED = "c3b0bc1e9480f05975f6a6ada20fcad6f27cfbb0"
HEAD = "124d32ab315151ca2f9f2575d3aa9a4358ad3facd4079f221107174ac75adf91"
REGISTER = "512e476f34d7d611b64e59f74e8776ba9d3fec8052556541dbfe6be86094fdfa"
PILOT = "378a8191678a5738d15194477faef74e599c3c23dd9437ee30e70ae283fef6af"
EVIDENCE = "e8eb6eaf6923850d2cf1a5af7b5c3ea71fdf302c12518cc766de16c6fa5b9180"
# Independently hashed original exchange. No local path or machine identity required.
INVENTORY = "17671a5da97699c28961464b57d68b0be231f44a5c5f15a695db71c456b11f3b"


@contextmanager
def writer(base, rev):
    src = base / rev[:7]
    for package, files in (
        (
            "cascade",
            "provenance.py qwen3.json s1_source.py continuity.py math_pool.py protocol.py pilot_evidence.py register.py eval_contract.py formal_panel.json",
        ),
        ("hpc", "summarize.py continuity_example.py pilot_example.py"),
    ):
        folder = src / package
        folder.mkdir(parents=True)
        (folder / "__init__.py").touch()
        for f in files.split():
            (folder / f).write_bytes(
                subprocess.check_output(
                    ["git", "cat-file", "blob", f"{rev}:{package}/{f}"]
                )
            )

    def detach():
        return {
            k: sys.modules.pop(k)
            for k in list(sys.modules)
            if k.split(".")[0] in ("cascade", "hpc")
        }

    saved = detach()
    sys.path.insert(0, str(src))
    try:
        from hpc.pilot_example import example
        from cascade import continuity, pilot_evidence, protocol

        root = src / "SYNTHETIC"
        example(root)
        inventory = {
            p.relative_to(root).as_posix(): file_hash(p)
            for p in root.rglob("*")
            if p.is_file()
        }
        if len(inventory) != 828 or digest(inventory) != INVENTORY:
            raise AssertionError(
                f"{rev} differs from the independently retained SYNTHETIC package"
            )
        yield root, continuity, pilot_evidence, protocol
    finally:
        sys.path.remove(str(src))
        detach()
        sys.modules.update(saved)


@skipUnless(
    find_spec("torch")
    and all(
        subprocess.run(["git", "cat-file", "-e", r], capture_output=True).returncode
        == 0
        for r in (ORIGINAL, FIXED)
    ),
    "both pinned local writers and CPU torch required",
)
class SyntheticExchange(TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        base = Path(
            stack.enter_context(TemporaryDirectory(prefix="SYNTHETIC-e409-"))
        ).resolve()
        if os.name == "nt" and not str(base).startswith("\\\\?\\"):
            base = Path("\\\\?\\" + str(base))
        cls.base = base
        with writer(base, ORIGINAL) as original:
            cls.old = original[1]
        cls.root, cls.fixed, cls.pe, cls.protocol = stack.enter_context(
            writer(base, FIXED)
        )
        cls.spec = document(cls.root / "SYNTHETIC.json")
        cls.pilot = cls.root / "evidence" / "p1" / PILOT
        cls.freeze = document(cls.pilot / "protocol.json")
        cls.main = dict(
            document(cls.root / "derived.json"),
            **{k: cls.freeze[k] for k in ("stage1_id", "s1_source_id", "shared_lr")},
        )
        cls.archive, cls.entries = snapshots.read_snapshots(cls.root, HEAD)
        _, cls.selected, cls.first = ledger.scan_entries(
            cls.root, REGISTER, cls.freeze, cls.entries, pilot=True, synthetic=True
        )

    def replay(self, main):
        header = panels.check_header

        def fixture_header(meta, *args, **kwargs):
            copy = dict(meta)
            self.assertEqual(copy.pop("fixture"), "SYNTHETIC")
            return header(copy, *args, **kwargs)

        # Only the test supplies the fixture roster and strips the fixture marker
        # for header comparison. Original traces, IDs and summary bytes stay intact.
        with (
            sim.synthetic_roster(),
            patch.object(panels, "check_header", fixture_header),
        ):
            source = self.freeze["s1_source_id"]
            model = self.freeze["stage1_id"]
            baseline = e0.evaluation(
                self.pilot / "baseline",
                None,
                dict(formal=True, model_id=model, s1_source_id=source),
            )
            snapshots.pilot_evidence(
                self.root / "SYNTHETIC.json",
                self.spec,
                self.root,
                self.archive,
                main,
                deepcopy(self.first),
                self.selected,
                dict(s1_id=model, merge=dict(s1_source_id=source), s1=baseline),
            )

    def test_evidence_and_first_valid_attempt(self):
        self.assertEqual(self.main["kind"], "SYNTHETIC")
        self.assertEqual(digest(self.freeze), PILOT)
        self.assertEqual(digest(document(self.pilot / "p1_evidence.json")), EVIDENCE)
        self.assertEqual(digest(self.main["p1_evidence"]), EVIDENCE)
        self.assertEqual([len(x) for x in self.archive.snapshots.values()], [3, 5])
        self.assertEqual(self.archive.ids[REGISTER], HEAD)
        self.assertEqual(
            [self.selected[k]["ordinal"] for k in pool.PILOT], [2, 1, 1, 1]
        )
        prior = self.first["cells"]["P1-k1-s101"]["attempts"][0]
        self.assertEqual(
            (prior["job"], prior["review"]["cause"]), ("91001", "BOOT_FAIL")
        )
        self.replay(self.main)
        counts = []
        for folder in [self.spec["s1"]["evaluation"], *self.spec["p1_evals"]]:
            rows = list(records(self.root / folder / "traces.jsonl"))
            self.assertEqual(len(rows), 2960)
            self.assertTrue(
                all(r["correct"] is (r["response"] == "SYNTHETIC PASS") for r in rows)
            )
            math = [r for r in rows if r["benchmark"] == "math500"]
            self.assertEqual([r["id"] for r in math], list(map(str, range(500))))
            counts.append(sum(r["response"] == "SYNTHETIC PASS" for r in math))
        self.assertEqual(counts, [200, 220, 240, 260, 280])
        for reg in self.selected.values():
            run = self.root / "runs" / reg["run_name"]
            totals = [0] * 48
            for r in records(run / "reward_samples.jsonl"):
                # A rollout can supply eight distinct first-exposure blocks.
                totals[r["first_exposure_step"] - 1] += r["reward"]
            self.assertEqual(totals, [32] * 48)
            self.assertEqual(
                [
                    (r["reward_sum"], r["reward_count"])
                    for r in records(run / "metrics.jsonl")
                ],
                [(32, 64)] * 48,
            )
        self.assertEqual([r["gain_pp"] for r in self.main["p1"]], [4, 8, 12, 16])
        gate = self.protocol.p1_gate(self.main["p1"], 1e-5, True)
        self.assertEqual(gate["G_P1"], 6)
        self.assertEqual(gate["grid_pp"], design.levels_from_p1({"1": 6, "8": 14}))
        with patch.dict(
            os.environ,
            CASCADE_P1_PROTOCOL_ID=PILOT,
            CASCADE_P1_REGISTER_ID=REGISTER,
            CASCADE_P1_EVIDENCE_ID=EVIDENCE,
        ):
            self.pe.bound(self.main)
            for key in ("stage1_id", "s1_source_id"):
                with self.assertRaises(ValueError):
                    self.pe.bound(dict(self.main, **{key: "c" * 64}))
            wrong = deepcopy(self.main)
            wrong["p1"].reverse()
            with self.assertRaisesRegex(ValueError, "substitution"):
                self.pe.bound(wrong)
            with self.assertRaisesRegex(ValueError, "order"):
                self.replay(wrong)

    def test_no_formal_authority_or_rollback(self):
        with self.assertRaisesRegex(ValueError, "provenance"):
            ledger.scan_entries(
                self.root, REGISTER, self.freeze, self.entries, pilot=True
            )
        with self.assertRaisesRegex(ValueError, "fixture"):
            e0.evaluation(
                self.pilot / "baseline",
                None,
                dict(formal=True, s1_source_id=self.freeze["s1_source_id"]),
            )
        old = next(iter(self.archive.ids))
        folder = self.root / "evidence" / "registers" / old
        with self.assertRaisesRegex(ValueError, "rollback"):
            snapshots.read_snapshots(self.root, self.archive.ids[old])
        with (
            changed(next(folder.glob("external/*/*/review.json")), b"{}\n"),
            self.assertRaisesRegex(ValueError, "inventory"),
        ):
            snapshots.read_snapshots(self.root, HEAD)
        header = folder / "snapshot.json"
        with (
            changed(header, encode(dict(document(header), snapshot_id=HEAD))),
            self.assertRaisesRegex(ValueError, "sequence"),
        ):
            snapshots.read_snapshots(self.root, HEAD)

    def test_rehashed_foreign_observation(self):
        directory = self.root / self.spec["p1_evals"][0]
        trace, summary = directory / "traces.jsonl", directory / "summary.json"
        rows = trace.read_bytes().splitlines(keepends=True)
        wrong = self.main["p1_evidence"]["cells"][1]["attempt_id"]
        rows[541] = encode(dict(json.loads(rows[541]), attempt_id=wrong))
        corrupt = deepcopy(self.main)
        cell = corrupt["p1_evidence"]["cells"][0]
        with changed(trace, b"".join(rows)):
            cell["traces_sha256"] = file_hash(trace)
            with changed(
                summary,
                encode(dict(document(summary), traces_sha256=cell["traces_sha256"])),
            ):
                cell["summary_sha256"] = file_hash(summary)
                with self.assertRaisesRegex(ValueError, "trace differs"):
                    self.replay(corrupt)

    def test_engineering_review_requires_original_evidence(self):
        # Isolate the disposition check on both sides. No new registration.
        directory = self.base / "SYNTHETIC-review"
        directory.mkdir()
        reg = self.selected["P1", 1, 102]
        source = self.root / "evidence" / "stage2" / reg["cell_id"] / "000001"
        acct = (
            (source / "terminal.sacct")
            .read_bytes()
            .replace(b"|COMPLETED|0:0|", b"|FAILED|1:0|", 2)
        )
        (directory / "terminal.sacct").write_bytes(acct)
        copyfile(source / "job.json", directory / "job.json")
        _, _, parents, batches = ledger.allocations(directory, reg)
        event = dict(
            attempt_id=reg["attempt_id"],
            status="crashed",
            error_type="OutOfMemoryError",
        )
        review = document(
            next((self.root / "evidence" / "stage2").glob("*/*/review.json"))
        )
        review.update(
            attempt_id=reg["attempt_id"],
            category="engineering",
            cause="cuda_oom",
            reviewed_ns=1704067400 * 10**9,
            allocated_seconds=125,
            code_revision="SYNTHETIC",
            diff="SYNTHETIC",
        )
        for name, key, data in (
            ("job.out", "log", b"CUDA out of memory"),
            ("failure-execution.json", "execution", encode(event)),
            ("review-evidence", "diagnosis", b"SYNTHETIC diagnosis"),
            ("repair.diff", "fix", b"SYNTHETIC diff"),
            ("validation.log", "validation", b"SYNTHETIC test"),
        ):
            (directory / name).write_bytes(data)
            review[key + "_sha256"] = file_hash(directory / name)
        (directory / "review.json").write_bytes(encode(review))
        parent = next(
            line.split("|") for line in acct.decode().splitlines() if "|FAILED|" in line
        )
        args = (directory, reg, dict(reason="engineering"), parents, batches, 0)
        self.assertEqual(
            self.fixed.disposition(parent, directory, review, event),
            "technical_failure",
        )
        ledger.review_failure(*args)
        with changed(directory / "repair.diff", b"SYNTHETIC replacement"):
            self.assertEqual(
                self.fixed.disposition(parent, directory, review, event), "unresolved"
            )
            with self.assertRaisesRegex(ValueError, "engineering repair"):
                ledger.review_failure(*args)

    def timeout(self, api, case):
        """Replay the same k1 seed102 process through update 32, then a hard stop."""
        root = self.base / case
        reg = self.selected["P1", 1, 102]
        ext = Path(reg["cell_id"]) / "000001"
        original = self.root / "evidence" / "stage2" / ext
        path = root / "external" / ext
        path.mkdir(parents=True)
        for name in (
            "registration.json",
            "batch.json",
            "job.json",
            "process.json",
            "start.json",
        ):
            copyfile(original / name, path / name)
        src = self.root / "runs" / reg["run_name"]
        run = root / "runs" / reg["run_name"]
        run.mkdir(parents=True)
        copyfile(src / "run.json", run / "run.json")
        for name in ("events.jsonl", "execution.json"):
            (run / name).write_bytes(
                (src / "events.jsonl").read_bytes().splitlines(keepends=True)[0]
            )
        samples = list(records(src / "reward_samples.jsonl"))
        previous = digest(document(path / "start.json"))
        with (
            (run / "metrics.jsonl").open("xb") as m,
            (run / "reward_samples.jsonl").open("xb") as f,
        ):
            for i, row in enumerate(list(records(src / "metrics.jsonl"))[:32], 1):
                block = samples[(i - 1) * 64 : i * 64]
                if i > 8 and case != "control":
                    row.update(reward_sum=0.0, reward=0.0)
                    for r in block:
                        r["reward"] = 0
                line, raw = encode(row), list(map(encode, block))
                m.write(line)
                f.writelines(raw)
                checkpoint = None
                if i % 8 == 0:
                    name = f"checkpoint-{i}"
                    cp = copytree(src / name, run / name)
                    checkpoint = digest({x.name: file_hash(x) for x in cp.iterdir()})
                link = api.link(
                    reg["attempt_id"], previous, i, line, raw, checkpoint, False
                )
                previous = api.publish(path / f"step-{i:03d}.json", link)
        if case == "missing":
            (run / "metrics.jsonl").unlink()
        (root / "sacct").write_bytes(
            (original / "terminal.sacct")
            .read_bytes()
            .replace(b"|COMPLETED|0:0|", b"|TIMEOUT|1:0|", 2)
        )
        review = document(
            next((self.root / "evidence" / "stage2").glob("*/*/review.json"))
        )
        review.update(
            attempt_id=reg["attempt_id"],
            cause="TIMEOUT",
            last_step=32,
            allocated_seconds=125,
            reviewed_ns=1704067400 * 10**9,
            fix="SYNTHETIC",
            validation="SYNTHETIC",
        )
        api.publish(root / "review", review)
        (root / "evidence").write_bytes(b"SYNTHETIC timeout after step 32")
        api.close_attempt(
            path,
            run,
            root / "sacct",
            original / "job.out",
            root / "review",
            root / "evidence",
        )
        return root, path, reg, document(path / "terminal.json")

    def test_timeout_before_and_after_fix(self):
        for case, expected in (
            ("old", "technical_failure"),
            ("collapse", "algorithm_outcome"),
            ("missing", "unresolved"),
            ("control", "technical_failure"),
        ):
            with self.subTest(case=case):
                api = self.old if case == "old" else self.fixed
                root, path, reg, terminal = self.timeout(api, case)
                self.assertEqual(terminal["outcome"], expected)
                external = root / "external"
                retry = (reg["cell"], root / "runs" / "SYNTHETIC-redraw", external)
                table = api.table(external)
                (root / "register.json").write_bytes(encode(table))
                pin = digest(table)
                entries = ledger.table(root, pin)

                def consume():
                    return ledger.scan_entries(
                        root,
                        pin,
                        self.freeze,
                        entries,
                        pilot=True,
                        synthetic=True,
                    )

                if case in ("old", "missing"):
                    with self.assertRaises(ValueError):
                        consume()
                else:
                    _, selected, audit = consume()
                    attempt = audit["cells"]["P1-k1-s102"]["attempts"][0]
                    self.assertFalse(selected)
                    self.assertEqual(attempt["outcome"], expected)
                    if case == "collapse":
                        self.assertEqual(terminal["first_collapse"], 32)
                        self.assertEqual(attempt["collapse"], 32)
                        entries[0][2]["first_collapse"] = 31
                        with self.assertRaises(ValueError):
                            consume()
                        del entries[0][2]["first_collapse"]
                        entries[0][2]["outcome"] = "technical_failure"
                        with self.assertRaisesRegex(ValueError, "algorithmic"):
                            consume()
                    else:
                        with (
                            changed(path / "failure-reward_samples.jsonl", b"{}\n"),
                            self.assertRaisesRegex(ValueError, "failed prefix"),
                        ):
                            consume()
                        second = self.fixed.register(*retry)
                        self.assertEqual(second.name, "000002")
                        ledger.predecessor(
                            [attempt], document(second / "registration.json")
                        )
                        continue
                if case == "old":
                    with self.assertRaisesRegex(ValueError, "failed history changed"):
                        self.fixed.history(external, reg["cell_id"])
                with self.assertRaises(ValueError):
                    self.fixed.register(*retry)
                if case == "old":
                    self.assertEqual(self.old.register(*retry).name, "000002")
