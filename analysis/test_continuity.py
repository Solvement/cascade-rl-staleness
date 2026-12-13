"""SYNTHETIC only. The isolated producer needs its pinned Git objects and CPU torch."""

from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from shutil import copytree
import subprocess
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from . import continuity as c, ledger as l
from .inputs import document
from .snapshots import extend, lineage, read_snapshots
from .verify_continuity import WRITER, changed, check, encode, rebuild, self_signed


class DecisionTests(TestCase):
    def test_retained_snapshots(self):
        reg = dict(attempt_id="a" * 64, cell_id="b" * 64)
        terminal = {"attempt_id": reg["attempt_id"], "outcome": "complete"}
        with TemporaryDirectory(prefix="SYNTHETIC-snapshots-") as temp:
            p = Path(temp)
            f = p / "terminal.json"
            f.write_bytes(encode(terminal))
            old = dict(sequence=1, register_id="c" * 64, previous_snapshot_id=None)
            new = dict(
                sequence=2, register_id="d" * 64, previous_snapshot_id=c.digest(old)
            )
            another = dict(attempt_id="e" * 64, cell_id="f" * 64)
            one = (old, [(p, reg, terminal)])
            two = (new, [*one[1], (p, another, None)])
            archive = lineage([one, two], c.digest(new))
            proof = dict(
                reg,
                register_id=old["register_id"],
                snapshot_id=c.digest(old),
                terminal_id=c.digest(terminal),
            )
            archive.bind(proof, reg, c.digest(terminal))
            later = [(p, dict(another, cell=dict(stage="I1")), None)]
            archive.precedes_main(old["register_id"], later)
            with self.assertRaisesRegex(ValueError, "future main"):
                archive.precedes_main(new["register_id"], later)
            for field in proof:
                with self.subTest(field=field), self.assertRaises(ValueError):
                    archive.bind(
                        dict(proof, **{field: "9" * 64}), reg, c.digest(terminal)
                    )
            with self.assertRaisesRegex(ValueError, "future"):
                archive.bind(
                    dict(
                        proof, register_id=new["register_id"], snapshot_id=c.digest(new)
                    ),
                    reg,
                    c.digest(terminal),
                    through=old["register_id"],
                )
            for rows in ([one], [two], [two, one], [one, (new, [])], [one, one]):
                with self.assertRaises(ValueError):
                    lineage(rows, c.digest(new))
            with self.assertRaisesRegex(ValueError, "rollback"):
                lineage([one, two], c.digest(old))

    def test_preserve_all_bytes(self):
        initial = {"a": {"registration.json": "x"}}
        final = {"a": {"registration.json": "x", "terminal.json": "y"}}
        extend(initial, final)
        for change in (
            {},
            initial,
            {"a": {"registration.json": "z", "terminal.json": "y"}},
            {"a": dict(final["a"], later="bad")},
        ):
            with self.assertRaises(ValueError):
                extend(final, change)

    def test_predecessor(self):
        prior = dict(
            outcome="technical_failure",
            terminal_id="a" * 64,
            review=dict(reviewed_ns=2),
        )
        registration = dict(ordinal=2, previous_terminal_id="a" * 64, registered_ns=3)
        l.predecessor([prior], registration)
        for bad in (
            "algorithm_outcome",
            "unresolved",
            "complete",
            "collapse",
            "low_gain",
            "nonfinite",
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                l.predecessor([dict(prior, outcome=bad)], registration)
        for bad in (
            dict(previous_terminal_id="b" * 64),
            dict(registered_ns=2),
            dict(ordinal=3),
        ):
            with self.assertRaises(ValueError):
                l.predecessor([prior], dict(registration, **bad))
        with self.assertRaises(ValueError):
            l.predecessor([], registration)

    def test_canonical(self):
        from hashlib import sha256

        self.assertEqual(
            c.digest({"z": {"b": 0, "a": "π"}}),
            sha256(b'{"z":{"a":"\\u03c0","b":0}}').hexdigest(),
        )
        for bad in (float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                c.digest([bad])


@skipUnless(
    find_spec("torch")
    and subprocess.run(
        ["git", "cat-file", "-e", WRITER], capture_output=True
    ).returncode
    == 0,
    "832dd3f and CPU torch required",
)
class SyntheticWriter(TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory(prefix="SYNTHETIC-e401-")
        cls.addClassCleanup(tmp.cleanup)
        cls.base = Path(tmp.name)
        cls.pilot = rebuild(cls.base)
        cls.path = next((cls.pilot / "external").glob("*/000002"))
        cls.reg = document(cls.path / "registration.json")

    def test_interchange(self):
        out = check(self.pilot)
        self.assertEqual(out["kind"], "SYNTHETIC")
        self.assertEqual(out["register_id"], l.SYNTHETIC_REGISTER)
        self.assertEqual(out["missing_by_k"], {"1": [102], "8": [102]})
        first, second = [out["cells"][f"P1-k{k}-s101"] for k in (1, 8)]
        self.assertEqual(first["attempts"][0]["review"]["allocated_seconds"], 20)
        self.assertEqual((first["whole_reruns"], second["whole_reruns"]), (1, 0))
        self.assertEqual(
            [
                (a["job"], a["device"], a["pid"], a["requeues"], a["steps"])
                for a in (first["attempts"][-1], second["attempts"][-1])
            ],
            [("91002", "0", 300, 1, 48), ("91002", "1", 301, 1, 48)],
        )
        self.assertEqual(
            first["attempts"][-1]["last"],
            "2c46781f0a39cafe1b9a2cbc593570189c5dc2f989901a263ecfbf2b600e315e",
        )
        self.assertEqual(
            second["attempts"][-1]["last"],
            "4d4a1bf16a7b07c7b9b6dbc38c491a25691301f662f6067eec7875b69dec9f2f",
        )
        self.assertGreaterEqual(len(out["rejected"]), 30)
        for f in ("metrics.jsonl", "reward_samples.jsonl"):
            self.assertIn("chain mismatch", out["rejected"][f + " rewrite"])

    def test_retained_file_tree_on_two_synthetic_snapshots(self):
        """Only the disposable snapshots are built here. Both runs are writer bytes."""
        full = document(self.pilot / "register.json")
        subset = dict(full, attempts=full["attempts"][:2], count=2)
        with TemporaryDirectory(prefix="SYNTHETIC-progression-") as tmp:
            root = Path(tmp)
            current = root / "evidence" / "stage2"
            copytree(self.pilot / "external", current)
            previous = None
            for i, reg in enumerate((subset, full), 1):
                rid = c.digest(reg)
                meta = dict(sequence=i, register_id=rid, previous_snapshot_id=previous)
                folder = root / "evidence" / "registers" / rid
                for row in reg["attempts"]:
                    cell = Path(row["cell_id"]) / f"{row['ordinal']:06d}"
                    copytree(current / cell, folder / "external" / cell)
                (folder / "register.json").write_bytes(encode(reg))
                previous = c.digest(meta)
                (folder / "snapshot.json").write_bytes(encode(meta))
            archive, entries = read_snapshots(root, previous)
            _, reg, terminal = entries[0]
            proof = dict(
                reg,
                register_id=c.digest(subset),
                snapshot_id=archive.ids[c.digest(subset)],
                terminal_id=c.digest(terminal),
            )
            archive.bind(proof, reg, c.digest(terminal))
            with self.assertRaisesRegex(ValueError, "rollback"):
                read_snapshots(root, meta["previous_snapshot_id"])
            with changed(
                current / reg["cell_id"] / "000001" / "job.out",
                b"SYNTHETIC replacement\n",
            ):
                with self.assertRaisesRegex(ValueError, "altered current"):
                    read_snapshots(root, previous)
            old = (
                folder.parent
                / c.digest(subset)
                / "external"
                / reg["cell_id"]
                / "000001"
            )
            with (
                changed(old / "step-001.json", b"{}\n"),
                self.assertRaisesRegex(ValueError, "inventory"),
            ):
                read_snapshots(root, previous)
            # Remove the latest snapshot from the visible chain. The external
            # head must independently disclose the rollback.
            folder.rename(root / "SYNTHETIC-withheld")
            with self.assertRaisesRegex(ValueError, "rollback"):
                read_snapshots(root, previous)

    def test_identity_and_pilot(self):
        reg = self.reg
        self.assertEqual(c.attempt_id(reg), reg["attempt_id"])
        self.assertEqual(c.cell_id(reg["cell"]), reg["cell_id"])
        for fn, fields, obj in (
            (c.attempt_id, c.ATTEMPT, reg),
            (c.cell_id, c.CELL, reg["cell"]),
        ):
            for field in fields:
                bad = deepcopy(obj)
                del bad[field]
                with self.subTest(field=field), self.assertRaises(ValueError):
                    fn(bad)
        protocol = document(self.pilot / "protocol.json")
        for field in ("p1", "grid_pp", "design"):
            bad = dict(protocol, **{field: []})
            with self.assertRaisesRegex(ValueError, "independently"):
                l.phase_check(
                    bad, dict(reg["cell"], protocol_id=c.digest(bad)), True, True
                )
        with self.assertRaisesRegex(ValueError, "phase"):
            l.phase_check(protocol, reg["cell"], False, True)

    def test_two_waves_repeat_and_full_length(self):
        # The extra writer examples test byte-level continuity only. They contain
        # no gate decision or validated I2 beta and cannot authorize a main study.
        for stage in ("G0", "R", "I2", "I1"):
            root = self.base / stage
            path = next((root / "external").glob("*/000002"))
            reg = document(path / "registration.json")
            run = root / "runs" / reg["run_name"]
            links = [document(p) for p in sorted(path.glob("step-*.json"))]
            self.assertEqual(len(links), 16 if stage == "G0" else 144)
            self.assertEqual(
                len(set(x["rewards_sha256"] for x in links)),
                18 if stage == "R" else len(links),
            )

            def verify():
                return c.verify_updates(
                    run,
                    reg["cell"],
                    reg["attempt_id"],
                    c.digest(document(path / "start.json")),
                    links,
                    complete=True,
                    synthetic=True,
                )

            self.assertEqual(verify(), document(path / "end.json")["last"])
            with self.assertRaises(ValueError):
                c.verify_updates(
                    run,
                    reg["cell"],
                    reg["attempt_id"],
                    c.digest(document(path / "start.json")),
                    links,
                    complete=True,
                )
            for i, field in (
                (0, "previous"),
                (7, "checkpoint_sha256"),
                (8, "reward_step"),
                (-1, "metric_sha256"),
            ):
                old = links[i][field]
                links[i][field] = None
                with self.assertRaisesRegex(ValueError, "chain mismatch"):
                    verify()
                links[i][field] = old
            if stage == "I1":
                raw = run / "metrics.jsonl"
                items = list(c.records(raw))
                for row in items[64:]:
                    row["grad_norm"] = 0.125
                with (
                    changed(raw, b"".join(map(encode, items))),
                    self.assertRaisesRegex(ValueError, "at 65"),
                ):
                    verify()
            links.pop()
            with self.assertRaisesRegex(ValueError, "chain length"):
                verify()

    def test_early_batch_and_failure_review(self):
        p = self.path
        acct = p / "terminal.sacct"
        before = acct.read_bytes()
        early = b"91002.batch||COMPLETED|0:0|2024-01-01T00:00:25|2024-01-01T00:00:29\n"
        with (
            changed(acct, before + early),
            self.assertRaisesRegex(ValueError, "relaunched"),
        ):
            l.allocations(p, self.reg)
        failure = p.parent / "000001"
        reg = document(failure / "registration.json")
        terminal = document(failure / "terminal.json")
        _, _, parents, batches = l.allocations(failure, reg)
        review = failure / "review.json"
        for bad in (
            dict(allocated_seconds=0),
            dict(last_step=True),
            dict(released=False),
            dict(queue_clear=False),
            dict(unchanged_definition=False),
            dict(cause="low_gain"),
            dict(reviewed_ns=1),
        ):
            with (
                changed(review, encode(dict(document(review), **bad))),
                self.assertRaises(ValueError),
            ):
                l.review_failure(failure, reg, terminal, parents, batches, 0)

    def test_independent_card_checks_even_with_changed_hashes(self):
        # An attacker can replace the local inventory, but the semantics must
        # still reject even a separately hashed copy with a duplicate PID.
        p = self.path
        proc = p / "process.json"
        term = p / "terminal.json"
        for field, value in (
            ("device", "1"),
            ("pid", 301),
            ("partition", "c12m85-a100-1"),
        ):
            with (
                self.subTest(field=field),
                changed(proc, encode(dict(document(proc), **{field: value}))),
            ):
                payload = document(term)
                payload["evidence"][proc.name] = c.file_hash(proc)
                with (
                    changed(term, encode(payload)),
                    self_signed(self.pilot) as bad_pin,
                    self.assertRaisesRegex(ValueError, "conflicting shared"),
                ):
                    l.table(self.pilot, bad_pin)

    def test_zero_requeues_without_rewriting_billing(self):
        path = self.path
        acct = path / "terminal.sacct"
        with changed(acct, b"".join(acct.read_bytes().splitlines(keepends=True)[1:])):
            job, raw, parents, batches = l.allocations(path, self.reg)
            self.assertEqual(len(parents), 1)
            l.check_allocations(raw, job, 0)
            with self.assertRaisesRegex(ValueError, "restarts"):
                l.process_evidence(path, self.reg, job, parents, batches)

    def test_wrong_replacement_for_technical_failure(self):
        folder = self.path.parent / "000001"
        raw = folder / "terminal.sacct"
        for status in (b"COMPLETED", b"FAILED", b"REQUEUED", b"UNKNOWN"):
            with changed(raw, raw.read_bytes().replace(b"BOOT_FAIL", status)):
                reg = document(folder / "registration.json")
                _, _, parents, batches = l.allocations(folder, reg)
                with self.assertRaises(ValueError):
                    l.review_failure(
                        folder,
                        reg,
                        document(folder / "terminal.json"),
                        parents,
                        batches,
                        0,
                    )
