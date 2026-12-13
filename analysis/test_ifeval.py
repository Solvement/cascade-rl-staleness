"""SYNTHETIC e440 only. No retained prompts, answers or experiment credentials."""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import random
from string import ascii_letters
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from . import b0, ifeval, panels
from .formal import check_panel
from .test_e0 import write

PIN = sha256(b"SYNTHETIC scorer").hexdigest()
OTHER = sha256(b"SYNTHETIC different scorer").hexdigest()


def diagnostic_protocol():
    revision = "4f8b1d34ffe4f6440b4ed5a14af16b22699e8546"
    return dict(
        schema="cascade-ifeval-e440-v1",
        google_revision=revision,
        rule_sha256="e4ca5ed25d2b69d2568be3a3746f48d328ceab14fd76da7a7a5131df583f8af8",
        draws_sha256="ee72239b9c2178ec7df32f87d6d1d5e1bf1100d3609addceb4d5842f1ec58686",
        draws=[
            dict(
                key=k,
                prompt_position_one_based=p,
                instruction_position_one_based=i,
                sha256=sha256(f"{revision}|{k}".encode()).hexdigest(),
                raw_choice=r,
                letter=r.lower(),
            )
            for k, p, i, r in ((1122, 20, 2, "t"), (1129, 23, 1, "V"))
        ],
        roster_sha256=panels.FROZEN["benchmarks"]["ifeval"]["sha256"],
        checker_sha256={
            k: v
            for k, v in panels.FROZEN["scorers"].items()
            if "instruction_following_eval/" in k
        },
        system="Windows",
        python="SYNTHETIC",
        implementation="CPython",
        machine="SYNTHETIC",
        langdetect_seed=0,
        dependencies=dict.fromkeys(
            ("nltk", "langdetect", "absl-py", "immutabledict"), "SYNTHETIC"
        ),
        wrapper_sha256=PIN,
        fixture="SYNTHETIC",
    )


def observation(key, answer, bits, previous, *, sample=False):
    raw = "π</think> " + answer + "\n"
    row = dict(key=key, correct=all(previous), instruction_correct=previous)
    if sample:
        row.update(
            raw_response=raw,
            response=answer,
            stage="SFT",
            mode="sample",
            seed=1101,
            truncated=False,
        )
    else:
        row.update(response=raw, answer=answer)
    return dict(
        row,
        ifeval_protocol_id=PIN,
        first_verdict=dict(correct=row["correct"], instruction_correct=previous),
        original_row_sha256=ifeval.digest(row),
        raw_response_sha256=sha256(raw.encode()).hexdigest(),
        changed_instructions=[
            i + 1 for i, (a, b) in enumerate(zip(previous, bits, strict=True)) if a != b
        ],
        **({"original_batch_sha256": OTHER} if sample else {}),
        correct=all(bits),
        instruction_correct=bits,
    )


class SyntheticScoring(TestCase):
    def test_diagnostic_archive_and_replay_receipts(self):
        with TemporaryDirectory(prefix="SYNTHETIC-") as d:
            root = Path(d)
            panel = root / "checked"
            old = root / "originals"
            panel.mkdir()
            old.mkdir()
            pin = root / "trusted.json"
            spec = diagnostic_protocol()
            key = ifeval.digest(spec)
            pin.write_bytes(ifeval.canonical(spec))
            sidecar = panel / "ifeval_protocol.json"
            sidecar.write_bytes(pin.read_bytes())
            self.assertEqual(ifeval.frozen(pin, panel, diagnostic=True), key)
            with self.assertRaises(ValueError):
                ifeval.frozen(pin, panel)
            with self.assertRaises(ValueError):
                ifeval.frozen(sidecar, panel, diagnostic=True)
            # A different Linux configuration cannot become e456 by relabeling it.
            other_linux = {**spec, "system": "Linux"}
            del other_linux["fixture"]
            pin.write_bytes(ifeval.canonical(other_linux))
            with self.assertRaises(ValueError):
                ifeval.frozen(pin, panel)
            for bad in (
                dict(spec, langdetect_seed=False),
                dict(spec, draws=spec["draws"][::-1]),
                dict(spec, checker_sha256={}),
                dict(spec, roster_sha256=OTHER),
            ):
                pin.write_bytes(ifeval.canonical(bad))
                with self.assertRaises(ValueError):
                    ifeval.frozen(pin, panel, diagnostic=True)
            pin.write_bytes(sidecar.read_bytes())
            write(old / "summary.json", {"model_id": OTHER})
            oldrows, rows = [], []
            for i in range(541):
                k = (1122, 1129)[i] if i < 2 else i
                bits = [False, False] if i < 293 else [False]
                row = observation(k, "SYNTHETIC", bits, bits)
                row[ifeval.ID] = key
                original = {
                    k: row[k]
                    for k in (
                        "key",
                        "response",
                        "answer",
                        "correct",
                        "instruction_correct",
                    )
                }
                oldrows.append(ifeval.canonical(original))
                rows.append(ifeval.canonical(row))
            for folder, content in ((old, oldrows), (panel, rows)):
                (folder / "traces.jsonl").write_bytes(b"\n".join(content) + b"\n")
            summary = panel / "summary.json"
            trace = b0.file_hash(panel / "traces.jsonl")
            proof = dict(
                schema="ifeval-replay-e440-v1",
                ifeval_protocol_id=key,
                traces_sha256=trace,
                prompts=541,
                instructions=834,
            )
            totals = dict(
                n=541,
                correct=0,
                original_correct=0,
                changed_bits=0,
                changed_prompts=0,
                instructions=834,
                instructions_passed=0,
            )
            doc = dict(
                schema="ifeval-e440-archive-v1",
                kind="DIAGNOSTIC",
                mode="base",
                diagnostic_only=True,
                source_job="76450",
                model_id=OTHER,
                counts={"greedy": 541},
                totals={"76450": {"greedy": totals}},
                ifeval_protocol_id=key,
                ifeval_replay=proof,
                traces_sha256=trace,
                original_traces_sha256=b0.file_hash(old / "traces.jsonl"),
                original_summary_sha256=b0.file_hash(old / "summary.json"),
            )
            with patch.multiple(
                b0,
                BASE_TRACE=doc["original_traces_sha256"],
                BASE_SUMMARY=doc["original_summary_sha256"],
            ):
                write(summary, doc)
                verified = b0.rescore(summary, old, pin)
                self.assertEqual(verified["kind"], "DIAGNOSTIC")
                self.assertEqual(verified["changes"], [])
                self.assertTrue(verified["producer_totals_verified"])
                early = {k: v for k, v in doc.items() if k != "totals"}
                write(summary, early)
                self.assertFalse(
                    b0.rescore(summary, old, pin)["producer_totals_verified"]
                )
                write(summary, dict(early, kind="EXPERIMENT", diagnostic_only=False))
                with (
                    patch.object(ifeval, "frozen", return_value=key),
                    self.assertRaisesRegex(ValueError, "totals"),
                ):
                    b0.rescore(summary, old, pin)
                for target, k, v in (
                    (doc, ifeval.ID, OTHER),
                    (doc, ifeval.REPLAY, None),
                    (doc, "original_traces_sha256", OTHER),
                    (doc, "diagnostic_only", False),
                    (doc, "twin", "Full-2"),
                    (proof, "prompts", 540),
                    (proof, "instructions", 833),
                    (proof, "traces_sha256", OTHER),
                    (proof, ifeval.ID, OTHER),
                    (totals, "changed_bits", 1),
                ):
                    with patch.dict(target, {k: v}), self.assertRaises(ValueError):
                        write(summary, doc)
                        b0.rescore(summary, old, pin)
                write(summary, doc)
                sidecar.write_bytes(pin.read_bytes() + b"\n")
                with self.assertRaisesRegex(ValueError, "protocol file"):
                    b0.rescore(summary, old, pin)

    def test_independent_seed_and_order(self):
        state = random.getstate()
        for key, hex_digest, raw in (
            (
                1122,
                "a79b6f3121155483a6e5ffde4d84352990a0d75856f252ee6faa407982e016ae",
                "t",
            ),
            (
                1129,
                "3312a0b697ae7bc6a3d075b010769d93dfb1167688416ca56ba382a7f642d65f",
                "V",
            ),
        ):
            data = f"4f8b1d34ffe4f6440b4ed5a14af16b22699e8546|{key}".encode("ascii")
            self.assertEqual(len(data), 45)
            self.assertEqual(sha256(data).hexdigest(), hex_digest)
            fresh = random.Random(
                int.from_bytes(sha256(data).digest(), "big", signed=False)
            )
            self.assertEqual(fresh.choice(list(ascii_letters)), raw)
            self.assertEqual(ifeval.KEYS[key][2], raw.lower())
        self.assertEqual(random.getstate(), state)
        self.assertEqual(
            ifeval.digest({"π": "é"}), sha256('{"π":"é"}'.encode()).hexdigest()
        )

    def test_preserve_first_verdict_and_raw_utf8(self):
        for sample in (False, True):
            row = observation(1122, "TtTT", [True, True], [True, False], sample=sample)
            self.assertEqual(
                ifeval.check_row(row, PIN, b0=sample), ("TtTT", [True, True])
            )
            for key in (
                "first_verdict",
                "original_row_sha256",
                "raw_response_sha256",
                "changed_instructions",
                ifeval.ID,
            ):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    ifeval.check_row(
                        {k: v for k, v in row.items() if k != key}, PIN, b0=sample
                    )
                with self.assertRaises(ValueError):
                    ifeval.check_row(dict(row, **{key: OTHER}), PIN, b0=sample)
        for wrong in (
            observation(1122, "####", [True, True], [True, False]),
            observation(1129, "VVVVV!", [True, True], [False, True]),
            observation(1129, "vvvvvv", [True, True], [False, False]),
            observation(77, "ok", [True], [False]),
        ):
            with self.assertRaises(ValueError):
                ifeval.check_row(wrong, PIN)
        # An unchanged strict failure still requires every instruction bit.
        item = observation(1129, "vvvvvv", [False, False], [False, False], sample=True)
        with self.assertRaisesRegex(ValueError, "frequency"):
            ifeval.check_row(item, PIN, b0=True)

    def test_shared_letters_across_seeds_and_stages(self):
        obs = {}
        for s in b0.SAMPLES:
            obs[1122, s] = ("tttt", [True, True])
            obs[1129, s] = ("!!!!!!", [False, True])
        values, literal = ifeval.alternatives(2985, obs, b0.SAMPLES)
        self.assertEqual((values.count(2977), values.count(2985)), (650, 26))
        self.assertEqual(literal, 2985)
        with self.assertRaises(ValueError):
            ifeval.alternatives(2985, dict(list(obs.items())[1:]), b0.SAMPLES)
        report = dict(
            stages={
                k: dict(correct=n, n=4328, over_two_points=flag)
                for k, n, flag in (("SFT", 2985, False), ("RLHF", 2978, True))
            },
            pairs=[{"from": "SFT", "to": "RLHF"}],
        )
        b0.sensitivity(
            report, {("sample", s): obs for s in report["stages"]}, "sample", b0.SAMPLES
        )
        self.assertEqual(
            report["stages"]["SFT"]["letter_sensitivity"]["reference_flag_flips"], 650
        )
        self.assertEqual(
            report["pairs"][0]["letter_sensitivity"],
            dict(n=4328, min_delta=-7, max_delta=-7, literal_delta=-7),
        )

    def test_rescoring_requires_originals_even_if_claims_are_rehashed(self):
        row = observation(1122, "tttt", [True, True], [True, False])
        old = dict(
            key=1122,
            response=row["response"],
            answer="tttt",
            instruction_correct=[True, False],
            correct=False,
        )
        ifeval.check_row(row, PIN, original=old)
        stripped = {
            k: v
            for k, v in row.items()
            if k not in ("first_verdict", "original_row_sha256")
        }
        with self.assertRaisesRegex(ValueError, "original IFEval"):
            ifeval.check_row(stripped, PIN, original=old)
        with self.assertRaisesRegex(ValueError, "original row"):
            ifeval.check_row(
                observation(1122, "tttt", [True, True], [True, True]), PIN, original=old
            )

        def greedy(previous):
            initial = dict(
                kind="EXPERIMENT",
                campaign_id=OTHER,
                raw_response="tttt",
                response="tttt",
                key=1122,
                stage="IFRL",
                mode="greedy",
                seed=None,
                truncated=False,
                instruction_correct=[True, previous],
                correct=previous,
            )
            return dict(
                initial,
                ifeval_protocol_id=PIN,
                original_row_sha256=ifeval.digest(initial),
                raw_response_sha256=sha256(b"tttt").hexdigest(),
                first_verdict=dict(
                    correct=previous, instruction_correct=[True, previous]
                ),
                original_batch_sha256=OTHER,
                changed_instructions=[] if previous else [2],
                instruction_correct=[True, True],
                correct=True,
            )

        first = greedy(False)
        anchor = ifeval.digest([first["original_row_sha256"]])
        with patch.object(b0, "GREEDY_ORIGINALS", anchor):

            def load(item):
                return b0.load_cells(
                    [(item, None)], {1122}, expected=PIN, campaign=OTHER
                )

            self.assertEqual(len(load(first)["greedy"]), 1)
            for bad in (
                greedy(True),
                dict(first, kind="SYNTHETIC"),
                dict(first, ifeval_protocol_id=OTHER),
                {
                    k: v
                    for k, v in first.items()
                    if k not in ("first_verdict", "original_row_sha256")
                },
            ):
                with self.assertRaises(ValueError):
                    load(bad)

    def test_paired_s1_boundary_and_other_constraint(self):
        # The strict 5 pp gate at n=541 requires 28 additional correct prompts.
        base = {
            (1122, None): ("tttt", [True, True]),
            (1129, None): ("vvvvvv", [True, False]),
        }
        same = deepcopy(base)
        same[1129, None] = ("vvvvvv", [True, True])
        low, _ = ifeval.alternatives(372, base, (None,))
        high, _ = ifeval.alternatives(400, same, (None,))
        self.assertEqual(sum(b - a >= 28 for a, b in zip(low, high)), 26)
        self.assertEqual(sum(b - a == 27 for a, b in zip(low, high)), 650)

    def test_anchor_and_nonformal_twin(self):
        with TemporaryDirectory(prefix="SYNTHETIC-") as tmp:
            parent = Path(tmp)
            candidate = parent / "candidate"
            doc = dict(
                kind="EXPERIMENT",
                continuity={},
                ifeval_protocol_id=PIN,
                s1=dict(eval_evidence={ifeval.ID: PIN}),
            )
            files = SimpleNamespace(
                ifeval_protocol=parent / "source.json", candidate=candidate
            )
            write(files.ifeval_protocol, dict(kind="SYNTHETIC"))
            with self.assertRaises(ValueError):
                ifeval.check_export(doc, files)
            with patch.object(ifeval, "frozen", return_value=PIN):
                ifeval.check_export(doc, files)
                for field in (doc, doc["s1"]["eval_evidence"]):
                    with (
                        patch.dict(field, {ifeval.ID: OTHER}),
                        self.assertRaises(ValueError),
                    ):
                        ifeval.check_export(doc, files)
            with self.assertRaises(ValueError):
                ifeval.check_export(dict(doc, kind="HISTORICAL"), files)
        for stage in ("G0", "S1", "Full-1", "Full-2"):
            with self.assertRaises(ValueError):
                panels.scope(panels.FULL, 16, stage)
        with self.assertRaisesRegex(ValueError, "mixed IFEval"):
            check_panel(dict(eval_evidence={ifeval.ID: OTHER}), 16, "I1", doc["s1"])
