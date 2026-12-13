"""SYNTHETIC B0 recovery with hand-counted cells, independent of E0 scoring."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from .b0 import b0, load_cells


def campaign():
    # Each key has 4/8 baseline successes. RLHF exchanges 2 wins for 1.
    # IFRL is perfect. MathRL loses 1 seed only on the first prompt.
    for stage in ("SFT", "RLHF", "IFRL", "MathRL"):
        for key in range(541):
            for sample in range(8):
                correct = {
                    "SFT": sample < 4,
                    "RLHF": 2 <= sample < 5,
                    "IFRL": True,
                    "MathRL": key != 0 or sample != 7,
                }[stage]
                yield dict(
                    stage=stage,
                    key=key,
                    seed=1101 + sample,
                    mode="sample",
                    correct=correct,
                    truncated=sample == 0,
                )
            yield dict(
                stage=stage,
                key=key,
                seed=None,
                mode="greedy",
                correct=stage == "RLHF",
                truncated=False,
            )


class SyntheticB0(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory(prefix="SYNTHETIC-B0-")
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "SYNTHETIC.json"
        self.doc = dict(
            kind="SYNTHETIC",
            schema="cascade-b0-1",
            timing_only=False,
            prompt_keys=list(reversed(range(541))),
            metric="ifeval_prompt_strict",
            stages={
                stage: dict(revision="fake", tokenizer_sha256="a" * 64)
                for stage in ("SFT", "RLHF", "IFRL", "MathRL")
            },
            traces="SYNTHETIC.jsonl",
        )
        self.path.write_text(json.dumps(self.doc), encoding="utf-8")

    def write(self, rows):
        with self.path.with_suffix(".jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row) + "\n")

    def test_full_grid_and_paired_changes(self):
        self.write(reversed(list(campaign())))
        out = json.loads(
            subprocess.check_output(
                [sys.executable, "-m", "analysis", "--b0", self.path]
            )
        )
        self.assertEqual(out["kind"], "SYNTHETIC")
        sample, greedy = out["sample"], out["greedy"]
        self.assertEqual((sample["cells"], greedy["cells"]), (17312, 2164))
        self.assertEqual(len(sample["pairs"]), 6)
        for stage, ref, score in zip(
            ("SFT", "RLHF", "IFRL", "MathRL"),
            (70.8, 50.1, 90.4, 92.1),
            (50, 37.5, 100, 100 * 4327 / 4328),
        ):
            record = sample["stages"][stage]
            self.assertAlmostEqual(record["accuracy_pct"], score)
            self.assertAlmostEqual(record["deviation_pp"], score - ref)
            self.assertAlmostEqual(record["absolute_deviation_pp"], abs(score - ref))
            self.assertTrue(record["over_two_points"])
            self.assertEqual(record["truncated"], 541)
        first, last = sample["pairs"][0], sample["pairs"][-1]
        self.assertEqual(
            first["paired_cell_transitions"],
            {"00": 1623, "01": 541, "10": 1082, "11": 1082},
        )
        self.assertEqual(first["prompts_down"], 541)
        self.assertEqual(first["mean_change_pp"], -12.5)
        self.assertEqual(last["by_prompt_change_pp"]["0"], -12.5)
        self.assertEqual(last["prompts_tied"], 540)
        self.assertAlmostEqual(last["mean_change_pp"], -100 / 4328)
        self.assertEqual(greedy["pairs"][0]["paired_cell_transitions"]["01"], 541)
        self.assertEqual(greedy["stages"]["SFT"]["accuracy_pct"], 0)
        self.assertNotIn("reference_pct", greedy["stages"]["SFT"])

    def test_no_greedy_and_close_to_reference(self):
        rows = [r for r in campaign() if r["mode"] == "sample"]
        for i, r in enumerate(rows[:4328]):
            r["correct"] = i < 3064
        self.write(rows)
        out = b0(self.path)
        self.assertIsNone(out["greedy"])
        self.assertFalse(out["sample"]["stages"]["SFT"]["over_two_points"])

    def test_explicit_greedy_only_is_separate(self):
        greedy = [r for r in campaign() if r["mode"] == "greedy"]
        self.write(greedy)
        with self.assertRaisesRegex(ValueError, "missing cell"):
            b0(self.path)
        self.doc["counts"] = {"sample": 0, "greedy": 2164}
        self.path.write_text(json.dumps(self.doc), encoding="utf-8")
        result = b0(self.path)
        self.assertIsNone(result["sample"])
        self.assertFalse(result["sample_seeds"])
        self.assertEqual(result["greedy"]["cells"], 2164)
        self.assertNotIn("reference_pct", result["greedy"]["stages"]["SFT"])
        self.write(greedy[:-1])
        with self.assertRaisesRegex(ValueError, "coverage"):
            b0(self.path)

    def test_missing_or_duplicate_even_if_counts_match(self):
        rows = list(campaign())
        for partial in (rows[1:], rows[:-1]):
            self.write(partial)
            with self.assertRaisesRegex(ValueError, "missing cell"):
                b0(self.path)
        self.write([rows[1], *rows[1:]])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            b0(self.path)

    def test_wrong_roster_and_timing(self):
        for override in (
            dict(timing_only=True),
            dict(prompt_keys=[0] * 541),
            dict(prompt_keys=list(range(32))),
            dict(metric="instruction_accuracy"),
        ):
            self.path.write_text(
                json.dumps(dict(self.doc, **override)), encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                b0(self.path)
        row = next(campaign())
        for patch in (
            dict(key=True),
            dict(key=541),
            dict(stage="unknown"),
            dict(seed=1100),
            dict(mode="greedy"),
            dict(correct=1),
            dict(instruction_correct=[False]),
            dict(timing_only=True),
            dict(truncated=1),
        ):
            with self.assertRaises(ValueError):
                load_cells([dict(row, **patch)], set(range(541)))
        del row["correct"]
        with self.assertRaisesRegex(ValueError, "strict prompt"):
            load_cells([row], {0})
