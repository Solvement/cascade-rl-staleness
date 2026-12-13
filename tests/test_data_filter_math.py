import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from cascade.data import _write_rows, prompt_id
from cascade.eval_assets import read_jsonl
from cascade.filter_math import _seed, filter_rows


class FakeTokenizer:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking, chat_template):
        assert tokenize and add_generation_prompt and not enable_thinking
        return [int(messages[0]["content"].split()[-1])]


class FakeEngine:
    tokenizer = FakeTokenizer()

    def __init__(self, fail_at=None):
        self.fail_at = fail_at
        self.generated = []

    def generate(self, inputs, *, max_tokens, temperature, n, seeds):
        assert (max_tokens, temperature, n) == (64, 1.0, 4)
        outputs = []
        for [index], seed in zip(inputs, seeds, strict=True):
            self.generated.append(index)
            if index == self.fail_at:
                raise RuntimeError("simulated interruption")
            assert seed == _seed(42, prompt_id(f"Problem {index}"))
            outputs.append(SimpleNamespace(outputs=[
                SimpleNamespace(index=i, text=r"\boxed{2}" if i < index else r"\boxed{9}", token_ids=[0, 1])
                for i in reversed(range(n))
            ]))
        return outputs


class MathFilterTests(unittest.TestCase):
    def test_batch_commit_pilot_resume_and_republish(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            data, output = root / "input.jsonl", root / "filtered.jsonl"
            rows = [{"prompt": f"Problem {i}", "target": "2"} for i in range(5)]
            _write_rows(data, rows)
            identity = {"max_new_tokens": 64, "seed": 42}

            first = FakeEngine(fail_at=3)
            with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                filter_rows(data, output, identity, lambda: first, limit=None, batch_size=2)
            self.assertEqual(first.generated, [0, 1, 2, 3])
            self.assertFalse(output.exists())

            pilot = FakeEngine()
            summary = filter_rows(data, output, identity, lambda: pilot, limit=3, batch_size=2)
            self.assertEqual(pilot.generated, [2])
            self.assertFalse(summary["full_input_processed"])
            self.assertEqual(read_jsonl(output), rows[1:3])

            resumed = FakeEngine()
            summary = filter_rows(data, output, identity, lambda: resumed, limit=None, batch_size=2)
            self.assertEqual(resumed.generated, [3, 4])
            self.assertTrue(summary["full_input_processed"])
            self.assertEqual(summary["pass_counts"], dict.fromkeys(range(5), 1))
            self.assertEqual(summary["profile"]["completion_tokens"], 40)
            self.assertGreater(summary["profile"]["generation_tokens_per_second"], 0)
            self.assertEqual(read_jsonl(output), rows[1:4])
            decisions = read_jsonl(output.with_suffix(".decisions.jsonl"))
            self.assertEqual([item["id"] for item in decisions], [prompt_id(row["prompt"]) for row in rows])
            self.assertEqual([item["keep"] for item in decisions], [False, True, True, True, False])
            self.assertEqual(decisions[2]["rewards"], [1.0, 1.0, 0.0, 0.0])

            output.unlink()
            filter_rows(data, output, identity, lambda: self.fail("loaded model for already committed rows"),
                        limit=None, batch_size=2)
            self.assertEqual(read_jsonl(output), rows[1:4])
            with self.assertRaisesRegex(ValueError, "different input, model, or sampling settings"):
                filter_rows(data, output, {**identity, "seed": 43}, FakeEngine, limit=None, batch_size=2)
            with self.assertRaisesRegex(ValueError, "below the number"):
                filter_rows(data, output, identity, FakeEngine, limit=2, batch_size=2)
            self.assertEqual(json.loads(output.with_suffix(".summary.json").read_text())["kept_rows"], 3)

    def test_rejects_unknown_output_and_duplicate_prompts(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            data, output = root / "input.jsonl", root / "filtered.jsonl"
            row = {"prompt": "Problem 1", "target": "2"}
            _write_rows(data, [row])
            _write_rows(output, [row])
            with self.assertRaisesRegex(ValueError, "already exists"):
                filter_rows(data, output, {}, FakeEngine, limit=None, batch_size=2)
            _write_rows(data, [row, {**row, "prompt": "PROBLEM 1"}])
            with self.assertRaisesRegex(ValueError, "duplicate normalized prompts"):
                filter_rows(data, output, {}, FakeEngine, limit=None, batch_size=2)
