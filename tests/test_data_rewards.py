import json
import unittest
from pathlib import Path

from cascade.data import BenchmarkIndex, HOLDOUT_SIZE, MATH_SUFFIX, VALIDATION_SIZE, _prompt_key, _split, _split_ids
from cascade.if_adapter import normalize_label
from cascade.rewards import last_boxed, score_if, score_math

AUDIT = Path(__file__).resolve().parents[1] / "docs" / "audit"


class DataTests(unittest.TestCase):
    def test_disjoint_deterministic_splits(self):
        rows = [(f"Prompt {i}", "gold") for i in range(500)]
        rows.extend([("PROMPT 0", "gold"), ("Prompt 1 ", "conflicting gold")])
        index = BenchmarkIndex([("ifeval", "1", "Prompt 3")])
        splits, report = _split(rows, "if", index)
        self.assertEqual((splits, report), _split(rows, "if", index))
        self.assertEqual(len(splits["holdout"]), HOLDOUT_SIZE)
        self.assertEqual(len(splits["validation"]), VALIDATION_SIZE)
        self.assertEqual(len(splits["train"]), 42)
        keys = [_prompt_key(row["prompt"]) for split in splits.values() for row in split]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertNotIn(_prompt_key("Prompt 1"), keys)
        self.assertNotIn(_prompt_key("Prompt 3"), keys)
        self.assertEqual(report["benchmark_exclusions"][0]["matches"][0]["match"], "exact")
        ids, overlaps = _split_ids({"if": (splits, report)})
        self.assertEqual(len(ids["if_validation.jsonl"]), 200)
        self.assertEqual(len(overlaps), 3)
        self.assertEqual(set(overlaps.values()), {0})
        with self.assertRaisesRegex(ValueError, "overlap across splits"):
            _split_ids({"if": (splits, report), "math": (splits, report)})

    def test_benchmark_index_exact_near_contained_and_unrelated(self):
        math = "A train leaves the station at six in the morning and travels at 80 kilometers per hour. How far does it travel by noon?"
        instruction = "Write a short note about your favorite vacation. Explain what you learned on the trip and include a title and a numbered list."
        index = BenchmarkIndex([
            ("math500", "math/1", math + MATH_SUFFIX),
            ("ifeval", "27", instruction),
            ("ifbench", "56", "Use three named sections to explain the life cycle of a deciduous tree."),
        ])
        cases = [
            (math.upper(), "math500", "exact"),
            (math.replace("80", "81"), "math500", "near"),
            ("Write your answer in French. " + instruction, "ifeval", "contained"),
            ("Use three named sections to explain the life cycle of a deciduous tree. ", "ifbench", "exact"),
        ]
        for prompt, benchmark, kind in cases:
            with self.subTest(prompt=prompt):
                self.assertEqual(
                    [(item["benchmark"], item["match"]) for item in index.matches(_prompt_key(prompt))],
                    [(benchmark, kind)],
                )
        self.assertEqual(index.matches(_prompt_key("A different question about a train crossing a bridge.")), [])


class RewardTests(unittest.TestCase):
    def test_repeat_prompt_uses_base_request(self):
        constraint = "First repeat the request, then answer."
        source = {"func_name": "validate_repeat_prompt", "original_prompt": f"Name a color. {constraint}"}
        target = json.dumps(normalize_label(source, constraint))
        self.assertEqual(score_if("Name a color.\nBlue.", target), 1.0)
        self.assertEqual(score_if("Name a color.", target), 0.0)
        self.assertEqual(score_if("name a color.\nBlue.", target), 0.0)

    def test_if_target_specific_controls(self):
        cases = [
            ("validate_choice", {"options": "yes/no/maybe"}, "yesterday"),
            ("validate_choice", {"options": "a), b), c), d)"}, "a), b)"),
            ("validate_json_format", {}, '{"item":NaN}'),
            ("validate_json_format", {}, 'Here is the JSON {"item":1}'),
            ("validate_highlighted_sections", {"N": 2}, "****"),
            ("validate_two_responses", {}, "Good morning.******"),
            ("validate_sections", {"N": 2, "section_splitter": "Part:"}, "Part: 1\nA\nPart: 3\nB"),
            ("verify_keyword_frequency", {"word": "a", "N": 1}, "alpha"),
            ("verify_paragraph_count", {"N": 2}, "One trailing divider * * *"),
            ("verify_postscript", {"postscript_marker": "PS:"}, "PS: first line\nFollowed by body."),
        ]
        for name, args, answer in cases:
            with self.subTest(name=name, answer=answer):
                self.assertEqual(score_if(answer, json.dumps({"func_name": name, **args})), 0.0)
        self.assertEqual(score_if("<think>not the answer</think>", '{"func_name":"validate_no_commas"}'), 0.0)
        self.assertEqual(score_if("some text", "malformed"), 0.0)

    def test_final_box_and_symbolic_verification(self):
        self.assertEqual(last_boxed(r"\boxed{ \frac{2}{4} }"), r"\frac{2}{4}")
        self.assertEqual(last_boxed(r"\boxed{\{1,2\}}"), r"\{1,2\}")
        self.assertEqual(score_math(r"<think>\boxed{9}</think> \boxed{\frac{2}{4}}.", "0.5"), 1.0)
        self.assertEqual(score_math(r"\fbox{\sqrt{8}}", r"2\sqrt{2}"), 1.0)
        self.assertEqual(score_math(r"\boxed{2}, then \boxed{3}", "2"), 0.0)
        self.assertEqual(score_math(r"\boxed{2}, then \boxed{", "2"), 0.0)
        self.assertEqual(score_math(r"<think>\boxed{2}</think> 2", "2"), 0.0)
        self.assertEqual(score_math(r"\boxed{1,2,3}", "2"), 0.0)
        self.assertEqual(score_math("2", "2"), 0.0)

    def test_hand_checked_audits(self):
        for domain, scorer in (("if", score_if), ("math", score_math)):
            for kind, expected in (("rewards", 1.0), ("controls", 0.0)):
                with (AUDIT / f"{domain}_{kind}.jsonl").open(encoding="utf-8") as file:
                    fixtures = [json.loads(line) for line in file]
                if kind == "rewards":
                    self.assertEqual(len({row["prompt_id"] for row in fixtures}), 50)
                else:
                    self.assertEqual({row["case_type"] for row in fixtures}, {"negative", "invalid"})
                for row in fixtures:
                    with self.subTest(domain=domain, kind=kind, split_line=row["split_line"]):
                        self.assertTrue(row["manual_reasoning"])
                        self.assertEqual(row["expected_reward"], expected)
                        self.assertEqual(row["observed_reward"], expected)
                        self.assertEqual(scorer(row["completion"], row["target"]), expected)


if __name__ == "__main__":
    unittest.main()
