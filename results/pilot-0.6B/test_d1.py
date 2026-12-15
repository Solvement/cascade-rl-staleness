"""Small regression tests for the public D1 tables and acquisition boundary."""
import json
import unittest
from contextlib import redirect_stdout
from io import StringIO

import recompute_d1 as d1


class TestD1(unittest.TestCase):
    def setUp(self):
        self.rows = d1.table("d1-cells.csv")
        self.repeat = json.loads((d1.HERE / "cross-gpu-base.json").read_bytes())
        self.meta = json.loads((d1.HERE / "d1-checks.json").read_bytes())

    def evaluate(self):
        with redirect_stdout(StringIO()):
            return d1.evaluate(self.rows, self.repeat, self.meta["gate"])

    def test_gate(self):
        self.assertFalse(d1.gate(310, 337))
        self.assertTrue(d1.gate(310, 338))
        for bad in (-1, True, 542, 338.5):
            with self.assertRaises(ValueError):
                d1.gate(310, bad)

    def test_margins(self):
        self.assertEqual(self.evaluate(), {
            "ifeval": (178, 53, 41, 269), "ifbench": (238, 10, 8, 44),
            "math500": (191, 42, 61, 206), "gsm8k": (1142, 38, 127, 12),
            "mmlu_redux": (296, 4, 0, 0)})
        self.assertIs(self.meta["gate"]["passed"], False)

    def test_format_partition(self):
        gsm = [r for r in self.rows if r["task"] == "gsm8k"]
        self.assertEqual([d1.gain([r for r in gsm if r["parsed_bits"] == b])
                          for b in d1.BITS], [0, 34, -108, -15])
        self.assertEqual(d1.cells([r for r in gsm if r["cap_bits"] == "00"])[2], 126)

    def test_invalid_parse(self):
        next(r for r in self.rows if r["task"] == "gsm8k" and
             r["pass_bits"] == "11")["parsed_bits"] = "00"
        with self.assertRaises(ValueError):
            self.evaluate()

    def test_missing_or_duplicate(self):
        row = self.rows.pop()
        with self.assertRaises(ValueError):
            self.evaluate()
        self.rows.extend([row, row])
        with self.assertRaises(ValueError):
            self.evaluate()

    def test_gate_flag(self):
        self.meta["gate"]["passed"] = 0
        with self.assertRaises(ValueError):
            self.evaluate()

    def test_training(self):
        rows = d1.table("d1-steps.csv")
        with redirect_stdout(StringIO()):
            d1.training(rows, self.meta)
        self.assertEqual(sum(int(r["tokens"]) for r in rows), 1471450)
        self.assertEqual(sum(int(r["rewarded"]) for r in rows), 3178)
        self.assertEqual(sum(int(r["mixed_groups"]) for r in rows), 276)
        with self.assertRaises(ValueError):
            d1.training(rows[:-1], self.meta)


if __name__ == "__main__":
    unittest.main()
