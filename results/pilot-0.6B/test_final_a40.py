"""CPU tests on the public measurements and synthetic gate counterexamples."""

from contextlib import redirect_stderr, redirect_stdout
import io
from itertools import product
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import recompute_final_a40 as replay


HERE = Path(__file__).parent
SUMMARY = HERE / "timing-final-a40.json"
BASE = HERE / "cross-gpu-base.json"


def cli(mode, path, code):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        status = replay.main([mode, str(path)])
    if status != code or err.getvalue():
        raise AssertionError("unexpected CLI status")
    return json.loads(out.getvalue())


class Timing(unittest.TestCase):
    def setUp(self):
        self.source = replay.load(SUMMARY.read_bytes())

    def test_eight_steps_and_ratios(self):
        report = cli("--summary", SUMMARY, 0)
        for name, mean, peak, mixed, active, hits, tokens, short in (
            ("S1", 41.78861196679645, 15.355621814727783, 21, 7, 0, 91834, 3),
            ("I1-k1-s1", 72.80126207266585, 15.397851467132568, 39, 8, 0, 412981, 24),
            ("I1-k4-s1", 55.90387175051728, 15.418830394744873, 39, 8, 102, 405799, 13),
        ):
            row = report["training"][name]
            self.assertEqual(len(row["step_elapsed_seconds"]), 8)
            self.assertAlmostEqual(row["mean_step_s"], mean)
            self.assertEqual(row["peak_allocated_gib"], peak)
            self.assertEqual(row["mixed_groups"]["fraction"], mixed / 64)
            self.assertEqual(row["steps_with_mixed"]["fraction"], active / 8)
            self.assertEqual(
                row["directional_clip"], dict(count=hits, n=tokens, fraction=hits / tokens)
            )
            self.assertEqual(row["length_truncated"]["fraction"], short / 512)
            self.assertEqual(row["is_cap"]["fraction"], 0)
        self.assertEqual((row["clip_upper_count"], row["clip_lower_count"]), (58, 44))
        self.assertEqual(row["ratio_outside"]["count"], 567)
        self.assertAlmostEqual(row["median_step_s"], 26.718439982039854)

    def test_cost_selection_and_real_admission(self):
        report = replay.timing(self.source)
        f = report["forecast"]
        self.assertAlmostEqual(f["hourly_usd"], 0.59 + 24 / 672)
        self.assertAlmostEqual(f["inferred_initial_s"], 3600.0019578933716)
        self.assertEqual(f["selected"], "sparse_2")
        for k, usd in (
            ("3", 33.631225155482554),
            ("2", 24.307427786148892),
            ("sparse_2", 15.865908863358564),
        ):
            self.assertAlmostEqual(f["plans"][k]["usd"], usd, delta=1e-10)
        parts = f["plans"]["sparse_2"]["components_s"]
        self.assertEqual(parts["close"], 9000)
        self.assertEqual(parts["base_export"] + parts["bind"], 390)
        self.assertAlmostEqual(parts["two_task"], 4 * 1336.014593560039)
        self.assertAlmostEqual(parts["kl"], 9 * 398.5440892050974)
        a = report["base_admission"]
        self.assertTrue(a["allowed"])
        self.assertAlmostEqual(a["buffered_usd"], 4.222664262017724, delta=1e-10)
        self.assertAlmostEqual(a["buffered_usd"], a["recorded_buffered_usd"], delta=1e-10)
        self.assertEqual(report["recorded"]["training_admissions"], 0)
        self.assertTrue(report["recorded"]["stop_requested"])
        self.assertIsNone(report["shutdown_confirmed"])
        self.assertIsNone(report["invoice_usd"])

    def test_synthetic_thresholds_and_non_simultaneous_log_clock(self):
        choices = {"3": 17.5, "2": 16, "sparse_2": 14}
        for key in ("3", "2", "sparse_2"):
            self.assertEqual(replay.choose(choices), key)
            choices[key] = 17.50001
        self.assertIsNone(replay.choose(choices))
        # 12.5 + (1.25*4 + 2) = 19.50 exactly. The reserve is unbuffered.
        self.assertTrue(replay.admission(12.5, 1, 14400, 7200)["allowed"])
        self.assertFalse(replay.admission(12.50001, 1, 14400, 7200)["allowed"])
        earlier = replay.timing(self.source)["base_admission"]
        self.source["base_admission"]["projected_spend_to_date_usd"] += 0.001
        later = replay.timing(self.source)["base_admission"]
        self.assertEqual(later["buffered_usd"], earlier["buffered_usd"])

    def test_impossible_denominators_and_direction(self):
        row = self.source["training"]["S1"]
        for truncated, tokens in ((64, 1), (64, 131071), (1, 2110), (0, 63), (0, 131073)):
            row["length_truncated"][0] = truncated
            row["active_tokens"][0] = tokens
            with self.subTest(truncated=truncated, tokens=tokens), self.assertRaises(ValueError):
                replay.probe(row, 96)
        for truncated, tokens in ((1, 2111), (64, 131072), (0, 64)):
            row["length_truncated"][0] = truncated
            row["active_tokens"][0] = tokens
            replay.probe(row, 96)
        row["clip_count"][0] = row["clip_upper_count"][0] = 1
        with self.assertRaises(ValueError):
            replay.probe(row, 96)

    def test_synthetic_no_mixed_groups_with_directional_hits_rejected(self):
        row = self.source["training"]["I1-k4-s1"]
        self.assertEqual(row["clip_count"][2], 25)
        row["active_groups"][2] = 0
        out, err = io.StringIO(), io.StringIO()
        with patch.object(Path, "read_bytes", return_value=json.dumps(self.source).encode()):
            with redirect_stdout(out), redirect_stderr(err):
                self.assertEqual(replay.main(["--summary", str(SUMMARY)]), 2)
        self.assertFalse(out.getvalue())
        self.assertTrue(err.getvalue())

    def test_synthetic_no_mixed_groups_allows_other_events(self):
        row = self.source["training"]["I1-k4-s1"]
        row["active_groups"][2] = 0
        row["clip_upper_count"][2] = row["clip_lower_count"][2] = row["clip_count"][2] = 0
        row["is_cap_count"][2] = 1
        self.assertEqual(row["ratio_upper_count"][2] + row["ratio_lower_count"][2], 86)
        self.assertEqual(row["length_truncated"][2], 1)
        result = replay.timing(self.source)["training"]["I1-k4-s1"]
        self.assertEqual(result["steps_with_mixed"]["count"], 7)
        self.assertEqual(result["directional_clip"]["count"], 77)
        self.assertEqual(result["is_cap"]["count"], 1)

    def test_synthetic_is_equality_is_not_strict_excess(self):
        row = self.source["training"]["S1"]
        row["is_cap_count"][0] = 1
        result = replay.probe(row, 96)
        self.assertEqual(result["is_cap"]["fraction"], 1 / 91834)
        self.assertEqual(result["is_capped_fraction"], 0)

    def test_malformed_or_inconsistent_inputs(self):
        for change in (
            lambda d: d.update(kind="EXPERIMENT"),
            lambda d: d.update(extra="DO_NOT_ECHO"),
            lambda d: d["training"]["S1"]["step_elapsed_seconds"].pop(),
            lambda d: d["training"]["S1"]["active_groups"].__setitem__(0, True),
            lambda d: d["training"]["S1"]["clip_count"].__setitem__(0, 3),
            lambda d: d["evaluation"]["kl"].pop("if"),
            lambda d: d["evaluation"].update(sample_n=8),
            lambda d: d["selection"].update(selected="2"),
            lambda d: d["selection"]["projected_usd"].update({"3": 33.63}),
            lambda d: d["base_admission"].update(remaining_plan_usd=16),
            lambda d: d["base_admission"].update(buffered_usd=4.2),
            lambda d: d["base_admission"].update(allowed=1),
            lambda d: d["recorded"].update(training_admissions=1),
            lambda d: d["meter"].update(total_disk_gb=241),
            lambda d: d["meter"].update(prior_usd=0),
            lambda d: d["selection"].update(
                already_counted_usd=d["selection"]["hour_boundary_usd"]
            ),
        ):
            data = replay.load(SUMMARY.read_bytes())
            change(data)
            with self.subTest(line=change.__code__.co_firstlineno), self.assertRaises(ValueError):
                replay.timing(data)
        for raw in ('{"n":5,"n":5}', '{"n":NaN}'):
            with self.assertRaises(ValueError):
                replay.load(raw)


def synthetic(delta=(-5, 0, 0, 0, 0)):
    """Construct legal counts with just the requested net changes."""
    tasks = {}
    for (label, n, old), change, limit in zip(
        replay.TASKS.values(), delta, (5, 5, 3, 13, 3), strict=True
    ):
        loss = max(-change, 0)
        gain = max(change, 0)
        tasks[label] = dict(
            n=n,
            a5000_pass=old,
            a40_pass=old + change,
            net=change,
            limit=limit,
            cells={"00": n - old - gain, "01": gain, "10": loss, "11": old - loss},
        )
    return dict(tasks=tasks, description="SYNTHETIC DO_NOT_ECHO")


class Gate(unittest.TestCase):
    @unittest.skipUnless(BASE.is_file(), "requires the existing public table alongside this add-on")
    def test_public_cross_gpu(self):
        result = cli("--cross-gpu", BASE, 1)
        self.assertFalse(result["passed"])
        self.assertEqual(result["required_action"], "stop_before_S1")
        self.assertEqual(result["other_four"], dict(n=2419, net=-2, limit=22, passed=True))
        self.assertIsNone(result["shutdown_confirmed"])
        self.assertFalse(result["mmlu_redux_format_valid"])
        for name, old, new, up, down in (
            ("ifeval", 316, 310, 12, 18),
            ("math500", 271, 267, 32, 36),
            ("ifbench", 52, 52, 3, 3),
            ("gsm8k", 137, 139, 38, 36),
            ("mmlu_redux", 0, 0, 0, 0),
        ):
            t = result["tasks"][name]
            self.assertEqual(
                (t["a5000_pass"], t["a40_pass"], t["gains"], t["losses"], t["flips"]),
                (old, new, up, down, up + down),
            )

    def test_individual_and_pooled_limits(self):
        for delta, expected in (
            ((-6, -4, 0, 2, 0), False),
            ((-5, -4, 0, 2, 0), True),
            ((5, 0, 0, 0, 0), True),
            ((6, 0, 0, 0, 0), False),
            ((0, 6, -3, 0, 0), False),
            ((0, 0, 0, -14, 0), False),
            ((0, 5, 3, 13, 1), True),
            ((0, 5, 3, 13, 2), False),
            ((0, -5, 3, -13, 3), True),
        ):
            with self.subTest(delta=delta):
                result = replay.cross_gpu(synthetic(delta))
                self.assertIs(result["passed"], expected)
                self.assertNotIn("DO_NOT_ECHO", json.dumps(result))
        self.assertTrue(
            all(
                t["passed"] for t in replay.cross_gpu(synthetic((0, 5, 3, 13, 2)))["tasks"].values()
            )
        )

    def test_synthetic_reference_grid(self):
        # The same 5^5 grid was also replayed against the original comparison.
        axes = (
            (-6, -5, 0, 5, 6),
            (-6, -5, 0, 5, 6),
            (-4, -3, 0, 3, 4),
            (-14, -13, 0, 13, 14),
            (0, 1, 2, 3, 4),
        )
        passed = 0
        for delta in product(*axes):
            observed = replay.cross_gpu(synthetic(delta))["passed"]
            within = all(abs(d) <= n for d, n in zip(delta, (5, 5, 3, 13, 3)))
            self.assertIs(observed, within and abs(sum(delta[1:])) <= 22, delta)
            passed += observed
        self.assertEqual(passed, 318)

    def test_same_new_counts_but_impossible_table(self):
        # Comparing only the five new margins cannot detect any of these.
        for change in (
            lambda t: t.update(n=542),
            lambda t: t.update(net=-4),
            lambda t: t.update(limit=6),
            lambda t: t.update(a5000_pass=315),
            lambda t: t.update(a40_pass=311.0),
            lambda t: t["cells"].pop("01"),
            lambda t: t["cells"].update({"01": False}),
            lambda t: t["cells"].update({"00": 226, "01": -1, "10": 4, "11": 312}),
            lambda t: t["cells"].update({"01": 5, "10": 0}),
            lambda t: t["cells"].update({"00": 224}),
            lambda t: t.update(extra="DO_NOT_ECHO"),
        ):
            data = synthetic()
            change(data["tasks"]["IFEval (strict prompt)"])
            with self.subTest(line=change.__code__.co_firstlineno), self.assertRaises(ValueError):
                replay.cross_gpu(data)
        data = synthetic()
        data["tasks"].pop("MMLU-Redux (invalid: format mismatch)")
        with self.assertRaises(ValueError):
            replay.cross_gpu(data)

    def test_invalid_cli_has_no_report_or_input_name(self):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            self.assertEqual(replay.main(["--summary", "DO_NOT_ECHO"]), 2)
        self.assertFalse(out.getvalue())
        self.assertNotIn("DO_NOT_ECHO", err.getvalue())


if __name__ == "__main__":
    unittest.main()
