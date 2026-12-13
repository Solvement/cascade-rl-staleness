"""SYNTHETIC paired-score oracles. No model, official outputs or source credentials."""

from copy import deepcopy
import json
from unittest import TestCase
from unittest.mock import patch

from . import ifeval, letter_sensitivity as letters, metrics
from .report import analyze
from .synthetic import fixture


def panel(n, a="", b=""):
    other = {str(i): int(i < n) for i in range(539)}
    scores = {**other, "1122": int("t" in a), "1129": int("v" in b)}
    return dict(
        if_pass=scores,
        if_correct=sum(scores.values()),
        eval_evidence={ifeval.ID: ifeval.FORMAL_ID},
        ifeval_letter_pass={
            str(k): ifeval.strict_options(k, text, [True, True])
            for k, text in ((1122, a * 4), (1129, b * 6))
        },
    )


def synthetic_balanced():
    doc = fixture("balanced")

    def tag(row, variable=False):
        scores = row["if_pass"]
        scores["1122"] = scores.pop("fake-000")
        scores["1129"] = scores.pop("fake-001")
        row[ifeval.PROFILE] = {
            "1122": "0" * 19 + "1" + "0" * 7 if variable else "1" * 27,
            "1129": "1" * 27,
        }
        row["eval_evidence"] = {ifeval.ID: ifeval.FORMAL_ID}

    tag(doc["s1"])
    for r in doc["runs"]:
        for row in r["evals"]:
            tag(row, r["stage"] == "I1" and r["k"] == 8 and r["seed"] == 1)
    return doc


class SyntheticLetterGate(TestCase):
    def test_exact_gate_and_shared_pair(self):
        base = panel(371, "t#")
        lower = ifeval.gate(base, panel(398, "t#"))
        self.assertEqual(lower["net_correct"], 27)
        self.assertFalse(lower["passed"])
        self.assertEqual(lower["letter_sensitivity"]["flips"], 0)
        higher = ifeval.gate(base, panel(399, "t#"))
        self.assertTrue(higher["passed"])
        self.assertEqual(higher["letter_sensitivity"]["passes"], 676)
        # Same total. Opposite key movements lose a prompt for 25 choices
        # and gain one for another 25. Literal # versus ! is separate.
        paired = panel(399, "", "v")
        paired["if_pass"] = dict(reversed(paired["if_pass"].items()))
        actual = ifeval.gate(base, paired)
        self.assertEqual(actual["net_correct"], 28)
        self.assertEqual(actual["paired_transitions"]["01"], 29)
        self.assertEqual(actual["paired_transitions"]["10"], 1)
        self.assertEqual(
            actual["letter_sensitivity"],
            dict(
                diagnostic_only=True,
                combinations=676,
                pair_order="1122 a-z outer, 1129 a-z inner",
                net_by_pair=[28 + (i % 26 == 21) - (i // 26 == 19) for i in range(676)],
                min_net=27,
                max_net=29,
                passes=651,
                flips=25,
                literal=dict(net_correct=27, passed=False),
            ),
        )
        failed = ifeval.gate(base, panel(398, "", "v"))
        self.assertFalse(failed["passed"])
        self.assertEqual(failed["letter_sensitivity"]["flips"], 25)

    def test_no_relabel_or_unpaired_keys(self):
        for corrupt in ("missing", "different", "unknown_key", "bits", "score"):
            candidate = panel(399, "t")
            if corrupt == "missing":
                del candidate["eval_evidence"][ifeval.ID]
            elif corrupt == "different":
                candidate["eval_evidence"][ifeval.ID] = "0" * 64
            elif corrupt == "unknown_key":
                candidate["if_pass"]["999"] = candidate["if_pass"].pop("0")
            elif corrupt == "bits":
                candidate[ifeval.PROFILE]["1122"] = "0" * 27
            else:
                candidate["if_correct"] += 1
            with self.subTest(corrupt=corrupt), self.assertRaises(ValueError):
                ifeval.gate(panel(371, "t"), candidate)

    @patch.object(metrics, "REPS", 200)
    def test_shared_weights_bootstrap_and_prediction_against_complete_recount(self):
        doc = synthetic_balanced()
        saved = []

        def capture(pairs, ids, **_):
            return metrics.bootstrap(pairs, ids, reuse=saved)

        with patch("analysis.report.bootstrap", capture):
            report = analyze(doc)
        primary = deepcopy(report["H1"]["first"])
        # Independent naive oracle changes one prompt at each actual high
        # checkpoint. Recompute matching, t, bootstrap and two CV analyses.
        other = deepcopy(doc)
        run = next(
            r for r in other["runs"] if (r["stage"], r["k"], r["seed"]) == ("I1", 8, 1)
        )
        for row in run["evals"]:
            row["if_pass"]["1122"] = 0
            row["if_correct"] -= 1
        oracle = analyze(other)
        letters.attach(doc, report, saved)
        json.dumps(report, allow_nan=False)
        actual = report["H1"]["first"]
        self.assertEqual(
            primary, {k: v for k, v in actual.items() if k != letters.LABEL}
        )
        sensitivity = actual[letters.LABEL]
        self.assertAlmostEqual(
            sensitivity["mean_pp"]["literal"], oracle["H1"]["first"]["mean"]
        )
        self.assertAlmostEqual(
            sensitivity["by_pair_pp"][0]["min"], oracle["H1"]["first"]["differences"][0]
        )
        self.assertEqual(
            sensitivity["by_pair_pp"][1]["min"], sensitivity["by_pair_pp"][1]["max"]
        )
        for rule in ("first_pairs", "last_pairs"):
            for level, direct in zip(
                report["I1"][rule][0]["levels"],
                oracle["I1"][rule][0]["levels"],
                strict=True,
            ):
                self.assertAlmostEqual(
                    level[letters.LABEL]["retention_change_pp"]["literal"],
                    direct["retention_change"],
                )
        boot = report["H1"]["conditional_prompt"][letters.LABEL]
        for i, bound in enumerate(("lower_pp", "upper_pp")):
            self.assertAlmostEqual(
                sensitivity["ci95"][bound]["literal"], oracle["H1"]["first"]["ci95"][i]
            )
            self.assertAlmostEqual(
                boot["mean_ci95"][bound]["literal"],
                oracle["H1"]["conditional_prompt"]["mean_ci95"][i],
            )
        pred = report["H2_comparison"][letters.LABEL]
        self.assertAlmostEqual(pred["math_r2"]["literal"], oracle["H2"]["r2"])
        self.assertAlmostEqual(pred["if_r2"]["literal"], oracle["H2_if"]["r2"])
        self.assertAlmostEqual(
            pred["rmse_if_minus_math_pp"]["literal"],
            oracle["H2_comparison"]["rmse_if_minus_math_pp"],
        )
        self.assertEqual(
            report["H1"]["fixed_step_144"][letters.LABEL]["by_pair_pp"][0]["literal"],
            oracle["H1"]["fixed_step_144"]["by_seed"][0],
        )

    def test_unavailable_stays_unavailable(self):
        doc = synthetic_balanced()
        doc["runs"] = [
            r for r in doc["runs"] if (r["stage"], r["k"], r["seed"]) != ("I1", 1, 1)
        ]
        report = analyze(doc)
        letters.attach(doc, report, [])
        self.assertEqual(report["H1"]["status"], "unavailable")
        self.assertNotIn(letters.LABEL, report["H2_comparison"])
        self.assertNotIn(letters.LABEL, report["H1"]["fixed_step_144"])
        self.assertIn(letters.LABEL, report["I1"]["fixed"][1]["rows"][-1])
        # Even a report with only partial coverage must use one scoring version.
        report["runs"][-1]["raw_evals"][0]["eval_evidence"][ifeval.ID] = "f" * 64
        with self.assertRaisesRegex(ValueError, "mixed IFEval"):
            letters.attach(doc, report, [])
