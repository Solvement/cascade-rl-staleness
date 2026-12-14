"""SYNTHETIC hand counts and independent token oracles. No models or training."""

from math import log
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

from pilot06_analysis.common import file_hash
from pilot06_analysis.synthetic import put

from .diagnostics import aggregate, timing_only
from .forecast import pair_usd, whole_pair
from .transitions import (
    Panel,
    Rejected,
    bins,
    contrast,
    load_panel,
    observed,
    panel_metrics,
    part,
)


def ones(n, passed):
    return {str(i): int(i < passed) for i in range(n)}


class Transitions(unittest.TestCase):
    def test_mixed_both_directions_not_net(self):
        # Independent eight-cell census, with deliberately permuted key order.
        populations = {
            "000": 100,
            "001": 20,
            "010": 7,
            "011": 93,
            "100": 91,
            "101": 30,
            "110": 43,
            "111": 157,
        }
        rows = [key for key, n in populations.items() for _ in range(n)]
        base, s1, end = (
            {str(i): int(row[col]) for i, row in enumerate(rows)} for col in range(3)
        )
        x = bins(base, dict(reversed(s1.items())), end)
        self.assertEqual(x["patterns"], populations)
        self.assertEqual(x["s1_to_end"], {"00": 191, "01": 50, "10": 50, "11": 250})
        self.assertEqual(x["if_loss"]["count"], 0)
        self.assertEqual(x["n_discordant"], 100)
        self.assertEqual(x["conditional_mcnemar_null_scale_pp"], 1000 / 541)
        for p, lost, n in (("010", 7, 100), ("110", 43, 200)):
            group = x["groups"][p]
            self.assertEqual(group["loss"], dict(count=lost, n=n, fraction=lost / n))
            self.assertEqual(group["all_prompts"]["fraction"], lost / 541)
            self.assertEqual(group["retention"]["fraction"], (n - lost) / n)
        self.assertEqual(x["retention"], dict(count=250, n=300, fraction=250 / 300))

    def test_zero_conditions_and_gain(self):
        no, yes = ones(541, 0), ones(541, 541)
        out = bins(no, no, yes)
        self.assertEqual(out["if_loss"]["pp"], -100)
        self.assertIsNone(out["retention"]["fraction"])
        for key in ("010", "110"):
            for name in ("loss", "retention"):
                self.assertIsNone(out["groups"][key][name]["fraction"])
                self.assertEqual(out["groups"][key][name]["n"], 0)
        self.assertEqual(bins(yes, yes, yes)["groups"]["110"]["loss"]["fraction"], 0)

    def test_invalid_population(self):
        ref = ones(541, 1)
        swapped = ref.copy()
        swapped["x"] = swapped.pop("0")
        for other in (
            ones(540, 1),
            swapped,
            dict(ref, x=0),
            {**ref, "0": 2},
            {**ref, "0": True},
            {**ref, "0": -1},
        ):
            with self.assertRaises(Rejected):
                bins(ref, ref, other)

    def test_negative_and_small_math_no_threshold(self):
        def panel(i, m):
            return Panel(ones(541, i), ones(500, m), {})

        base, s1 = panel(10, 10), panel(40, 100)
        ends = {4: panel(50, 99), 1: panel(40, 101)}
        arms = {k: part(base, s1, p) for k, p in ends.items()}
        self.assertEqual(arms[4]["math_gain"]["pp"], -0.2)
        row = contrast(arms, ends, base, s1, None)
        self.assertEqual(row["if_loss_k4_minus_k1"]["count"], -10)
        self.assertEqual(row["math_gain_k4_minus_k1"]["pp"], -0.4)
        arms[4]["if_loss"]["count"] = 10
        with self.assertRaises(Rejected):
            contrast(arms, ends, base, s1, None)

    def test_equal_s1_margins_different_joint_discordance(self):
        def panel(bits):
            flags = {q: dict(response_tokens=None) for q in bits}
            return Panel(bits, ones(500, 10), flags)

        base = panel(ones(541, 0))
        s1 = panel(ones(541, 350))

        def flip(start):
            bits = s1.IF.copy()
            for i in range(start, start + 20):
                bits[str(i)] = 0
            for i in range(350 + start, 360 + start):
                bits[str(i)] = 1
            return panel(bits)

        for offset, n in ((0, 0), (20, 60)):
            ends = {1: flip(0), 4: flip(offset)}
            arms = {k: part(base, s1, v) for k, v in ends.items()}
            for arm in arms.values():
                self.assertEqual(
                    arm["s1_to_end"], {"00": 181, "01": 10, "10": 20, "11": 330}
                )
                self.assertEqual(arm["if_loss"]["count"], 10)
            result = contrast(arms, ends, base, s1, None)
            self.assertEqual(result["if_loss_k4_minus_k1"]["count"], 0)
            paired = result["if_k1_to_k4"]
            self.assertEqual(
                [r["stratum"] for r in paired], ["all", "00", "01", "10", "11"]
            )
            self.assertEqual(paired[0]["n_discordant"], n)
            self.assertAlmostEqual(
                paired[0]["conditional_mcnemar_null_scale_pp"],
                100 * n**0.5 / 541,
            )
            self.assertEqual(paired[2]["n_discordant"], offset * 2)
            self.assertEqual(paired[1]["n_discordant"], offset)
            self.assertIsNone(paired[4]["conditional_mcnemar_null_scale_pp"])
            self.assertIsNone(paired[4]["if_loss_k4_minus_k1"]["pp"])
            self.assertIsNone(paired[4]["arms"]["4"]["lost"]["fraction"])
            for k in ("1", "4"):
                cell = paired[2]["arms"][k]
                self.assertEqual(
                    cell["retained"]["fraction"] + cell["lost"]["fraction"], 1
                )
                self.assertEqual(paired[1]["arms"][k]["end_pass"]["count"], 10)


class Forecast(unittest.TestCase):
    def test_pre_k4_only_identical_pair_sums(self):
        # Each remaining pair has unequal arms USD 3 + 2. No 1.25 buffer in R.
        evidence = dict(
            remaining_plan_usd=15.25,
            spent_usd=4,
            close_usd=1.25,
            pairs=3,
            remaining=["I1-k4-s2", "I1-k1-s2", "I1-k4-s3", "I1-k1-s3"],
            identical_pair_forecasts=True,
            before_k4=True,
        )
        self.assertEqual(pair_usd(**evidence), 5)
        self.assertEqual(
            whole_pair(buffered_usd=9, **evidence),
            dict(W=5, k4=3, k1=2, buffered_margin=8, unbuffered_margin=9.25),
        )
        self.assertIsNone(whole_pair(**evidence))
        self.assertIsNone(whole_pair(buffered_usd=30, **evidence))
        for key in evidence:
            self.assertIsNone(pair_usd(**{**evidence, key: None}))
        for change in (
            dict(spent_usd=True),
            dict(pairs=2),
            dict(before_k4=False),
            dict(remaining=evidence["remaining"][1:]),
            dict(remaining=[]),
            dict(remaining=evidence["remaining"][::-1]),
            dict(remaining_plan_usd=5),
            dict(identical_pair_forecasts=False),
        ):
            self.assertIsNone(pair_usd(**{**evidence, **change}))


class PanelCoverage(unittest.TestCase):
    def test_missing_duplicate_tampered_id_or_version(self):
        # Even a matching file digest cannot replace unique IDs and a complete panel.
        ids = [
            dict(
                id=str(i),
                key=i,
                benchmark="ifeval",
                ifeval_protocol_id="SYNTHETIC",
                response="",
                answer="",
                instruction_ids=["x"],
                instruction_correct=[False],
                correct=False,
            )
            for i in range(541)
        ]
        math = [dict(id=str(i), benchmark="math500", correct=False) for i in range(500)]
        with TemporaryDirectory(dir=Path(__file__).parent) as d:
            f = Path(d) / "traces.jsonl"
            for bad in (
                [],
                [ids[1]],
                [dict(ids[0], key=2)],
                [dict(ids[0], correct=1)],
                [dict(ids[0], ifeval_protocol_id="other")],
            ):
                f.write_text(
                    "".join(json.dumps(r) + "\n" for r in bad + ids[1:] + math)
                )
                point = dict(
                    verified=True,
                    traces_sha256=file_hash(f),
                    n=dict(ifeval=541, math500=500),
                    correct=dict(ifeval=0, math500=0),
                )
                with self.assertRaises(Rejected):
                    load_panel(f.parent, point, "SYNTHETIC")

    def test_lengths_and_box_are_independent_flags(self):
        rows = [
            observed(dict(finish_reason="stop", response_tokens=2048, answer="")),
            observed(
                dict(finish_reason="length", response_tokens=1024, answer=r"\boxed{x}")
            ),
            observed({}),
        ]
        stats = panel_metrics(rows, "math500")
        self.assertEqual(stats["mean_tokens"], 1536)
        self.assertEqual(stats["n"], 3)
        for field in ("finish_length", "at_token_cap", "boxed"):
            self.assertEqual(stats[field], dict(count=1, n=2, fraction=0.5))
        self.assertIsNone(stats["lenient_accuracy"])
        with self.assertRaises(Rejected):
            observed(dict(response_tokens=2049))


class Training(unittest.TestCase):
    def test_seven_tokens_and_exact_edges(self):
        # 5d5116d:120-183, with exact r=1.2 and r=.8 checked separately.
        def row(ratios, advantages, gaps):
            upper = [r > 1.2 for r in ratios]
            lower = [r < 0.8 for r in ratios]
            up = sum(x and adv > 0 for x, adv in zip(upper, advantages, strict=True))
            low = sum(x and adv < 0 for x, adv in zip(lower, advantages, strict=True))
            return dict(
                active_tokens=len(ratios),
                clip_upper_count=up,
                clip_lower_count=low,
                clip_count=up + low,
                ratio_upper_count=sum(upper),
                ratio_lower_count=sum(lower),
                is_cap_count=sum(g >= log(3) for g in gaps),
                is_capped_fraction=sum(g > log(3) for g in gaps) / len(gaps),
            )

        r = row(
            [1, 1, 1.3, 1.3, 0.7, 0.7, 1.3],
            [1, 1, 1, -1, -1, 1, 0],
            [2, log(3), 0, 0, 0, 0, 0],
        )
        a = aggregate([r])
        self.assertEqual(
            [
                a["token_counts"][f]["count"]
                for f in (
                    "clip_upper",
                    "clip_lower",
                    "ratio_upper",
                    "ratio_lower",
                    "clip",
                    "ratio_outside",
                    "is_cap",
                )
            ],
            [1, 1, 3, 2, 2, 5, 2],
        )
        self.assertEqual(a["token_means"]["is_capped_fraction"], 1 / 7)
        edges = aggregate([row([1.2, 0.8], [1, -1], [0, 0])])
        self.assertEqual(edges["token_counts"]["ratio_outside"]["count"], 0)
        # One clip in 232 can coexist with 700/707 of this proxy magnitude.
        ratios, advantages = [100] + [1] * 231, [7] + [-1] * 7 + [0] * 224
        sparse = aggregate([row(ratios, advantages, [0] * 232)])
        self.assertEqual(sparse["token_counts"]["clip"]["fraction"], 1 / 232)
        mass = [abs(r * a) for r, a in zip(ratios, advantages, strict=True)]
        self.assertAlmostEqual(mass[0] / sum(mass), 700 / 707)
        self.assertNotIn("gradient", sparse)

    def test_weighting_and_historical_missing(self):
        rows = [
            {
                "active_tokens": 64,
                "clip_count": 8,
                "is_cap_count": 5,
                "entropy": 1,
                "is_capped_fraction": 0.0625,
                "completions/clipped_ratio": 0.5,
            },
            {
                "active_tokens": 192,
                "clip_count": 0,
                "is_cap_count": 1,
                "entropy": 3,
                "is_capped_fraction": 0.0,
                "completions/clipped_ratio": 0,
            },
        ]
        out = aggregate(rows)
        self.assertEqual(out["token_counts"]["clip"], dict(count=8, fraction=8 / 256))
        self.assertEqual(out["token_counts"]["is_cap"], dict(count=6, fraction=6 / 256))
        self.assertEqual(out["token_means"]["is_capped_fraction"], 4 / 256)
        self.assertEqual(out["token_means"]["entropy"], 2.5)
        self.assertEqual(out["response_means"]["completions/clipped_ratio"], 0.25)
        self.assertEqual(out["responses"], 128)
        del rows[0]["is_cap_count"]
        del rows[1]["clip_count"]
        rows[1]["clip_fraction"] = 0.0
        rows[0]["is_capped_fraction"] = 0.06249
        out = aggregate(rows)
        for key in ("clip", "is_cap"):
            self.assertIsNone(out["token_counts"][key]["count"])
            self.assertEqual(out["missing_steps"][key + "_count"], 1)
        self.assertAlmostEqual(out["token_means"]["is_capped_fraction"], 0.06249 / 4)
        del rows[1]["is_capped_fraction"]
        self.assertIsNone(aggregate(rows)["token_means"]["is_capped_fraction"])

    def test_contradictions(self):
        for fields in (
            dict(active_tokens=False),
            dict(dapo_tokens=6),
            dict(clip_count=8),
            dict(clip_count=1, clip_upper_count=0, clip_lower_count=0),
            dict(clip_count=2, clip_fraction=0.1),
            dict(ratio_lower_count=5, ratio_upper_count=3),
            dict(clip_upper_count=3, ratio_upper_count=2),
            dict(is_cap_count=True),
            dict(is_capped_fraction=1.01),
        ):
            with self.subTest(fields=fields), self.assertRaises(Rejected):
                aggregate([{**dict(active_tokens=7), **fields}])

    def test_timing_namespace_and_lag(self):
        with TemporaryDirectory(dir=Path(__file__).parent) as d:
            name = "I1-k4-s1"
            folder = Path(d) / "smoke" / name
            folder.mkdir(parents=True)
            ident = dict(
                kind="TIMING",
                stage="I1",
                seed=1,
                k=4,
                attempt_id="SYNTHETIC",
                model_id="SYNTHETIC",
                protocol_id="smoke",
            )
            data = folder / "metrics.jsonl"
            data.write_text(
                "".join(
                    json.dumps(
                        dict(
                            ident,
                            step=i + 1,
                            policy_lag=i % 4,
                            reward_count=64,
                            active_tokens=64,
                            clip_count=i,
                            finite=True,
                        )
                    )
                    + "\n"
                    for i in range(8)
                )
            )
            term = folder / "terminal.json"
            put(
                term,
                dict(
                    ident,
                    status="complete",
                    returncode=0,
                    files={"metrics.jsonl": file_hash(data)},
                ),
            )
            p = dict(protocol_id="study", smoke={name: file_hash(term)})
            timing = timing_only(Path(d), p)
            self.assertEqual(
                timing[name]["by_lag"]["3"]["token_counts"]["clip"]["count"], 10
            )
            self.assertEqual(timing[name]["overall"]["steps"], 8)
            self.assertIsNone(timing["S1"])
            p["protocol_id"] = "smoke"
            with self.assertRaises(Rejected):
                timing_only(Path(d), p)
