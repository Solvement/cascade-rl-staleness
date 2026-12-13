"""SYNTHETIC paired-domain oracles. No sampled results."""

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .e0 import convert
from .records import read
from .report import analyze
from .synthetic import fixture
from .test_e0 import make, write


class SyntheticDomains(unittest.TestCase):
    def test_paired_errors(self):
        doc = fixture("dual")
        out = analyze(doc)
        main, secondary = out["H2"], out["H2_if"]
        # Matched y=(2s+j)*540/541, j=log2(k); math-only residuals per fold
        # are (-2,-2/3,2/3,2)*540/541. IF is exactly linear.
        gap = math.sqrt(20 / 9) * 540 / 541
        self.assertAlmostEqual(main["r2"], 32 / 47)
        self.assertEqual(main["status"], "not_supported")
        self.assertEqual(secondary["status"], "supported")
        self.assertAlmostEqual(out["H2_comparison"]["rmse_if_minus_math_pp"], -gap)
        for mode in ("leave_k_out", "leave_run_out"):
            for a, b in zip(main[mode]["folds"], secondary[mode]["folds"], strict=True):
                for key in ("test", "train", "held_out"):
                    self.assertEqual(a[key], b[key])
                self.assertEqual(a["predicted"]["mean"], b["predicted"]["mean"])
        for a, b in zip(main["rows"], secondary["rows"], strict=True):
            self.assertEqual((a["id"], a["y"]), (b["id"], b["y"]))
        first = out["I1"]["matched"]["first"]["I1-k1-s1"]["crossings"][0]
        self.assertAlmostEqual(first["weight"], 0.8)
        self.assertAlmostEqual(first["kl_if"], 1.8 * 6 / 20000)
        self.assertAlmostEqual(first["kl"], 1.8 * 10 / 10000)
        for run in [doc["s1"]] + [p for r in doc["runs"] for p in r["evals"]]:
            pair = run["forward_kl"]
            pair["math"], pair["if"] = pair["if"], pair["math"]
            run["kl_sum"] = pair["math"]["forward_kl_nats_sum"]
            run["active_tokens"] = pair["math"]["n_active_tokens"]
        swapped = analyze(doc)
        self.assertEqual(swapped["H1"], out["H1"])
        self.assertAlmostEqual(swapped["H2_comparison"]["rmse_if_minus_math_pp"], gap)

    def test_legacy_failure_and_zero_variance(self):
        out = analyze(fixture())
        self.assertEqual(out["H2_if"]["status"], "unavailable")
        self.assertEqual(out["H2"]["status"], "supported")
        self.assertIsNone(out["H2_comparison"]["rmse_if_minus_math_pp"])
        doc = fixture("dual")
        for run in doc["runs"]:
            for p in run["evals"]:
                p["forward_kl"]["if"] = doc["s1"]["forward_kl"]["if"]
        out = analyze(doc)
        self.assertEqual(out["H2_if"]["status"], "inconclusive")
        self.assertAlmostEqual(out["H2"]["r2"], 32 / 47)
        self.assertIsNone(out["H2_comparison"]["rmse_if_minus_math_pp"])
        doc["runs"][0]["status"] = "crashed"
        self.assertEqual(analyze(doc)["H2_if"]["status"], "unavailable")

    def test_no_downgrade(self):
        doc = fixture("dual")
        point = doc["runs"][0]["evals"][0]
        for obj, key in (
            (point["forward_kl"], "if"),
            (point, "forward_kl"),
            (doc, "kl_domains"),
            (doc, "kl_reference"),
            (doc["s1"]["forward_kl"], "if"),
        ):
            value = obj.pop(key)
            with self.assertRaises(ValueError):
                read(doc)
            obj[key] = value
        doc["kl_reference"]["responses_sha256"] = "e" * 64
        with self.assertRaises(ValueError):
            read(doc)

    def test_bad_domain_source(self):
        with TemporaryDirectory(prefix="SYNTHETIC-") as tmp:
            folder = Path(tmp)
            path = make(folder)
            file = folder / "fake-1-16-kl" / "summary.json"
            data = json.loads(file.read_text())
            metric = data["metrics"].pop("if")
            write(file, data)
            partial = convert(path)
            self.assertEqual(partial["schema"], "cascade-e0-partial-1")
            for patch in [
                dict(n_responses=1023),
                dict(forward_kl_nats_per_active_token=1),
                dict(forward_kl_nats_per_response=1),
                dict(n_active_tokens=4096, forward_kl_nats_per_active_token=32 / 4096),
            ]:
                data["metrics"]["if"] = dict(metric, **patch)
                write(file, data)
                with self.assertRaises(ValueError):
                    convert(path)
            file = folder / "fake-0-0-kl" / "summary.json"
            ref = json.loads(file.read_text())
            ref["metrics"]["if"] = metric
            write(file, ref)
            with self.assertRaisesRegex(ValueError, "self score"):
                convert(path)
