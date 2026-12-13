"""SYNTHETIC rendering and missing-data regression checks."""

from importlib.util import find_spec
from io import BytesIO
import unittest


@unittest.skipUnless(find_spec("matplotlib"), "optional CPU figure renderer")
class SyntheticFigure(unittest.TestCase):
    def test_paired_figure(self):
        from .figure import display_data, example, figure

        report = example()
        matched, cells = display_data(report)
        self.assertTrue(matched)
        self.assertEqual(len(cells), 12)
        for seed, d in enumerate(report["H1"]["first"]["differences"], 1):
            self.assertAlmostEqual(cells[seed, 1]["loss"] - cells[seed, 8]["loss"], d)
        fig = figure(report)
        self.assertEqual(len(fig.axes[3].lines), 12)
        self.assertTrue(any("SYNTHETIC" in item.get_text() for item in fig.texts))
        data = BytesIO()
        fig.savefig(data, format="png")
        self.assertTrue(data.getvalue().startswith(b"\x89PNG"))
        report["kind"] = "DIAGNOSTIC_ONLY"
        with self.assertRaises(ValueError):
            display_data(report)

    def test_planned_views(self):
        from .figure import display_data, example, figure
        from .report import analyze
        from .synthetic import fixture

        for report, n, pairs in [
            (example(current=True), 16, 5),
            (analyze(fixture("v22", design="capacity")), 14, 4),
            (analyze(fixture("v22", design="final_cut", i2=1)), 11, 4),
        ]:
            self.assertEqual(len(display_data(report)[1]), n)
            fig = figure(report)
            self.assertEqual(len(fig.axes), pairs + 1)
            self.assertEqual(len(fig.axes[-1].lines), 12 if n > 11 else 9)
            labels = [t.get_text() for t in fig.texts]
            self.assertIn("Not planned", labels)
            self.assertIn("R8 − R1", labels)

    def test_unavailable(self):
        from .figure import display_data, example, figure

        report = example(True)
        matched, cells = display_data(report)
        self.assertFalse(matched)
        for key, status in [
            ((2, 1), "Missing"),
            ((2, 2), "Collapsed"),
            ((3, 8), "Failed"),
        ]:
            self.assertEqual(cells[key]["state"], status)
            self.assertIsNone(cells[key]["loss"])
            self.assertIsNone(cells[key]["kl"])
        self.assertEqual(cells[3, 8]["curve"][-1], (None, None))
        self.assertEqual(
            cells[1, 8]["loss"],
            report["I1"]["fixed"][0]["rows"][-1]["loss"] + cells[1, 1]["loss"],
        )
        fig = figure(report)
        self.assertEqual(len(fig.axes[3].lines), 9)
        labels = [item.get_text() for item in fig.texts]
        self.assertIn("Missing", labels)
        self.assertIn("Failed", labels)
        self.assertIn("Collapsed", labels)
        self.assertFalse(any("95%" in s for s in labels))
