"""CPU checks. None of these tests needs the private inputs."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from control import analyze, compare  # noqa: E402


class ControlTests(unittest.TestCase):
    def test_ce_objective_and_gradient(self):
        z = torch.tensor([[1., 3., -2., 0.], [1., 1., .3, -.4]], requires_grad=True)
        y = torch.tensor([3, 2])
        probabilities = (z / 2.).softmax(-1)
        likelihood = -torch.log(probabilities[torch.arange(2), y])
        expected = (likelihood + .02 * (probabilities * probabilities.log()).sum(-1)).mean()
        actual = compare.ce_loss(z, y)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, z)[0], torch.autograd.grad(expected, z)[0])

    def test_ties_and_two_view_cohort(self):
        self.assertEqual(compare.decisions(torch.tensor([[1., 1., 0., 0.]])).item(), -1)
        first = torch.tensor([[-1, 2], [0, 2], [1, 2], [0, 0]])
        a = torch.tensor([[0, 0], [0, 0], [0, 1], [0, 1]])
        b = torch.tensor([[0, 1], [0, 0], [0, 0], [0, 0]])
        result = compare.counts(first, a, b, torch.zeros(4, dtype=torch.long),
                                torch.tensor([True, True, True, False]))
        self.assertEqual((result["g"], result["lost"], result["a_at_a"], result["b_at_b"]),
                         (1, 1, 2, 1))

    def test_anonymous_sort_preserves_pairs(self):
        rng = np.random.default_rng(171226)
        bits = rng.integers(0, 2, size=(7, 3, 800), dtype=np.uint8).astype(bool)
        shuffled = bits[..., rng.permutation(800)]
        np.testing.assert_array_equal(analyze.canonical(bits), analyze.canonical(shuffled))
        np.testing.assert_array_equal((bits[1] & ~bits[3]).sum(-1),
                                      (analyze.canonical(bits)[1] & ~analyze.canonical(bits)[3]).sum(-1))

    def test_anonymous_archive_matches_all_seed_counts(self):
        arrays = analyze.load(HERE / "outcomes.npz")
        ref = json.loads((HERE / "results.json").read_bytes())
        stats = analyze.audit(arrays, ref)
        self.assertEqual(stats, json.loads((HERE / "intervals.json").read_bytes()))


if __name__ == "__main__":
    unittest.main()
