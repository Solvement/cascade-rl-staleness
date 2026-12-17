"""Run with python -B -m unittest test_evaluate from the repository root."""
import json
import unittest

import numpy as np

from evaluate import SCORES, cohorts, dominance, load_arrays, margin
from scores.export import ARMS, SEEDS, from_records
from scores.frontier import enumerate_rules, solve
from scores.paired import compare, holm


class TestDefinitions(unittest.TestCase):
    def test_top_tie_and_strict_deficit(self):
        # Tied gold, strictly lower gold, one correct view and a failed A endpoint.
        z = np.array([[[[3,3,1,0], [1,2,3,3]], [[0,0,2,0], [0,0,0,3]],
                       [[2,1,1,1], [0,0,0,2]], [[0,2,1,0], [0,2,1,0]]]])
        before = margin(z, np.zeros(4, dtype=int))
        after = np.array([[[1,1], [1,2], [2,2], [1,0]]])
        np.testing.assert_equal(before, [[[0,-2], [-2,-3], [1,-2], [-2,-2]]])
        standard, strict = cohorts(before, after)
        np.testing.assert_equal(standard, [[True, True, False, False]])
        np.testing.assert_equal(strict, [[False, True, False, False]])

    def test_shared_case_resampling(self):
        # The first two seeds' contrasts cancel for every individual complaint.
        u = np.array([[1,0,0,1], [0,1,1,0], [0,0,0,0]])
        v = u[[1,0,2]]
        result = compare(u, v, draws=200)
        self.assertEqual(result['ci'], [0., 0.])
        self.assertEqual(result['p'], 1.)

    def test_seedwise_ratios_and_zero_denominator(self):
        u = np.array([[1,0,0,0], [1,0,0,0], [0,0,0,1]])
        keep = np.array([[1,0,0,0], [1,1,0,0], [1,1,1,1]])
        v = np.zeros_like(u)
        estimate = compare(u, v, keep, draws=200)
        self.assertAlmostEqual(estimate['effect'], (1+.5+.25)/3)
        keep[2] = 0
        self.assertIsNone(compare(u, v, keep, draws=200)['effect'])

    def test_adjustment_is_monotone(self):
        p = holm({'c':.50, 'a':.012, 'b':.014})
        np.testing.assert_allclose([p['a'], p['b'], p['c']], [.036,.036,.5])

    def test_no_unknown_test_panels(self):
        with self.assertRaises(ValueError):
            from_records({}, {'k':{'task':'a', 'y':1}})

    def test_equal_threshold_values_are_switched_together(self):
        s = np.array([[[0.,.5], [.5,1.], [0.,.5], [.5,1.]]])
        a = np.tile(np.array([True, True, False, False])[None,:,None], (1,1,2))
        b = ~a
        gained = np.ones((1,2), dtype=bool)
        cuts, counts = enumerate_rules(s, a, b, gained)
        np.testing.assert_equal(cuts, [0., .5, 1., 2.])
        np.testing.assert_equal(counts[:,0,:], [[0,2,2], [0,1,2], [1,0,1], [2,0,0]])
        summary, _ = solve(s, a, b, gained)
        self.assertEqual(summary['passes']['AB'], 0)
        self.assertEqual(summary['min_sum_drop_count'], 2)

    def test_undefined_gain_stops_sweep(self):
        s = np.array([[[0.,1.], [.5,.2]]])
        with self.assertRaises(ValueError):
            solve(s, s > .1, s > .5, np.zeros((1,1), dtype=bool))


class TestSavedPanels(unittest.TestCase):
    def test_archive_alignment_and_boundaries(self):
        for mode in ('visible', 'hidden'):
            with self.subTest(mode=mode):
                d = load_arrays(SCORES / (mode+'.npz'))
                self.assertTrue(all(a.dtype.kind in 'iuf' for a in d.values()))
                report = json.loads((SCORES / (mode+'.json')).read_bytes())
                gap = {k:margin(d[k], d['y']) for k in ARMS}
                ok = {k:v>0 for k,v in gap.items()}
                g, strict = cohorts(gap['base'][:,:800], gap['a'][:,:800])
                self.assertEqual(report['seeds'], list(SEEDS))
                self.assertEqual(g.sum(-1).tolist(), report['g'])
                self.assertEqual(strict.sum(-1).tolist(), report['g_strict'])
                self.assertEqual(dominance(d, ok, g), report['dominance'])
                self.assertTrue(report['dominance']['hard_ge_binary_on_all_views'])
                for k in ARMS:
                    losses = (g & ~ok[k][:,:800].all(-1)).sum(-1)
                    self.assertEqual(losses.tolist(), report['arms'][k]['G']['counts'])

    def test_data_dependent_threshold_minimum_from_csv(self):
        counts = np.loadtxt(SCORES / 'hidden_frontier.csv', skiprows=1, delimiter=',')
        self.assertEqual(counts.shape, (7337, 6))
        self.assertTrue(np.all(np.diff(counts[:,0]) > 0))
        self.assertAlmostEqual(np.min(counts[:,4:].sum(-1)), 8.25)
        self.assertFalse(((counts[:,4] <= 3.) & (counts[:,5] <= 3.)).any())


if __name__ == '__main__':
    unittest.main()
