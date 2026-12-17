import unittest

import envelope as e
import torch


class Gates(unittest.TestCase):
    def test_bound(self):
        h = torch.tensor([[[2.0, 4.0, -2.0, -4.0], [2.0, 3.0, 2.0, 1.0]]])
        d = torch.tensor([[[10.0, 0.0, 0.0, 0.0], [0.0, 0.0, 20.0, 0.0]]])
        self.assertAlmostEqual(e.limits(h, d).item(), 0.005)
        self.assertEqual(e.limits(h, torch.zeros_like(h)).item(), 1.0)
        with self.assertRaises(ValueError):
            e.limits(torch.zeros_like(h), d)

    def test_envelope(self):
        knots = torch.tensor([0.2, 0.6, 0.2, 0.4])
        u = torch.tensor([0.1, 0.6, 0.25, 0.3])
        s = torch.tensor([0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8])
        self.assertTrue(
            torch.equal(e.scale(s, knots, u), torch.tensor([0.1, 0.1, 0.3, 0.3, 0.6, 0.6, 1.0]))
        )

    def test_loo(self):
        rng = torch.Generator().manual_seed(81)
        x = torch.randn(19, 23, generator=rng)
        t = torch.randn(19, generator=rng)
        _, loo = e.ridge(x, t)
        for i in range(19):
            keep = torch.arange(19) != i
            w, _ = e.ridge(x[keep], t[keep])
            self.assertAlmostEqual(loo[i].item(), (x[i] @ w).item(), places=5)

    def test_memory_protection(self):
        rng = torch.Generator().manual_seed(32)

        def sample(*shape):
            return torch.randn(*shape, generator=rng)

        v, u = sample(20, 2, 64), sample(45, 2, 64)
        a, b = sample(4, 64), sample(4, 64)
        z = sample(20, 2, 4)
        c = z + v @ a.T
        i = c.argmax(-1, keepdim=True)
        for name in ("shield", "hard", "flat", "randomcap"):
            state = e.fit(name, v, u, c, a, b)
            p, _ = e.predict(v, z, state)
            self.assertTrue(torch.all(p.gather(-1, i) - p + 1e-5 >= 0.9 * (c.gather(-1, i) - c)))


if __name__ == "__main__":
    unittest.main()
