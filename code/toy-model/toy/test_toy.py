"""No data or sweep required. Run with python -m unittest toy.test_toy."""

from copy import deepcopy
import unittest
from unittest.mock import patch

import torch

from . import train as t
from .analyze_mechanism import match, verdict, SEEDS
from .shared import collapse_step, crossing, cv


class ToyChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.random.default_generator.manual_seed(99)
        self.ref = t.Policy().requires_grad_(False)

    def test_verifiers_and_expectations(self):
        for tag in (t.A, t.B):
            data = [t.prompts(tag, s) for s in ("train", "val", "test")]
            self.assertEqual(len(torch.cat(data).unique(dim=0)), t.V**3)
            p = data[-1]
            out = torch.cartesian_prod(torch.arange(t.V), torch.arange(t.V)).repeat(
                len(p), 1
            )
            p = p.repeat_interleave(t.V**2, 0)
            ok = t.success(p, out)
            self.assertEqual(
                ok.sum().item(), len(data[-1]) * (t.V if tag == t.A else 1)
            )
            prob = t.selected(self.ref(p, out[:, 0]), out).sum(1).exp()
            expected = prob[ok].sum() / len(data[-1])
            self.assertAlmostEqual(
                expected.item(), t.scores(self.ref, "test")[tag - t.A], places=6
            )
        p = torch.tensor([[t.A, 0, 1, 2], [t.B, 0, 1, 2]])
        self.assertEqual(
            t.success(p, torch.tensor([[3, 1], [1, 2]])).tolist(), [True, True]
        )
        self.assertEqual(
            t.success(p, torch.tensor([[1, 2], [2, 1]])).tolist(), [False, False]
        )

    def test_waves_and_frozen_reference(self):
        anchor = deepcopy(self.ref.state_dict())
        cache = t.bank(self.ref)
        self.assertEqual(t.evaluate(self.ref, cache, 0)["kl_sum"], 0)
        streams = {}
        first_step = {}
        for arm in ("k1", "k8", "repeat8", "beta8"):
            model = deepcopy(self.ref).requires_grad_(True)
            rng = torch.Generator().manual_seed(102)
            with patch.object(t, "sample", wraps=t.sample) as sampler:
                it = t.updates(model, self.ref, t.B, rng, 16, *t.ARMS[arm])
                rows = [next(it)]
                first_step[arm] = deepcopy(model.state_dict())
                rows.extend(it)
            streams[arm] = [
                torch.cat([c.args[j] for c in sampler.call_args_list]) for j in (1, 2)
            ]
            k, repeat, _ = t.ARMS[arm]
            self.assertEqual(sampler.call_count, 16 // k)
            self.assertEqual(
                len(streams[arm][0]), 16 * t.BATCH * t.GROUP // (k if repeat else 1)
            )
            for i, r in enumerate(rows):
                self.assertEqual(r["lag"], i % k)
                self.assertEqual(
                    r["first_id"], (i - i % k if repeat else i) * t.BATCH * t.GROUP
                )
                if r["lag"] == 0:
                    self.assertAlmostEqual(r["ratio_min"], 1, places=5)
                    self.assertAlmostEqual(r["ratio_max"], 1, places=5)
                    self.assertEqual(r["clip"], 0)
            if k == 8:
                self.assertGreater(rows[7]["ratio_std"], 0)
            self.assertGreater(t.evaluate(model, cache, 16)["kl_sum"], 0)
            if not repeat:
                torch.testing.assert_close(streams[arm], streams["k1"], rtol=0, atol=0)
            torch.testing.assert_close(first_step[arm], first_step["k1"])
        torch.testing.assert_close(anchor, self.ref.state_dict(), rtol=0, atol=0)

    def test_clipped_token_loss_and_corrected_kl(self):
        ratios = torch.tensor([[1.5, 0.7], [0.5, 1.3]], dtype=torch.double)
        loss, _ = t.objective(
            ratios.log(), torch.zeros_like(ratios), torch.tensor([[1.0], [-1.0]])
        )
        self.assertAlmostEqual(loss.item(), -(1.2 + 0.7 - 0.8 - 1.3) / 4)
        # Integrate over the behavior distribution to check value and gradient.
        logits = torch.tensor([0.1, -0.4, 1.0], dtype=torch.double, requires_grad=True)
        lp = logits.log_softmax(0)
        old = torch.tensor([0.5, 0.2, 0.3], dtype=torch.double)
        ref = torch.tensor([0.3, 0.4, 0.3], dtype=torch.double).log()
        penalty = sum(
            q * t.objective(cur, q.log(), torch.zeros_like(cur), r, 1.0)[0]
            for q, cur, r in zip(old, lp, ref)
        )
        exact = (lp.exp() * (lp - ref)).sum()
        torch.testing.assert_close(penalty, exact)
        grad = torch.autograd.grad(penalty, logits, retain_graph=True)
        torch.testing.assert_close(grad, torch.autograd.grad(exact, logits))

    def test_unclipped_ratio_is_differentiable(self):
        # Both entries would be suppressed by the original surrogate.
        old = torch.tensor([[0.25, 0.5]]).log()
        cur = torch.tensor([[0.5, 0.25]]).log().requires_grad_(True)
        adv = torch.tensor([[1.0, -1.0]])
        loss, ratio = t.objective(cur, old, adv, eps=float("inf"))
        torch.testing.assert_close(ratio, torch.tensor([[2.0, 0.5]]))
        torch.testing.assert_close(torch.autograd.grad(loss, cur)[0], -ratio * adv / 2)
        clipped, _ = t.objective(cur, old, adv)
        torch.testing.assert_close(
            torch.autograd.grad(clipped, cur)[0], torch.zeros_like(cur)
        )

    def test_conflicting_tasks(self):
        a, b = t.prompts(t.A, "test"), t.prompts(t.B, "test")
        reverse = b[:, [3, 2]]
        self.assertTrue(t.success(b, reverse, True).all())
        self.assertFalse(t.success(a, reverse, True).any())
        self.assertEqual(t.success(a, b[:, 2:]).sum().item(), 6)
        reverse[:, 1] = (reverse[:, 1] + 1) % 6
        self.assertTrue(t.success(a, reverse, True).all())
        self.assertFalse(t.success(b, reverse, True).any())
        # Sum all verifiably correct continuations independent of scores().
        out = torch.cartesian_prod(torch.arange(t.V), torch.arange(t.V)).repeat(
            len(a), 1
        )
        for p, score in zip([a, b], t.scores(self.ref, "test", True)):
            queries = p.repeat_interleave(t.V**2, 0)
            prob = t.selected(self.ref(queries, out[:, 0]), out).sum(1).exp()
            expected = prob[t.success(queries, out, True)].sum() / len(p)
            self.assertAlmostEqual(expected.item(), score, places=6)

    def test_diagnostics_and_paired_streams(self):
        def wave(k, n, lr=t.LR):
            model = deepcopy(self.ref).requires_grad_(True)
            initial = last = deepcopy(model.state_dict())
            rng = torch.Generator().manual_seed(123)
            with patch.object(t, "sample", wraps=t.sample) as sampler:
                rows = []
                for row in t.updates(
                    model,
                    self.ref,
                    t.B,
                    rng,
                    n,
                    k,
                    lr=lr,
                    stream_steps=t.STEPS,
                    diagnostics=True,
                ):

                    def distance(state):
                        return (
                            sum(
                                (w - state[key]).double().square().sum().item()
                                for key, w in model.state_dict().items()
                            )
                            ** 0.5
                        )

                    self.assertAlmostEqual(row["delta"], distance(last), places=5)
                    self.assertAlmostEqual(row["drift"], distance(initial), places=5)
                    self.assertLessEqual(row["blocked"], row["clip"])
                    if row["lag"] == 0:
                        self.assertAlmostEqual(row["abs_log_ratio"], 0, places=6)
                    rows.append(row)
                    last = deepcopy(model.state_dict())
            return rows, [
                torch.cat([c.args[j] for c in sampler.call_args_list]) for j in (1, 2)
            ]

        base, streams = wave(1, 36)
        stale, other = wave(32, 32)
        scaled, _ = wave(8, 8, t.LR / 8)
        for stream, prefix in zip(streams, other):
            torch.testing.assert_close(stream[: len(prefix)], prefix, rtol=0, atol=0)
        self.assertAlmostEqual(base[0]["delta"], stale[0]["delta"], places=5)
        self.assertAlmostEqual(base[0]["delta"], 8 * scaled[0]["delta"], places=5)
        self.assertGreater(stale[-1]["abs_log_ratio"], 0)

    def test_chronology(self):
        points = [
            dict(step=i, gain=g, loss=y, kl=y / 2)
            for i, (g, y) in enumerate(zip([0, 4, 2, 6], [0, 2, 6, 10]))
        ]
        self.assertEqual(crossing(points, 3)["loss"], 1.5)
        self.assertEqual(crossing(points, 3, last=True)["kl"], 3.5)
        self.assertEqual(collapse_step([1] * 8 + [0] * 24), 32)

    def test_clipping_interaction_requires_more_than_loss_of_significance(self):
        c = dict(
            clipped=[0.6, 0.4, 0.8],
            unclipped=[0, -0.4, 0.4],
            interaction=[0.6, 0.1, 1.1],
            kl8_change=[-0.01, -0.02, 0.001],
        )
        self.assertEqual(
            verdict(c),
            dict(
                clipped_positive=True,
                removed=False,
                contributes=True,
                less_matched_kl=False,
            ),
        )
        self.assertTrue(verdict(dict(c, unclipped=[0, -0.1, 0.1]))["removed"])
        self.assertTrue(verdict(dict(c, unclipped=[-0.3, -0.5, -0.1]))["removed"])

    def test_gain_gate_and_matched_sign(self):
        group = {"k1": 1, "k2": 2, "scaled2": 2}
        runs = {}
        for s in SEEDS:
            for i, a in enumerate(group):
                runs["original", a, s] = dict(
                    history=[
                        dict(
                            delta=0.1, abs_log_ratio=0, blocked=0, drift=0.1, reward=0.2
                        )
                    ]
                    * 2,
                    points=[
                        dict(step=0, a=0.8, b=0.2, kl_sum=0, tokens=1),
                        dict(step=2, a=0.7 + 0.01 * i, b=0.3, kl_sum=0.1, tokens=1),
                    ],
                )
        row = match(runs, "original", group, 2)["arms"]["scaled2"]
        self.assertAlmostEqual(row["retention_vs_k1"][0], 1.2)
        self.assertAlmostEqual(row["retention_vs_fixed"][0], 0.6)
        runs["original", "scaled2", SEEDS.start]["points"][-1]["b"] = 0.229
        report = match(runs, "original", group, 2)
        self.assertEqual(report["status"], "withheld")
        self.assertEqual(report["arms"]["scaled2"]["status"], "not matched")
        self.assertNotIn("retention_vs_k1", report["arms"]["scaled2"])

    def test_k_extrapolation(self):
        rows = [
            dict(id=f"{s}-{k}", k=k, x=s, y=2 * s + j)
            for s in (1, 2, 3)
            for j, k in enumerate((1, 2, 4, 8))
        ]
        result = cv(rows, "k")
        self.assertAlmostEqual(result["rmse"]["kl"], (20 / 9) ** 0.5)
        self.assertEqual(result["rmse"]["kl_plus_log2k"], 0)
        self.assertEqual(
            [len(f["extrapolate_log2k"]) for f in result["folds"]], [3, 0, 0, 3]
        )
