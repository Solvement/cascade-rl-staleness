"""Synthetic tests for the frozen shared policy. No external datasets."""

import base64
import hashlib
import json
import tempfile
import unittest
import zlib
from pathlib import Path

import head
import torch


def artificial():
    g = torch.Generator().manual_seed(8202)
    features, train = {}, {}
    for task in ("a", "b"):
        for i in range(72):
            k = f"{task}-{i:04d}"
            x = 0.05 * torch.randn(2, 192, generator=g)
            x[:, (i % 4 + 4 * (task == "b")) * 24 : (i % 4 + 4 * (task == "b") + 1) * 24] += 0.5
            z = torch.randn(2, 4, generator=g)
            z[0, 1] += 2.0
            z[1, 3] += 2.0
            features[k] = dict(x=torch.nn.functional.normalize(x), z=z)
            if i < 64:
                train[k] = dict(task=task, y=i % 4)
    return features, train


class TestHead(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.num_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.features, cls.train = artificial()
        cls.temp = tempfile.TemporaryDirectory()
        cls.out = Path(cls.temp.name)
        head.run(cls.features, cls.train, cls.out, "cpu", seeds=(101,))

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()
        torch.set_num_threads(cls.num_threads)

    def record(self, arm):
        return json.loads((self.out / (arm + "-101.json")).read_bytes())

    def state(self, arm):
        return torch.load(self.out / (arm + "-101.pt"), map_location="cpu", weights_only=True)

    def test_no_future_normalization(self):
        state = self.state("a")
        rows = [self.features[k]["x"] for k in sorted(self.train) if self.train[k]["task"] == "a"]
        mu, sd = head.fit_scale(torch.stack(rows))
        torch.testing.assert_close(mu, state["mu"])
        torch.testing.assert_close(sd, state["sd"])
        self.assertFalse(
            torch.equal(mu, torch.stack([f["x"] for f in self.features.values()]).mean((0, 1)))
        )

    def test_seeds_and_order(self):
        for t in ("a", "b"):
            batches = head.schedule(self.train, t, 101)
            self.assertEqual(len(batches), 16)
            ids = [i for b in batches for i in b]
            for i, row in self.train.items():
                self.assertEqual(ids.count(i), 4 * int(row["task"] == t))
            for b in batches:
                self.assertEqual(
                    [self.train[i]["y"] for i in b], [y for y in range(4) for _ in range(4)]
                )
            self.assertNotEqual(batches, head.schedule(self.train, t, 202))

    def test_all_forks_reconstruct(self):
        base = self.record("base")
        held = sorted(set(self.features) - set(self.train))
        x, z = [torch.stack([self.features[k][f] for k in held]) for f in ("x", "z")]
        self.assertEqual(set(base["logits"]), set(held))
        self.assertEqual(base["logits"], dict(zip(held, z.tolist())))
        self.assertTrue(torch.equal(head.initial(z).argmax(-1), z.argmax(-1)))
        a, b = self.record("a"), self.record("b")
        self.assertEqual(a["parent"], b["parent"])
        self.assertEqual(a["parent"], base["final"])
        self.assertEqual(len(list(self.out.glob("*.json"))), 3 + len(head.ARMS))
        for arm in ("a", "b") + head.ARMS:
            rec = self.record(arm)
            s = self.state(arm)
            self.assertEqual(hashlib.sha256(head.blob(s["weight"])).hexdigest(), rec["final"])
            self.assertEqual(set(rec["logits"]), set(held))
            final = torch.tensor([rec["logits"][k] for k in held])
            torch.testing.assert_close(head.predict(s, x, z), final, atol=1e-5, rtol=1e-5)
            self.assertEqual(len(rec["history"]), 16)
            if arm in head.ARMS:
                self.assertEqual(rec["parent"], a["final"])
                self.assertEqual(rec["order"], b["order"])
                self.assertEqual(
                    rec["details"]["extra_actions"],
                    16 * 4 * 32 if arm in ("uniform", "gain") else 0,
                )
            if arm in head.PROJECT:
                self.assertLess(rec["details"]["max_logit_drift"], 1e-4)
        self.assertEqual(self.record("plain")["lr"], self.record("slow")["lr"] * 2)
        self.assertEqual(
            self.record("uniform")["details"]["kept"], self.record("random")["details"]["kept"]
        )
        self.assertEqual(
            self.record("gain")["details"]["kept"], self.record("gainproj")["details"]["kept"]
        )

    def test_reward_reconstruction(self):
        for arm in ("a", "b", "uniform", "edge", "cross", "plain"):
            rec = self.record(arm)
            raw = zlib.decompress(base64.b64decode(rec["draws"]))
            order = head.schedule(self.train, "a" if arm == "a" else "b", 101)
            actions = torch.tensor(list(raw)).view(len(order), 16, 2, 32)
            gold = torch.tensor([[self.train[k]["y"] for k in b] for b in order])
            reward = (gold[:, :, None, None] == actions).float().mean((1, 2, 3))
            self.assertEqual(reward.tolist(), [row[1] for row in rec["history"]])
        with self.assertRaises(FileExistsError):
            head.run(self.features, self.train, self.out, "cpu", seeds=(101,))

    def test_memory_requires_success(self):
        keys = [str(i) for i in range(124)]
        train = {k: dict(y=0) for k in keys}
        # First view success missing for ID 0, second missing for ID 1.
        a = torch.zeros(1, len(keys), 2, 32, dtype=torch.uint8)
        a[0, 0, 0] = 1
        a[0, 1, 1] = 1
        z = {k: [[0.0, 1.0 + i, 0.0, 0.0], [0.0, 1.0 + i, 0.0, 0.0]] for i, k in enumerate(keys)}
        win = {k: [[2.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0]] for k in keys}
        win["2"][0][1] = 2.0  # Final tie, ineligible for every arm.
        win["3"][1][1] = 3.0  # Final failure on the second view.
        z["4"][0][0] = 5.0  # No strict reversal on the first view.
        rec = head.memory(train, [keys], a, z, win, 101, "cross", 4)
        self.assertEqual(rec["eligible"], 122)
        self.assertEqual(rec["crossing"], 119)
        self.assertEqual(rec["kept_cross"], 96)
        self.assertEqual(set(rec["kept"]), set(keys[-96:]))
        self.assertTrue(all(all(v) for v in rec["successful_views"].values()))
        self.assertFalse(rec["batches"])

    def test_exact_projection(self):
        g = torch.Generator().manual_seed(4)
        # Exercise repeated rows and rank deficiency independently of the head.
        x = torch.randn(14, 1, 40, generator=g).expand(-1, 2, -1)
        w, a = [torch.randn(4, 40, generator=g) for _ in range(2)]
        q = head.rowspace(x)
        self.assertEqual(q.shape, (40, 14))
        new = head.restrict(w, a, q)
        torch.testing.assert_close(x @ new.T, x @ a.T, atol=1e-5, rtol=1e-5)
        self.assertGreater(float(torch.linalg.vector_norm(new - a)), 1.0)


if __name__ == "__main__":
    unittest.main()
