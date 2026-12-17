"""Refit a shared readout on CPU under two losses, crossing choices at the A/B boundary."""
from pathlib import Path
import argparse
import hashlib
import json
import platform
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
TRAIN = HERE.parent / "train"
WORK = Path.home() / "acquired-routing-work"
sys.path.insert(0, str(TRAIN))
sys.path.insert(0, str(HERE.parent))
import head  # noqa: E402
from control.analyze import canonical, load, KEYS  # noqa: E402

METHODS = ("pg", "ce")
SEEDS = (101, 202, 303)


def panel(folder, name):
    raw = (folder / (name + ".json")).read_bytes()
    expected = json.loads((TRAIN / "expected.json").read_bytes())["panels"]
    if hashlib.sha256(raw).hexdigest() != expected[name]:
        raise ValueError("Input does not match the original split: " + name)
    return json.loads(raw)


def stack(cache, ids):
    rows = torch.load(cache, map_location="cpu", weights_only=True)
    if not set(ids).issubset(rows):
        raise ValueError("The cache is incomplete.")
    x, z = [torch.stack([rows[k][field] for k in ids]).float() for field in ("x", "z")]
    if x.shape != (len(ids), 2, 8192) or z.shape != (len(ids), 2, 4):
        raise ValueError("Unexpected input dimensions.")
    if not torch.isfinite(x).all() or not torch.isfinite(z).all():
        raise ValueError("Invalid features.")
    return x, z


def ce_loss(scores, y):
    """Use the correct queue directly and retain the policy's entropy term."""
    logp = F.log_softmax(scores.float() / 2., dim=-1)
    entropy = -(logp.exp() * logp).sum(dim=-1).mean()
    return F.nll_loss(logp, y) - .02 * entropy


def phase(method, task, seed, data, parent):
    """A fresh optimizer for each stage. No replay or teacher calls."""
    x, z, ids, train, idx = data
    order = head.schedule(train, task, seed)
    if len(order) != 96 or any(len(batch) != 16 for batch in order):
        raise ValueError("Wrong number or size of batches.")
    if method == "pg":
        w, used, _, record = head.train_arm("a" if task == "a" else "plain",
                                            seed, data, parent)
        if used != order or record["details"]["sampled"] != 98_304:
            raise ValueError("Unexpected PG schedule or feedback budget.")
        return w
    if method != "ce":
        raise ValueError("Unknown loss.")
    w = torch.nn.Parameter(parent.clone())
    opt = torch.optim.AdamW([w], lr=head.LR, weight_decay=0.)
    for keys in order:
        opt.zero_grad(set_to_none=True)
        b = torch.tensor([idx[k] for k in keys])
        y = torch.tensor([train[k]["y"] for k in keys]).repeat_interleave(2)
        scores = z[b] + x[b] @ w.T
        loss = ce_loss(scores.reshape(-1, 4), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([w], 1., error_if_nonfinite=True)
        opt.step()
    return w.detach()


def decisions(scores):
    """A tied top action never counts as a correct decision."""
    maximum, winner = scores.max(dim=-1)
    tie = (scores == maximum[..., None]).sum(dim=-1) > 1
    return winner.masked_fill(tie, -1)


def predict(mode, features, train, test):
    ids = sorted(train)
    if mode == "visible":
        x0, z0 = stack(features / "features.pt", ids)
        xt, zt = stack(features / "visible.pt", test)
    else:
        xx, zz = stack(features / "hidden.pt", ids + test)
        x0, xt = xx.split([len(ids), len(test)])
        z0, zt = zz.split([len(ids), len(test)])
    aa = [i for i, k in enumerate(ids) if train[k]["task"] == "a"]
    mu, sd = head.fit_scale(x0[aa])
    x, z = head.matrix(x0, mu, sd), head.initial(z0)
    data = x, z, ids, train, {k: i for i, k in enumerate(ids)}
    h, base = head.matrix(xt, mu, sd), head.initial(zt)
    zero = x.new_zeros(4, x.shape[-1])
    out = {"frozen": decisions(zt)}
    for s in SEEDS:
        for first in METHODS:
            anchor = phase(first, "a", s, data, zero)
            out[first, s] = decisions(base + h @ anchor.T)
            for second in METHODS:
                final = phase(second, "b", s, data, anchor)
                out[first, second, s] = decisions(base + h @ final.T)
    return out


def counts(initial, after_a, after_b, y, mask):
    a, b = mask, ~mask
    f = initial == y[:, None]
    before = (after_a == y[:, None]).all(1)
    after = (after_b == y[:, None]).all(1)
    gained = a & ~f.any(1) & before
    lost = gained & ~after
    if not gained.any():
        raise ValueError("No acquired cases for this seed.")
    return dict(a_at_a=int(before[a].sum()), b_at_a=int(before[b].sum()),
                a_at_b=int(after[a].sum()), b_at_b=int(after[b].sum()),
                g=int(gained.sum()), lost=int(lost.sum()),
                g_loss=float(lost.sum().item() / gained.sum().item()))


def summarize(rows, ids, truth):
    if set(truth) != set(ids):
        raise ValueError("Evaluation labels do not match the held-out set.")
    y = torch.tensor([truth[k]["y"] for k in ids])
    a = torch.tensor([truth[k]["task"] == "a" for k in ids])
    if int(a.sum()) != 800 or int((~a).sum()) != 800:
        raise ValueError("Unexpected panel size.")
    result = {}
    for first in METHODS:
        for second in METHODS:
            runs = [dict(seed=s, **counts(rows["frozen"], rows[first, s],
                                          rows[first, second, s], y, a)) for s in SEEDS]
            mean = {k: sum(r[k] for r in runs) / (len(runs) * 800)
                    for k in ("a_at_a", "b_at_a", "a_at_b", "b_at_b")}
            mean["g_loss"] = sum(r["g_loss"] for r in runs) / len(runs)
            key = first + "_" + second
            result[key] = dict(mean=mean, runs=runs)
            print(key, *(f"{k}={v:.2%}" for k, v in mean.items()),
                  "lost/G", " ".join(f"{r['lost']}/{r['g']}" for r in runs), flush=True)
    # Store no identifiers, labels, text or source order. Each task is sorted independently.
    all_bits = []
    for name in KEYS:
        if name == "neither":
            neither = ~(rows["frozen"] == y[:, None]).any(1)
            all_bits.append(neither[None, :].expand(len(SEEDS), -1))
        else:
            stem = tuple(name.split("_"))
            all_bits.append(torch.stack([(rows[stem + (s,)] == y[:, None]).all(1) for s in SEEDS]))
    bits = torch.stack(all_bits).numpy()
    return result, {"a": canonical(bits[:, :, a.numpy()]), "b": canonical(bits[:, :, ~a.numpy()])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=WORK / "data")
    parser.add_argument("--features", type=Path, default=WORK / "features")
    parser.add_argument("--out", type=Path, default=WORK / "out" / "control")
    parser.add_argument("--verify", action="store_true", help="Also compare with saved aggregate counts.")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if (tuple(head.SEEDS), head.K, head.LR, head.SCALE) != (SEEDS, 32, .06, .1):
        raise ValueError("Unexpected reference hyperparameters.")
    train = panel(args.data, "train")
    test = sorted(panel(args.data, "confirm"))
    if set(test) & set(train):
        raise ValueError("Training and evaluation overlap.")
    predictions = {m: predict(m, args.features, train, test) for m in ("visible", "hidden")}
    truth = panel(args.data, "confirm_truth")
    output = {"python": platform.python_version(), "torch": str(torch.__version__),
              "device": "cpu", "per_task": 800}
    bits = {}
    for mode, preds in predictions.items():
        print(mode)
        output[mode], grouped = summarize(preds, test, truth)
        bits.update({mode + "_" + k: v for k, v in grouped.items()})
    if args.verify:
        reference = json.loads((HERE / "results.json").read_bytes())
        if any(output[m] != reference[m] for m in predictions):
            raise ValueError("Results differ from the saved CPU run.")
        reference_bits = load(HERE / "outcomes.npz")
        for key, array in bits.items():
            if any(not np.array_equal(reference_bits[key][k], row) for k, row in zip(KEYS, array)):
                raise ValueError("Outcome patterns differ from the saved CPU run.")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf8")
    np.savez_compressed(args.out / "outcomes.npz", **bits)


if __name__ == "__main__":
    main()
