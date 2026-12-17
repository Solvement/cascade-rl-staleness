"""Two-view frozen-feature RL. Only train.json supplies labels. See REPLAY.md."""

import base64
import hashlib
import json
import os
import random
import time
import zlib

import torch
import torch.nn.functional as F
from bandit import pg
from earned import gain, margins

SEEDS = (101, 202, 303)
PROJECT = ("cross", "random", "gainproj")
AUX = ("edge", "generic", "scramble", "gain", "uniform", "kl")
ARMS = ("plain", "slow") + AUX + PROJECT
LR = 0.06
SCALE = 0.1
K = 32


def digest(b):
    return hashlib.sha256(b).hexdigest()


def blob(t):
    return t.detach().cpu().contiguous().numpy().tobytes()


def packed(t):
    return base64.b64encode(zlib.compress(blob(t.to(torch.uint8)))).decode("ascii")


def fit_scale(x):
    """A training set only, with no labels or future task statistics."""
    v = x.float().flatten(0, 1)
    mu = v.mean(0)
    sd = v.std(0, unbiased=False)
    floor = 0.1 * sd.square().mean().sqrt()
    return mu, sd.clamp_min(floor.clamp_min(1e-6))


def matrix(x, mu, sd):
    v = F.normalize((x.float() - mu) / sd, dim=-1)
    return torch.cat([v, torch.ones_like(v[..., :1])], dim=-1)


def initial(z):
    return (z.float() - z.float().mean(-1, keepdim=True)) * SCALE


def predict(state, x, z):
    """Deploy a saved .pt dictionary on a batch, same task and feature convention."""
    if state["scale"] != SCALE:
        raise ValueError("Unexpected scale")
    v = matrix(x, state["mu"].to(x.device), state["sd"].to(x.device))
    return initial(z.to(x.device)) + v @ state["weight"].to(x.device).T


def schedule(train, task, seed):
    rng = random.Random(seed + (901 if task == "a" else 302))
    groups = [
        sorted(k for k, row in train.items() if row["task"] == task and row["y"] == c)
        for c in range(4)
    ]
    if len(set(map(len, groups))) != 1 or not groups[0] or len(groups[0]) % 4:
        raise ValueError("Require equal class sizes divisible by 4")
    out = []
    for _ in range(4):
        for g in groups:
            rng.shuffle(g)
        for i in range(0, len(groups[0]), 4):
            out.append([k for g in groups for k in g[i : i + 4]])
    return out


def rowspace(x):
    """Orthonormal basis for old augmented features, computed in FP64."""
    g = x.flatten(0, 1).double()
    e, v = torch.linalg.eigh(g @ g.T)
    keep = e > 1e-12 * e[-1]
    q = (g.T @ v[:, keep]) / e[keep].sqrt()
    return q.float().contiguous()


def restrict(w, anchor, q):
    delta = w - anchor
    return anchor + delta - (delta @ q) @ q.T


def memory(train, order, draws, z0, za, seed, arm, steps):
    """Success verifier traces only. Use both views to rank cross candidates."""
    success = {k: [False, False] for batch in order for k in batch}
    for keys, samples in zip(order, draws.tolist(), strict=True):
        for k, views in zip(keys, samples, strict=True):
            for j, actions in enumerate(views):
                if train[k]["y"] in actions:
                    success[k][j] = True

    def gaps(rows, k):
        y = train[k]["y"]
        return [v[y] - max(v[:y] + v[y + 1 :]) for v in rows[k]]

    pool, crossing, priority = [], [], {}
    for k in sorted(success):
        m = gaps(za, k)
        if not success[k][0] or m[0] <= 0:
            continue
        pool.append(k)
        z = gaps(z0, k)
        if success[k][1] and m[1] > 0 and max(z) < 0:
            crossing.append(k)
            priority[k] = min(-a * b / (b - a) for a, b in zip(z, m))
    if len(pool) < 4:
        raise ValueError("Less than four rewarded canonical successes in A")
    rng = random.Random(776 + seed)
    rng.shuffle(pool)
    if arm in ("gain", "gainproj"):
        pool.sort(key=lambda k: -gain(z0[k][0], za[k][0], train[k]["y"]))
    elif arm == "cross":
        pool.sort(key=lambda k: -priority.get(k, 0.0))
    kept = sorted(pool[:96])
    chosen = kept.copy()
    batches = []
    while len(batches) < steps:
        rng.shuffle(chosen)
        batches += [chosen[i : i + 4] for i in range(0, len(chosen) - 3, 4)]
    return dict(
        eligible=len(pool),
        crossing=len(crossing),
        kept=kept,
        kept_cross=len(set(crossing) & set(kept)),
        batches=batches[:steps] if arm in AUX else [],
        successful_views={k: success[k] for k in kept},
    )


def train_arm(arm, seed, data, w0, mem=None):
    x, z, ids, train, idx = data
    device = x.device
    task = "a" if arm == "a" else "b"
    order = schedule(train, task, seed)
    steps = len(order)
    lr = LR / 2 if arm == "slow" else LR
    rng = torch.Generator(device=device).manual_seed(seed + (11 if task == "a" else 37))
    auxrng = torch.Generator(device=device).manual_seed(43000 + seed)
    w = torch.nn.Parameter(w0.clone())
    opt = torch.optim.AdamW([w], lr=lr, weight_decay=0.0)

    def indices(keys):
        return torch.tensor([[idx[k] for k in batch] for batch in keys], device=device)

    batches = indices(order)
    y = torch.tensor([train[k]["y"] if k in train else -1 for k in ids], device=device)
    note = dict(extra_examples=0, extra_actions=0, sampled=steps * 16 * 2 * K)
    if mem:
        roster, z0, za = mem
        note.update(roster)
        if arm in PROJECT:
            selected = torch.tensor([idx[k] for k in roster["kept"]], device=device)
            ref = x[selected]
            q = rowspace(ref)
            note.update(rank=q.shape[1], extra_examples=len(selected) * 2)
        else:
            mb = indices(roster["batches"])
            note["extra_examples"] = 4 * steps
            if arm in ("uniform", "gain"):
                note["extra_actions"] = 4 * steps * K
            if arm in ("edge", "generic", "scramble"):
                target = torch.tensor(
                    [
                        [margins(z0[k][0], za[k][0], train[k]["y"], arm) for k in b]
                        for b in roster["batches"]
                    ],
                    device=device,
                )
            else:
                t = torch.tensor([[za[k][0] for k in b] for b in roster["batches"]], device=device)
                t = (t / 2).log_softmax(-1)
    trace, draws, extras = [], [], []
    for i in range(steps):
        opt.zero_grad(set_to_none=True)
        b = batches[i]
        out = z[b] + x[b] @ w.T
        labels = y[b, None].expand(-1, 2).reshape(-1)
        loss, stats, acts = pg(out.reshape(-1, 4), labels, rng, K)
        draws.append(acts.view(-1, 2, K))
        aux = loss.detach().new_zeros(())
        diag = aux
        if arm in AUX:
            m = mb[i]
            score = z[m, 0] + x[m, 0] @ w.T
            if arm in ("edge", "generic", "scramble"):
                gap = score.gather(1, y[m, None]) - score
                short = (target[i] - gap).amax(1).relu()
                aux = 0.25 * short.mean()
                diag = (short > 0).float().mean()
            else:
                kl = (t[i].exp() * (t[i] - (score / 2).log_softmax(-1))).sum(-1).mean()
                diag = kl.detach()
                if arm == "kl":
                    aux = 0.5 * kl
                else:
                    pol, _, sample = pg(score, y[m], auxrng, K)
                    extras.append(sample)
                    aux = 0.5 * (pol + 0.1 * kl)
        (loss + aux).backward()
        norm = torch.nn.utils.clip_grad_norm_([w], 1.0)
        opt.step()
        with torch.no_grad():
            if arm in PROJECT:
                w.copy_(restrict(w, w0, q))
            trace.append(torch.stack([loss.detach(), *stats, norm, aux.detach(), diag.detach()]))
    hist = torch.stack(trace)
    if not torch.isfinite(hist).all() or not torch.isfinite(w).all():
        raise ValueError("Nonfinite update")
    if arm in PROJECT:
        note["max_logit_drift"] = float((ref @ (w.detach() - w0).T).abs().max())
    if extras:
        note["extra_draws"] = packed(torch.stack(extras))
    records = dict(
        lr=lr,
        order=digest(json.dumps(order, separators=(",", ":")).encode()),
        history=hist.tolist(),
        details=note,
        steps=steps,
        shift=float(torch.linalg.vector_norm(w.detach() - w0)),
    )
    return w.detach(), order, torch.stack(draws), records


def run(features, train, root, device, seeds=SEEDS, meta=None):
    root.mkdir(exist_ok=True, parents=True)
    if any((root / f"base-101.{suffix}").exists() for suffix in ("json", "pt")):
        raise FileExistsError("Use a fresh output directory")
    ids = sorted(features)
    idx = {k: i for i, k in enumerate(ids)}
    if not set(train) < set(ids) or {v["task"] for v in train.values()} != {"a", "b"}:
        raise ValueError("Expected A, B and held-out rows")
    if not all(type(r["y"]) is int and r["y"] in range(4) for r in train.values()):
        raise ValueError("Invalid action")
    x0, z0 = [
        torch.stack([features[k][field] for k in ids]).detach().to(device, torch.float32)
        for field in ("x", "z")
    ]
    if (
        x0.ndim != 3
        or x0.shape[1] != 2
        or z0.shape != (len(ids), 2, 4)
        or not torch.isfinite(x0).all()
        or not torch.isfinite(z0).all()
    ):
        raise ValueError("Expected finite features and two views")
    seen = [k for k in ids if k in train and train[k]["task"] == "a"]
    held = [k for k in ids if k not in train]
    mu, sd = fit_scale(x0[[idx[k] for k in seen]])
    x, z = matrix(x0, mu, sd), initial(z0)
    data = x, z, ids, train, idx
    blank = x.new_zeros(4, x.shape[-1])

    def table(ts, keys):
        return dict(zip(keys, ts[[idx[k] for k in keys]].tolist()))

    def save(arm, seed, w, score, info, cache=None):
        path = root / f"{arm}-{seed}"
        state = dict(weight=w.cpu(), mu=mu.cpu(), sd=sd.cpu(), scale=SCALE)
        if arm != "base":
            torch.save(state, path.with_suffix(".pt"))
        doc = dict(
            family="head",
            stage=arm,
            seed=seed,
            job=os.environ.get("SLURM_JOB_ID"),
            final=digest(blob(w)),
            params=w.numel(),
            logits=table(score, held),
            cache=cache,
            meta=meta or {},
            **info,
        )
        path.with_suffix(".json").write_text(
            json.dumps(doc, allow_nan=False, separators=(",", ":")), encoding="utf8"
        )
        hist = info.get("history")
        if hist:
            print(
                "DONE",
                arm,
                seed,
                "reward per epoch",
                [
                    round(sum(v[1] for v in hist[j : j + len(hist) // 4]) / (len(hist) // 4), 3)
                    for j in range(0, len(hist), len(hist) // 4)
                ],
                "seconds",
                round(info["seconds"], 3),
                "cost",
                info["details"]["extra_examples"],
                flush=True,
            )

    base = table(z, seen)
    save("base", 101, blank, z0, dict(steps=0, history=[]), table(z0, seen))
    for seed in seeds:
        # Seed-matched A is always trained first. The B-only control starts at zero.
        anchor = old_order = old_draws = old = None
        for arm in ("a", "b") + ARMS:
            start = time.monotonic()
            origin = blank if arm in ("a", "b") else anchor
            mem = None
            if arm in AUX + PROJECT:
                rerun = memory(train, old_order, old_draws, base, old, seed, arm, len(old_order))
                mem = rerun, base, old
            w, order, actions, record = train_arm(arm, seed, data, origin, mem)
            score = z + x @ w.T
            if arm == "a":
                anchor = w.clone()
                old_order, old_draws, old = order, actions, table(score, seen)
            record.update(
                draws=packed(actions), parent=digest(blob(origin)), seconds=time.monotonic() - start
            )
            save(arm, seed, w, score, record, old if arm == "a" else None)
