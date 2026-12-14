"""CPU-only cascaded GRPO. Run from the repo root with python -m toy.train."""

import argparse
from copy import deepcopy
import gzip
import json
from pathlib import Path
import time

import torch
from torch import nn

V, A, B = 6, 6, 7
GROUP, BATCH, STEPS, EVERY = 8, 16, 144, 4
LR = 0.003
SEEDS = 48
ARMS = {f"k{k}": (k, False, 0.0) for k in (1, 2, 4, 8)}
ARMS.update(repeat8=(8, True, 0.0), beta8=(8, False, 0.05))


def prompts(tag, split="train"):
    # Reserve two disjoint sets with uniform coverage of every (x, y).
    d, x, y = torch.cartesian_prod(*[torch.arange(V)] * 3).T
    offset = (d - x - y) % V
    keep = {"test": offset == 0, "val": offset == 1, "train": offset >= 2}[split]
    return torch.stack([torch.full_like(x, tag), d, x, y], 1)[keep]


def stream(data, count, rng):
    return torch.cat(
        [
            data[torch.randperm(len(data), generator=rng)]
            for _ in range((count + len(data) - 1) // len(data))
        ]
    )[:count]


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(V + 2, 24)
        self.gru = nn.GRU(24, 48, batch_first=True)
        self.head = nn.Linear(48, V)

    def forward(self, p, first):
        tokens = torch.cat([p, first[:, None]], 1)
        return self.head(self.gru(self.emb(tokens))[0][:, -2:]).log_softmax(-1)


def selected(logp, out):
    return logp.gather(-1, out.unsqueeze(-1)).squeeze(-1)


def targets(p, conflict=False):
    """A suffix and B answer for each payload, independent of task tag."""
    if conflict:
        return (p[:, 2] + 1) % V, p[:, [3, 2]]
    return p[:, 2], p[:, 2:]


def success(p, out, conflict=False):
    suffix, answer = targets(p, conflict)
    return torch.where(p[:, 0] == A, out[:, 1] == suffix, (out == answer).all(1))


@torch.no_grad()
def sample(model, p, u):
    # u holds paired uniforms indexed by completion and position.
    def draw(lp, r):
        return (lp.exp().cumsum(-1) < r[:, None]).sum(1).clamp_max(V - 1)

    first = draw(model(p, p[:, 2])[:, 0], u[:, 0])
    logp = model(p, first)
    second = draw(logp[:, 1], u[:, 1])
    out = torch.stack([first, second], 1)
    return out, selected(logp, out)


@torch.no_grad()
def scores(model, split, conflict=False):
    # Exact T=1 expected reward. Sum over every possible unconstrained prefix.
    a, b = prompts(A, split), prompts(B, split)
    p = a.repeat_interleave(V, 0)
    first = torch.arange(V).repeat(len(a))
    lp = model(p, first)
    suffix = targets(p, conflict)[0]
    answer = targets(b, conflict)[1]
    joint = selected(lp, torch.stack([first, suffix], 1)).sum(1)
    ra = joint.exp().sum() / len(a)
    rb = selected(model(b, answer[:, 0]), answer).sum(1).exp().mean()
    return [ra.item(), rb.item()]


@torch.no_grad()
def bank(ref):
    queries = prompts(A, "test")
    p = queries.repeat_interleave(64, 0)
    u = torch.rand(len(p), 2, generator=torch.Generator().manual_seed(901))
    first = sample(ref, p, u)[0][:, 0]
    # Score each distinct prefix once, retaining its sampled multiplicity.
    counts = nn.functional.one_hot(first.view(-1, 64), V).sum(1).flatten()
    p = queries.repeat_interleave(V, 0)
    first = torch.arange(V).repeat(len(queries))
    return p, first, ref(p, first).double(), counts


@torch.no_grad()
def evaluate(model, cache, step, conflict=False):
    p, first, old, counts = cache
    new = model(p, first).double()
    kl = (old.exp() * (old - new)).sum((1, 2)) @ counts.double()
    a, b = scores(model, "test", conflict)
    return dict(step=step, a=a, b=b, kl_sum=kl.item(), tokens=counts.sum().item() * 2)


def objective(current, old, adv, ref=None, beta=0.0, eps=0.2):
    ratio = (current - old).exp()
    gain = ratio * adv
    if eps != float("inf"):
        gain = torch.minimum(gain, ratio.clamp(1 - eps, 1 + eps) * adv)
    if beta:
        delta = ref - current
        gain = gain - beta * ratio * (delta.expm1() - delta)
    return -gain.mean(), ratio.detach()


@torch.no_grad()
def parameters(model):
    return nn.utils.parameters_to_vector(model.parameters())


def updates(
    model,
    ref,
    tag,
    rng,
    steps,
    k=1,
    repeat=False,
    beta=0.0,
    *,
    lr=LR,
    eps=0.2,
    conflict=False,
    diagnostics=False,
    stream_steps=None,
):
    assert steps % k == 0
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = BATCH * GROUP
    # Generate the same random tape even for a shorter, whole-wave prefix.
    budget = steps if stream_steps is None else stream_steps
    assert budget >= steps
    order = stream(prompts(tag), BATCH * budget, rng)
    uniforms = torch.rand(budget * n, 2, generator=rng)
    if diagnostics:
        initial = previous = parameters(model)
    for start in range(0, steps, k):
        end = start + (1 if repeat else k)
        p = order[start * BATCH : end * BATCH].repeat_interleave(GROUP, 0)
        out, old = sample(model, p, uniforms[start * n : end * n])
        rewards = success(p, out, conflict).float().view(-1, GROUP)
        std = rewards.std(1, keepdim=True)
        adv = ((rewards - rewards.mean(1, keepdim=True)) / (std + 1e-4)).reshape(-1, 1)
        if beta:
            with torch.no_grad():
                anchor = selected(ref(p, out[:, 0]), out)
        for lag in range(k):
            j = 0 if repeat else lag
            s = slice(j * n, (j + 1) * n)
            lp = selected(model(p[s], out[s, 0]), out[s])
            loss, r = objective(
                lp, old[s], adv[s], anchor[s] if beta else None, beta, eps
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            info = {}
            if diagnostics:
                now = parameters(model)
                # Only out-of-band tokens with the reinforcing advantage sign are clipped.
                blocked = ((r > 1 + eps) & (adv[s] > 0)) | (
                    (r < 1 - eps) & (adv[s] < 0)
                )
                info = dict(
                    delta=(now - previous).norm().item(),
                    drift=(now - initial).norm().item(),
                    abs_log_ratio=(lp.detach() - old[s]).abs().mean().item(),
                    blocked=blocked.float().mean().item(),
                )
                previous = now
            yield dict(
                step=start + lag + 1,
                lag=lag,
                first_id=(start + j) * n,
                reward=rewards[j * BATCH : (j + 1) * BATCH].mean().item(),
                active=(std[j * BATCH : (j + 1) * BATCH] > 0).sum().item(),
                clip=((r < 1 - eps) | (r > 1 + eps)).float().mean().item(),
                ratio_mean=r.mean().item(),
                ratio_std=r.std().item(),
                ratio_min=r.min().item(),
                ratio_max=r.max().item(),
                **info,
            )


def stage1(seed=100, conflict=False):
    torch.random.default_generator.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    model = Policy()
    opt = torch.optim.Adam(model.parameters(), lr=0.006)
    for p in stream(torch.cat([prompts(A), prompts(B)]), 64 * 60, rng).split(64):
        suffix, answer = targets(p, conflict)
        target = answer.clone()
        mask = p[:, 0] == A
        target[mask, 0] = torch.randint(V, (int(mask.sum()),), generator=rng)
        target[mask, 1] = suffix[mask]
        loss = -selected(model(p, target[:, 0]), target).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    sft = scores(model, "test", conflict)
    print("SFT", sft)
    for row in updates(model, None, A, rng, 128, conflict=conflict):
        val = scores(model, "val", conflict)
        if val[0] >= 0.8:
            ref = model.eval().requires_grad_(False)
            print("S1", row["step"], val, scores(ref, "test", conflict))
            return ref, dict(sft=sft, s1_steps=row["step"], val=val)
    raise RuntimeError("S1 gate not reached")


def run(ref, cache, seed, arm):
    return trajectory(ref, cache, seed, arm, *ARMS[arm])


def trajectory(
    ref,
    cache,
    seed,
    arm,
    k,
    repeat=False,
    beta=0.0,
    *,
    steps=STEPS,
    conflict=False,
    **opts,
):
    model = deepcopy(ref).train().requires_grad_(True)
    rng = torch.Generator().manual_seed(seed)
    history = []
    points = [evaluate(model, cache, 0, conflict)]
    for row in updates(
        model, ref, B, rng, steps, k, repeat, beta, conflict=conflict, **opts
    ):
        history.append(row)
        if row["step"] <= 16 or row["step"] % EVERY == 0:
            points.append(evaluate(model, cache, row["step"], conflict))
    return dict(seed=seed, arm=arm, history=history, points=points)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep", type=Path, help="write all runs as gzip JSON lines")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start = time.perf_counter()
    ref, meta = stage1()
    cache = bank(ref)
    if not args.sweep:
        for seed in (101, 102):
            for arm in ("k1", "k8"):
                trial = run(ref, cache, seed, arm)
                print(
                    seed,
                    arm,
                    "A,B,KL",
                    [
                        (
                            round(p["a"], 3),
                            round(p["b"], 3),
                            round(p["kl_sum"] / p["tokens"], 3),
                        )
                        for p in trial["points"]
                        if p["step"] % 16 == 0
                    ],
                    "elapsed",
                    round(time.perf_counter() - start, 2),
                )
                pilot = next(p for p in trial["points"] if p["step"] == 48)
                if pilot["b"] - trial["points"][0]["b"] < 0.03:
                    raise RuntimeError("pilot gain below three points")
        return
    with gzip.open(args.sweep, "xt", encoding="utf8", compresslevel=5) as dest:
        print(json.dumps(dict(meta=meta, torch=str(torch.__version__))), file=dest)
        for seed in range(1, SEEDS + 1):
            for arm in ARMS:
                print(
                    json.dumps(run(ref, cache, seed, arm), allow_nan=False), file=dest
                )
            print(seed, round(time.perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    main()
