"""One-step on-policy REINFORCE, independent leave-one-out reward baselines."""

import torch


def pg(z, y, rng, k=32):
    # No demonstration loss. The verifier is queried on sampled actions only.
    logp = (z.float() / 2.0).log_softmax(dim=-1)
    prob = logp.exp()
    u = torch.rand((len(y), k), device=z.device, generator=rng)
    actions = (u[:, :, None] > prob.detach().cumsum(1)[:, None, :-1]).sum(2)
    rewards = (actions == y[:, None]).float()
    adv = (rewards - rewards.mean(1, keepdim=True)) * (k / (k - 1))
    ent = -(prob * logp).sum(-1)
    obj = -(adv * logp.gather(1, actions)).mean() - 0.02 * ent.mean()
    return (
        obj,
        torch.stack([rewards.mean(), ent.mean(), (adv.abs().sum(1) > 0).float().mean()]).detach(),
        actions.detach(),
    )


def prompt(r, t, catalog):
    prod, _ = catalog[r["task"]]
    if t == 0:
        return f"Select the correct internal issue queue for this {prod.lower()} complaint.\nComplaint: {r['text']}\nQueue IDs: A, B, C, D. Reply with the queue ID only."
    if t == 1:
        return f"Route the following customer message for {prod.lower()}.\nMessage: {r['text']}\nWhich issue queue? D, C, B, A. Return just its ID."
    raise ValueError(t)
