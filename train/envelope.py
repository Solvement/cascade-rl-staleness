"""Merge the on-policy displacement using only cached rewarded wins and task-B features."""

import torch
from head import SEEDS, matrix

RULES = ("shield", "binary", "line", "cap", "squash", "flat", "oracle", "randomcap", "hard")


def ridge(x, t, reg=0.1):
    # Generalized leave-one-out predictions in the same fit.
    x = x.double()
    t = t.double()
    gram = x @ x.T
    inv = torch.linalg.inv(gram + reg * torch.eye(len(x), device=x.device, dtype=x.dtype))
    c = inv @ t
    return (x.T @ c).float(), (t - c / inv.diag().reshape([-1] + [1] * (t.ndim - 1))).float()


def limits(z, delta):
    # [records, views, actions] -> upper bound over both views and every rival
    i = z.argmax(-1, keepdim=True)
    m = z.gather(-1, i) - z
    q = delta - delta.gather(-1, i)
    if not (m.sort(-1).values[:, :, 1] > 0).all():
        raise ValueError("Ambiguous A action")
    ratio = torch.where(q > 0, 0.10 * m / q, torch.ones_like(q))
    return ratio.clamp(0, 1).amin((1, 2))


def scale(s, knots, ceilings):
    return torch.where(s[..., None] <= knots, ceilings, torch.ones_like(ceilings)).amin(-1)


def gate(v, state):
    s = v @ state["w"]
    if state["mode"] == "binary":
        return (s >= 0.5).float()
    if state["mode"] == "line":
        return s.clamp(0, 1)
    if state["mode"] == "flat":
        return torch.ones_like(s) * state["bound"].min()
    g = scale(s, state["cuts"], state["bound"])
    return (g == 1).float() if state["mode"] == "hard" else g


def fit(arm, v, u, z, anchor, final):
    # v = old 96 x 2 x H, u = B training 384 x 2 x H
    d = final - anchor
    h = torch.cat((v, u)).flatten(0, 1)
    t = h.new_ones(len(h))
    t[: v.shape[0] * 2] = 0.0
    w, loo = ridge(h, t)
    bounds = limits(z, v @ d.T)
    cuts = (v @ w).amax(1)
    # Exclude one view at a time. The other view of the same complaint stays in.
    oos = loo[: v.shape[0] * 2].reshape(-1, 2).amax(1)
    if arm != "cap":
        cuts = torch.maximum(cuts, oos)
        cuts = cuts + (0.5 - cuts).clamp_min(0) * 0.5
    state = dict(mode=arm, w=w, cuts=cuts, bound=bounds, final=final, delta=d)
    check = scale(v @ w, cuts, bounds)
    assert (check <= bounds[:, None] + 1e-5).all()
    assert ((z + check[:, :, None] * (v @ d.T)).argmax(-1) == z.argmax(-1)).all()
    if arm == "squash":
        # Compress a piecewise policy into exactly one ordinary linear readout.
        p = (gate(h, state) - 1)[:, None] * (h @ d.T)
        e, _ = ridge(h, p)
        return dict(mode=arm, final=final + e.T)
    return state


def predict(v, z, state, product=None):
    out = z + v @ state["final"].T
    if state["mode"] == "squash":
        return out, None
    if state["mode"] == "oracle":
        assert product is not None
        a = product[:, None].expand(-1, 2).float()
    else:
        a = gate(v, state)
    return out + (a - 1)[..., None] * (v @ state["delta"].T), a


def choose(train, meta, seed, random=False):
    keys = meta["random"]["details"]["kept"] if random else meta["cross"]["details"]["kept"]
    info = meta["random" if random else "cross"]["details"]
    # Keep only examples with rewarded unique decisions in both views.
    usable = []
    for k in keys:
        y = train[k]["y"]
        if all(info["successful_views"][k]) and all(
            v[y] > max(v[:y] + v[y + 1 :]) for v in meta["a"]["cache"][k]
        ):
            usable.append(k)
    return usable


def evaluate(rows, train, meta, weights, device, save):
    ids = sorted(rows)
    loc = {k: i for i, k in enumerate(ids)}
    x0 = torch.stack([rows[k]["x"] for k in ids]).to(device)
    u = [loc[k] for k in sorted(train) if train[k]["task"] == "b"]
    for seed in SEEDS:
        data = {arm: rec for (arm, s), rec in meta.items() if s == seed}
        a = weights["a", seed]
        v = matrix(x0, a["mu"].to(device), a["sd"].to(device))
        for arm in RULES:
            keys = choose(train, data, seed, arm == "randomcap")
            idx = [loc[k] for k in keys]
            cache = v.new_tensor([data["a"]["cache"][k] for k in keys])
            state = fit(
                arm,
                v[idx],
                v[u],
                cache,
                a["weight"].to(device),
                weights["plain", seed]["weight"].to(device),
            )
            state.update(mu=a["mu"].to(device), sd=a["sd"].to(device))
            save(arm, seed, state, keys)
