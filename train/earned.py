"""Build bounded memories from historical reward traces and fixed terminal logits."""

import math


def logp(z):
    a = [v * 0.5 for v in z]
    m = max(a)
    den = m + math.log(sum(math.exp(x - m) for x in a))
    return [x - den for x in a]


def gain(z0, za, y):
    p = logp(z0)
    q = logp(za)
    js = [i for i in range(len(p)) if i != y]
    return 0.5 * (
        q[y]
        - p[y]
        + sum(math.exp(p[j]) * (p[j] - q[j]) for j in js) / sum(math.exp(p[j]) for j in js)
    )


def margins(z0, za, y, rule):
    rivals = [j for j in range(4) if j != y]
    d = [max(0.0, z0[j] - z0[y]) for j in rivals]
    if rule == "scramble":
        d = d[1:] + d[:1]
    out = [0.0] * 4
    for j, x in zip(rivals, d):
        m = za[y] - za[j]
        assert m > 0
        r = x * m / (x + m)
        out[j] = min(2.0, m / 2 if rule == "generic" else max(min(0.25, m / 2), r))
    return out
