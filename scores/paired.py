"""Fixed-seed inference on aligned (3, N) outcome matrices.

Each column is one complaint. Rows are the same three trained seeds in u, v
and mask. Rates are fractions. Bootstrap multiplicities and randomization
signs are shared across rows. Inference conditions on the fitted checkpoints.
A sign test here assumes symmetry of the weighted complaint contributions
under the null. It is not a test across freshly trained models.
"""
from collections import Counter
from collections.abc import Mapping
from functools import lru_cache
import math
from numbers import Integral, Real

import numpy as np

SEED = 171226
FLIP_DRAWS = 100_000
EXACT_STATES = 131_072
BATCH_CELLS = 2_000_000


def _binary(x, name):
    arr = np.asarray(x)
    if (arr.ndim != 2 or arr.shape[0] != 3 or arr.shape[1] == 0
            or arr.dtype.kind not in 'biuf' or not np.all((arr == 0) | (arr == 1))):
        raise ValueError(f'{name} must be a binary (3, N) matrix with N > 0')
    return arr.astype(np.int8, copy=False)


@lru_cache(maxsize=12)
def _weights(width, size, block):
    # Equivalent to repeatedly drawing width indices uniformly with replacement.
    # A PCG64 integer in [0,width) can consume a variable number of raw words.
    # Independent named blocks make each chunk reproducible without skipping.
    rng = np.random.default_rng(SEED if block == 0 else [SEED, block])
    w = np.empty((size, width), dtype=np.float32 if width < 2**24 else np.float64)
    for start in range(0, size, 256):
        n = min(256, size-start)
        ids = rng.integers(width, size=(n, width))
        ids += np.arange(n)[:, None]*width
        w[start:start+n] = np.bincount(ids.ravel(), minlength=n*width).reshape(n, width)
    w.setflags(write=False)
    return w


def _totals(w, x):
    # Every summand is an integer with sum of absolute values <= N. Integer
    # counts are therefore exact in the selected dtype. Divide only in float64.
    return np.einsum('ij,kj->ki', w, x.astype(w.dtype), optimize=False).astype(np.float64)


@lru_cache(maxsize=96)
def _denominators(width, size, block, encoded):
    if encoded is None:
        return width, None
    mask = np.frombuffer(encoded, dtype=np.int8).reshape(3, width)
    d = _totals(_weights(width, size, block), mask)
    d.setflags(write=False)
    return d, np.all(d > 0, axis=0)


def _bootstrap(diff, mask, draws):
    width = diff.shape[1]
    size = min(draws, max(1, BATCH_CELLS//width))
    encoded = None if mask.all() else mask.tobytes()
    estimates = np.empty(draws)
    start = block = 0
    while start < draws:
        w = _weights(width, size, block)
        denom, keep = _denominators(width, size, block, encoded)
        num = _totals(w, diff)
        if keep is not None:
            # A conditional mean is undefined if any seed has zero support.
            # Drop the whole draw, never just a seed. Fill to exactly draws.
            num, denom = num[:, keep], denom[:, keep]
        n = min(draws-start, num.shape[1])
        estimates[start:start+n] = (num/denom).mean(axis=0)[:n]
        start += n
        block += 1
    return np.percentile(estimates, [2.5, 97.5]).tolist()


@lru_cache(maxsize=512)
def _tail(groups, bound):
    # For c complaints with absolute weight w the signed sum is
    # w*(2*Binomial(c, 1/2) - c). Ties are evaluated with integer arithmetic.
    if bound == 0:
        return 1.
    states = math.prod(c+1 for _, c in groups)
    if states <= EXACT_STATES and sum(c for _, c in groups) <= 1022:
        totals, mass = np.zeros(1, dtype=np.int64), np.ones(1)
        for weight, count in groups:
            steps = (2*np.arange(count+1, dtype=np.int64)-count)*weight
            prob = np.array([math.comb(count, j)/(1 << count) for j in range(count+1)])
            totals = (totals[:, None] + steps).ravel()
            mass = (mass[:, None]*prob).ravel()
        return min(1., math.fsum(mass[np.abs(totals) >= bound]))
    values, counts = np.array(groups, dtype=np.int64).T
    rng = np.random.default_rng(SEED)
    hits = 0
    for start in range(0, FLIP_DRAWS, 8192):
        n = min(8192, FLIP_DRAWS-start)
        plus = rng.binomial(counts, .5, size=(n, len(counts)))
        signed = (2*plus-counts) @ values
        hits += int(np.count_nonzero(np.abs(signed) >= bound))
    return (hits+1)/(FLIP_DRAWS+1)


def _sign_flip(diff, n):
    # One absolute coefficient per complaint after weighting each seed by
    # its original conditional denominator. Scale by the LCM before summing.
    common = math.lcm(*n)
    if common > np.iinfo(np.int64).max//3:
        raise OverflowError('Cohort denominators exceed exact sign-test range')
    totals = np.array([common//k for k in n], dtype=np.int64) @ diff
    counts = Counter(map(int, np.abs(totals[totals != 0])))
    return _tail(tuple(sorted(counts.items())), abs(int(totals.sum())))


def compare(u, v, mask=None, draws=20_000):
    """Mean of three conditional u-v differences, paired 95% CI and two-sided p.

    A seed with zero eligible complaints has no conditional rate. In that
    case effect and p are None, ci is [None, None] and by_seed includes
    None for each empty seed. Never pool denominators or omit a seed.
    """
    left, right = _binary(u, 'u'), _binary(v, 'v')
    cond = np.ones_like(left) if mask is None else _binary(mask, 'mask')
    if not left.shape == right.shape == cond.shape:
        raise ValueError('Unaligned outcomes or mask')
    if not isinstance(draws, Integral) or isinstance(draws, bool) or draws < 1:
        raise ValueError('draws must be a positive integer')
    diff = (left-right)*cond
    n = cond.sum(axis=1, dtype=np.int64).tolist()
    by_seed = [j/k if k else None for j, k in zip(diff.sum(axis=1, dtype=np.int64).tolist(), n)]
    if not all(n):
        return dict(effect=None, ci=[None, None], by_seed=by_seed, n=n, p=None)
    result = dict(effect=math.fsum(by_seed)/3, by_seed=by_seed, n=n)
    if not np.any(diff):
        return dict(**result, ci=[0., 0.], p=1.)
    return dict(**result, ci=_bootstrap(diff, cond, int(draws)), p=_sign_flip(diff, n))


def holm(pvalues):
    """Holm familywise correction. Input is a name-to-p mapping, left unchanged."""
    if not isinstance(pvalues, Mapping):
        raise ValueError('Expected a name-to-p mapping')
    for key, p in pvalues.items():
        if (not isinstance(key, str) or isinstance(p, bool) or not isinstance(p, Real)
                or not math.isfinite(p) or not 0 <= p <= 1):
            raise ValueError('Expected named finite probabilities')
    prev, adjusted = 0., {}
    for i, name in enumerate(sorted(pvalues, key=pvalues.get)):
        prev = max(prev, min(1., (len(pvalues)-i)*float(pvalues[name])))
        adjusted[name] = prev
    return {k: adjusted[k] for k in pvalues}
