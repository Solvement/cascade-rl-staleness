"""Exact threshold sweep on a fixed score, a fixed pair of endpoints and a fixed panel."""
from math import lcm

import numpy as np


def enumerate_rules(score, a, b, gained):
    """Enumerate every switch of the clipped score, including both constant policies.

    Shapes are [seed, A-then-B complaint, view] and [seed, A complaint] for gained.
    The decision at threshold t is B iff score >= t. Thresholds between two
    observed values yield the decision at the larger observed value.
    """
    cuts = np.unique(np.r_[score.ravel(), 2.0])
    n = gained.shape[1]
    if a.shape != b.shape or a.shape != score.shape or score.shape != (len(gained), 2*n, 2):
        raise ValueError('Mismatched score, endpoints or gain mask')
    if not np.isfinite(score).all() or score.min() < 0 or score.max() > 1:
        raise ValueError('Router must be clipped to the unit interval')
    rows = []
    for start in range(0, len(cuts), 64):
        threshold = cuts[start:start+64, None, None, None]
        correct = np.where(score >= threshold, b, a).all(-1)
        rows.append(np.stack((correct[:, :, :n].sum(-1), correct[:, :, n:].sum(-1),
                              (~correct[:, :, :n] & gained).sum(-1)), axis=-1))
    return cuts, np.concatenate(rows)  # threshold x seed x (A correct, B correct, G lost)


def solve(score, a, b, gained):
    """Compute the box constraints in integer counts and a seed-averaged G fraction."""
    cuts, counts = enumerate_rules(score, a, b, gained)
    ng = gained.sum(-1)
    if not ng.all():
        raise ValueError('The three-seed G loss is undefined for an empty seed cohort')
    total = gained.size
    ac, bc = counts[:, :, :2].sum(1).T
    da, db = ac[-1] - ac, bc[0] - bc
    d = lcm(*map(int, ng))
    loss = counts[:, :, 2] @ (d // ng)
    denom = len(ng) * d
    good_a, good_b, good_g = da * 100 <= 3 * total, db * 100 <= 3 * total, loss * 10 < denom
    ab = good_a & good_b
    gates = dict(A=good_a, B=good_b, G=good_g, AB=ab, AG=good_a & good_g,
                 BG=good_b & good_g, ABG=ab & good_g)

    def point(i):
        return dict(t=float(cuts[i]), A=float(ac[i] / total), B=float(bc[i] / total),
                    A_drop_pp=float(100 * da[i] / total), B_drop_pp=float(100 * db[i] / total),
                    G_loss=float(loss[i] / denom), by_seed=counts[i].tolist())

    def best(mask, objective):
        # Ties favor lower G loss, then smaller A drop, B drop, and threshold.
        which = np.flatnonzero(mask)
        if not len(which):
            return None
        order = np.lexsort((cuts[which], db[which], da[which], loss[which], objective[which]))
        return point(which[order[0]])

    points = dict(all_A=point(-1), all_plain=point(0),
                  binary=point(np.searchsorted(cuts, .5)),
                  min_G_given_AB=best(ab, loss),
                  min_A_drop_given_BG=best(gates['BG'], da),
                  min_B_drop_given_AG=best(gates['AG'], db),
                  min_symmetric_drop_given_G=best(good_g, np.maximum(da, db)),
                  min_sum_drop=best(np.ones_like(ab), da + db))
    points['binary']['t'] = .5
    summary = dict(G_n=ng.tolist(), threshold_count=len(cuts),
                   passes={name:int(valid.sum()) for name, valid in gates.items()},
                   points=points, min_sum_drop_count=int((da+db).min()),
                   min_sum_drop_pp=float(100*(da+db).min()/total))
    return summary, np.column_stack((cuts, ac/total, bc/total, loss/denom,
                                     100*da/total, 100*db/total))


def sweep(score, a, b, gained, seeds):
    args = score, a, b, gained
    shared, table = solve(*args)
    separate = {str(seed):solve(*(v[i:i+1] for v in args))[0]
                for i, seed in enumerate(seeds)}
    minimum = sum(r['min_sum_drop_count'] for r in separate.values())
    total = gained.size
    result = dict(shared=shared, individual=separate,
                  independent_thresholds=dict(min_sum_drop_count=minimum,
                      min_sum_drop_pp=100 * minimum/total,
                      AB_impossible_by_sum=minimum*100 > total*6))
    return result, table
