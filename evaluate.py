"""Recompute the anonymous complaint-routing comparison, intervals and threshold bounds."""
import argparse
import io
import json
from pathlib import Path

import numpy as np

from scores.export import ARMS, GATES, SEEDS
from scores.frontier import sweep
from scores.paired import compare, holm

HERE = Path(__file__).resolve().parent
SCORES = HERE / 'scores'
N = 800
CONTRASTS = ('plain', 'cross', 'random', 'gainproj', 'binary', 'line', 'cap', 'randomcap', 'hard')


def load_arrays(path):
    """Restrict the schema to numeric arrays and validate the aligned panel."""
    fields = {'y', *ARMS, *('gate_' + k for k in GATES)}
    with np.load(path, allow_pickle=False) as source:
        if set(source.files) != fields or len(source.files) != len(fields):
            raise ValueError('Unexpected archive fields')
        d = {k:source[k] for k in source.files}
    for k, a in d.items():
        if k == 'y':
            if (a.shape != (2*N,) or a.dtype.kind not in 'iu' or
                    any(np.bincount(y.astype(int), minlength=4).tolist() != [N//4]*4
                        for y in np.split(a, 2))):
                raise ValueError('Expected two balanced, four-class tasks')
            continue
        shape = (3, 2*N, 2, 4) if k in ARMS else (3, 2*N, 2)
        if a.shape != shape or a.dtype.kind != 'f' or not np.isfinite(a).all():
            raise ValueError('Unexpected scores in ' + k)
        if k.startswith('gate_') and (a.min() < 0 or a.max() > 1):
            raise ValueError('Gate coefficient outside the unit interval')
    if not (d['base'] == d['base'][0]).all():
        raise ValueError('Expected a shared frozen checkpoint')
    return d


def margin(logits, labels):
    """Correct action score minus largest competitor. Ties at the top get zero."""
    z = np.asarray(logits, dtype=np.float64)
    y = labels[None, :, None, None]
    correct = np.take_along_axis(z, y, axis=-1)[..., 0]
    others = np.where(y == np.arange(z.shape[-1]), -np.inf, z)
    return correct - others.max(-1)


def cohorts(frozen_gap, learned_gap):
    old = (learned_gap > 0).all(-1)
    return ((frozen_gap <= 0).all(-1) & old, (frozen_gap < 0).all(-1) & old)


def summary(metric):
    return {k:metric[k] for k in ('effect', 'by_seed', 'ci')}


def lost(mask, joint):
    counts = (mask & ~joint).sum(-1)
    n = mask.sum(-1)
    if not n.all():
        raise ValueError('Cannot average a loss rate with zero support in a seed')
    return dict(counts=counts.tolist(), n=n.tolist(), avg=float((counts/n).mean()))


def accuracy(ok):
    joint = ok.all(-1)
    return dict(accuracy=float(joint.mean()), by_seed=joint.mean(-1).tolist(),
                views=ok.mean((0, 1)).tolist())


def dominance(d, ok, g):
    """Distinguish a structural nesting from a property of the observed router."""
    alpha, hard, binary, score = [d['gate_'+k] for k in ('shield', 'hard', 'binary', 'line')]
    if not np.array_equal(alpha == 1, hard) or not np.array_equal(score >= .5, binary):
        raise ValueError('Gate definitions violated')
    for k in ('shield', 'hard', 'binary', 'line'):
        scale = d['gate_'+k][..., None]
        # The GPU computed the residual directly, so FP32 rounding can differ.
        reference = d['a'] + scale * (d['plain'] - d['a'])
        if not np.allclose(reference, d[k], rtol=0, atol=1e-4):
            raise ValueError('Readout disagrees with archived gate for ' + k)
    for k, gate in (('hard', hard), ('binary', binary)):
        if not np.array_equal(np.where(gate == 1, ok['plain'], ok['a']), ok[k]):
            raise ValueError('Switch does not preserve endpoint decisions for ' + k)
    if not np.array_equal(ok['oracle'][:, :N], ok['a'][:, :N]) or not np.array_equal(
            ok['oracle'][:, N:], ok['plain'][:, N:]):
        raise ValueError('Metadata reference does not recover both endpoints')

    joint = {k:v.all(-1) for k,v in ok.items()}
    a = joint['a'][:, :N]
    count = lambda mask: mask.sum(-1).tolist()
    def shifts(left, right):
        x, y = joint[left], joint[right]
        up, down = x & ~y, ~x & y
        return dict(G_gained=count(up[:, :N] & g), G_lost=count(down[:, :N] & g),
                    A_lost_from_A_correct=count(down[:, :N] & a),
                    A_gained_from_A_correct=count(up[:, :N] & a),
                    A_gained_from_A_incorrect=count(up[:, :N] & ~a),
                    A_lost_from_A_incorrect=count(down[:, :N] & ~a),
                    B_gained=count(up[:, N:]), B_lost=count(down[:, N:]))
    pairs = [('shield', 'hard'), ('shield', 'binary'), ('hard', 'binary')]
    result = {k+'_vs_'+v:shifts(k, v) for k, v in pairs}
    if any(result['shield_vs_hard']['A_gained_from_A_correct']):
        raise ValueError('A previously correct case survived Shield but failed Hard')
    result.update(hard_ge_binary_on_all_views=bool((hard >= binary).all()),
                  binary_A_wrong_routes=binary[:, :N].sum((1, 2)).astype(int).tolist(),
                  binary_B_wrong_routes=(1-binary[:, N:]).sum((1, 2)).astype(int).tolist())
    if result['hard_ge_binary_on_all_views'] and any(result['hard_vs_binary']['A_gained_from_A_correct']):
        raise ValueError('Observed gate containment contradicts endpoint predictions')
    return result


def calculate(d):
    """Return report-ready statistics and the complete posterior threshold sweep."""
    gap = {k:margin(d[k], d['y']) for k in ARMS}
    ok = {k:v > 0 for k,v in gap.items()}
    old = {k:v[:, :N].all(-1) for k,v in ok.items()}
    new = {k:v[:, N:].all(-1) for k,v in ok.items()}
    g, strict = cohorts(gap['base'][:, :N], gap['a'][:, :N])
    zero = np.zeros_like(g)
    report = dict(seeds=list(SEEDS), examples=N, g=g.sum(-1).tolist(),
                  g_strict=strict.sum(-1).tolist(),
                  shared=(old['a'] & old['base']).sum(-1).tolist(),
                  mixed=(old['a'] & ~old['base'] & ~g).sum(-1).tolist(),
                  A_gain=summary(compare(old['a'], old['base'])), arms={})
    report['first_pass'] = bool(min(report['A_gain']['by_seed']) >= .15 and min(report['g']) >= 60)
    report['first_above_floor'] = bool(old['a'].mean(-1).min() > .4)
    for k in ARMS:
        a, b = old[k], new[k]
        metrics = dict(g_loss=summary(compare(~a, zero, g)),
                       strict_loss=summary(compare(~a, zero, strict)),
                       old_change=summary(compare(a, old['a'])),
                       b_gain=summary(compare(b, new['a'])),
                       b_relative=summary(compare(b, new['plain'])))
        arm = dict(old=accuracy(ok[k][:, :N]), new=accuracy(ok[k][:, N:]),
                   G=lost(g, a), strict=lost(strict, a), measures=metrics,
                   strict_B_gains=((gap['a'][:, N:] < 0).all(-1) & b).sum(-1).tolist(),
                   strict_B_gains_from_both=((gap['base'][:, N:] < 0).all(-1) &
                       (gap['a'][:, N:] < 0).all(-1) & b).sum(-1).tolist())
        report['arms'][k] = arm
        if k in ('base', 'a', 'b'):
            continue
        checks = dict(acquired=report['first_pass'], A_floor=report['first_above_floor'],
                      B_floor=bool(b.mean(-1).min() > .4),
                      learned=metrics['b_gain']['ci'][0] > .10,
                      noninferior=metrics['b_relative']['ci'][0] > -.03,
                      protected=metrics['g_loss']['ci'][1] < .10,
                      stable=metrics['old_change']['ci'][0] > -.03)
        arm.update(gates=checks, pass_all=all(checks.values()))
    contrasts = {k:compare(~old['shield'], ~old[k], g) for k in CONTRASTS}
    for k, p in holm({k:v['p'] for k,v in contrasts.items()}).items():
        contrasts[k].update(adj=p, b_diff=compare(new['shield'], new[k]))
    report['shield_tests'] = contrasts
    report['dominance'] = dominance(d, ok, g)
    report['frontier'], curve = sweep(d['gate_line'], ok['a'], ok['plain'], g, SEEDS)
    return report, curve


def save_or_verify(path, content, verify):
    if verify:
        if path.read_bytes() != content:
            raise ValueError(f'Recalculation differs from {path.name}')
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--input', type=Path, default=SCORES)
    cli.add_argument('--output', type=Path, default=SCORES)
    cli.add_argument('--condition', choices=['visible','hidden'])
    cli.add_argument('--verify', action='store_true')
    args = cli.parse_args()
    for name in [args.condition] if args.condition else ['visible', 'hidden']:
        report, frontier = calculate(load_arrays(args.input / (name+'.npz')))
        report['condition'] = name
        data = (json.dumps(report, sort_keys=True, indent=1, allow_nan=False)+'\n').encode()
        save_or_verify(args.output / (name+'.json'), data, args.verify)
        csv = io.StringIO()
        np.savetxt(csv, frontier, fmt='%.17g', delimiter=',', comments='',
                   header='threshold,A,B,G_loss,A_drop_pp,B_drop_pp')
        save_or_verify(args.output / (name+'_frontier.csv'), csv.getvalue().encode(), args.verify)
        print(name, 'G', report['g'], 'strict G', report['g_strict'])
        for k in ('a','plain','binary','hard','shield'):
            r = report['arms'][k]
            print(f"{k:8} A {r['old']['accuracy']:7.2%} B {r['new']['accuracy']:7.2%}"
                  f"  lost G {r['G']['avg']:7.2%}")
        s = report['frontier']['shared']
        print(s['threshold_count'], 'thresholds,', s['passes']['AB'], 'satisfy both accuracy limits')
    print('Verified' if args.verify else 'Wrote', args.output)


if __name__ == '__main__':
    main()
