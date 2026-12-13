import pytest
import torch

from cascade.lag_metrics import by_lag, counts, fields
from cascade.train_ops import token_objective


def test_exact_edges_and_microbatch_denominators():
    # Two effective clips, two inert tails, two equality ties.
    ratio = torch.tensor([1.2, 1.3, 1.3, .8, .7, .7, .7])
    adv = torch.tensor([1., 1., -1., -1., 1., -1., 0.])
    w = torch.tensor([3., 2., 3., 1., 1., 1., 1.])
    partials = [counts(ratio[s], adv[s], w[s]) for s in [slice(1), slice(1, None)]]
    metrics = fields([int(a + b) for a, b in zip(*partials, strict=True)], len(w))
    assert metrics["clip_upper_fraction"] == metrics["clip_lower_fraction"] == 1 / 7
    assert metrics["ratio_upper_fraction"] == metrics["is_cap_fraction"] == 2 / 7
    assert metrics["ratio_lower_fraction"] == 3 / 7
    rows = [dict(step=1, policy_lag=0, active_tokens=7, **metrics),
            dict(step=2, policy_lag=1, active_tokens=1, **fields([0] * 5, 1)),
            dict(step=3, policy_lag=0, active_tokens=3, **fields([0] * 5, 3))]
    for i, row in enumerate(rows):
        row.update(reward_sum=i, reward_count=8)
    result = by_lag(rows + [rows[0]])
    assert result[0]["reward_sum"] == 2 and result[0]["reward_count"] == 16
    assert result[0]["clip_count"] == 2 and result[0]["clip_fraction"] == .2
    assert result[0]["active_tokens"] == 10
    assert result[0]["clip_upper_fraction"] == .1
    assert result[0]["is_cap_fraction"] == .2
    assert result[1]["clip_lower_fraction"] == 0
    with pytest.raises(ValueError, match="Conflicting"):
        by_lag(rows + [dict(rows[0], active_tokens=1)])


def test_no_gradient_effect_or_sampling_confusion():
    old = torch.tensor([-2., -2.])
    adv = torch.tensor([1., -1.])
    sampling = old - 2
    results = []
    for instrument in (False, True):
        current = old.clone().requires_grad_()
        loss, correction, ratio, _, _ = token_objective(current, old, sampling, adv, None, .2, 0.)
        if instrument:
            with torch.no_grad():
                assert [int(x) for x in counts(ratio, adv, correction)] == [0, 0, 0, 0, 2]
        loss.sum().backward()
        results.append((loss.detach(), current.grad))
    assert all(torch.equal(a, b) for a, b in zip(*results, strict=True))
