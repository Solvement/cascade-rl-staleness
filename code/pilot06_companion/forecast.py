"""Offline e616 prefix verification and same-clock e603 arithmetic examples."""

from decimal import Decimal

from pilot06_analysis.common import number
from .admission import verify_prefix as verify_prefix


def pair_usd(
    *,
    remaining_plan_usd=None,
    spent_usd=None,
    close_usd=None,
    pairs=None,
    remaining=None,
    identical_pair_forecasts=None,
    before_k4=None,
):
    """Algebra only. Caller must already know S(t), never substitute logged P(u)."""
    if before_k4 is not True or identical_pair_forecasts is not True:
        return None
    if (
        type(pairs) is not int
        or pairs not in (2, 3)
        or not isinstance(remaining, (list, tuple))
    ):
        return None
    m = len(remaining) // 2
    if not 1 <= m <= pairs or list(remaining) != [
        f"I1-k{k}-s{s}" for s in range(pairs - m + 1, pairs + 1) for k in (4, 1)
    ]:
        return None
    values = (remaining_plan_usd, spent_usd, close_usd)
    if not all(number(x) and x >= 0 for x in values):
        return None
    r, s, c = map(lambda x: Decimal(str(x)), values)
    return (r - s - c) / m if r > s + c and c > 0 else None


def whole_pair(*, buffered_usd=None, **evidence):
    """Same-clock illustration only. For controller data use verify_prefix."""
    w = pair_usd(**evidence)
    if w is None or not number(buffered_usd):
        return None
    s, c = (Decimal(str(evidence[k])) for k in ("spent_usd", "close_usd"))
    factor = Decimal("1.25")
    k4 = (Decimal(str(buffered_usd)) - s - c) / factor
    if not 0 < k4 < w:
        return None
    available = Decimal("19.50") - s - c
    return dict(
        W=w,
        k4=k4,
        k1=w - k4,
        buffered_margin=available - factor * w,
        unbuffered_margin=available - w,
    )
