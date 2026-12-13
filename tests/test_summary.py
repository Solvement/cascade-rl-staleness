import pytest
from pathlib import Path

from hpc.summarize import audit, read_rows, summarize


def trace(name):
    return read_rows(Path(__file__).resolve().parents[1] / f"docs/trace-{name}.jsonl")


def test_consumption_and_group_order():
    rows = trace("k8")
    assert summarize(rows, 8, peer=trace("k1"), batch=2, lr=.02)["distinct_samples"] == 256
    assert audit(trace("repeat"), 8, repeat=True, batch=2, lr=.02)[1] == 32
    rows[1]["groups"][1]["exposure_ids"][0] = 5
    with pytest.raises(ValueError, match="Group split"):
        audit(rows, 8, batch=2, lr=.02)


def test_conflicting_or_incomplete_runs():
    rows = trace("k8")
    with pytest.raises(ValueError, match="complete waves"):
        audit(rows[:-1], 8, batch=2, lr=.02)
    rows[4]["reward_sum"] = 12
    with pytest.raises(ValueError, match="reduction"):
        audit(rows, 8, batch=2, lr=.02)
