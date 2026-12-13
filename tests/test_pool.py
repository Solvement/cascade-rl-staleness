from itertools import islice
import json
from pathlib import Path

import pytest

from cascade.math_pool import COMPLETE, check_pool, descriptor, order, prompts, verify
from cascade.protocol import design
from cascade.provenance import content_id
from cascade.train import EpochRepeatSampler
from hpc.pool_order import measured, paired, projected


def test_original_evidence_and_revised_digest():
    root = Path(__file__).resolve().parents[1] / "docs/g0"
    old = json.loads((root/"76348-draws.json").read_bytes())
    assert old["meets_count_gate"] is False and old["kept"] == 1922
    p = json.loads((root/"SYNTHETIC-e352.json").read_bytes())
    assert p["math_pool"]["filter_sha256"] == old["hashes"]["filtered.decisions"]
    assert p["math_pool"]["pool_sha256"] == old["hashes"]["filtered"]
    assert p["kind"] == "SYNTHETIC" and design(p)["I1"][4] == 5
    assert content_id(p) == "dc06cf29a5235037cc169c6f96ad190fad4beecf6cf41fd62a92b12a756770a4"
    assert projected() == json.loads((root/"EXPECTED-e352.json").read_bytes())
    for key, val in (("eligible_count", 1922.), ("revision", "older"), ("batch_prompts", True),
                     ("filter_sha256", "0"*64), ("pool_sha256", old["hashes"]["train"])):
        with pytest.raises(ValueError):
            design(dict(p, math_pool={**p["math_pool"], key: val}))
    for bad in (dict(p, batch=16), dict(p, data_sha256="wrong"), {"batch": 8}):
        with pytest.raises(ValueError):
            check_pool(bad)


def test_reject_change_and_wrong_revision(tmp_path):
    data = tmp_path/"math_filtered.jsonl"
    data.write_bytes(b"{}\n"*1922)
    for b, t, rev in ((16, 144, "e352"), (8, 248, "e352"), (8, 16, None), (8, 144, "e352")):
        with pytest.raises(ValueError):
            verify(data, steps=t, batch=b, revision=rev)


@pytest.mark.parametrize("k,repeat", [(1, False), (2, False), (4, False), (8, False), (8, True)])
def test_order_against_actual_sampler(k, repeat):
    for seed in ([1, 2] if repeat else [1, 2, 3, 4, 5, 42, 101, 102]):
        width = 8 if repeat else k*8
        sampler = EpochRepeatSampler(range(1922), mini_repeat_count=8, batch_size=width, repeat_count=k*32,
                                     seed=seed, shuffle=True, epoch_block=64)
        sampler.set_epoch(0)
        assert sampler.complete_prompts == COMPLETE == 1920
        indices = order(seed)
        stream = iter(sampler)
        fresh = []
        for t in range(0, 144, k):
            data = list(islice(stream, width * 8 * k * 32))
            chunk = data[:width*8]
            assert data == chunk * (k*32)
            fresh.extend(chunk[::8])
            for lag in range(k):
                start = 0 if repeat else lag*64
                assert chunk[start:start+64:8] == prompts(indices, t+lag, repeat=repeat)
        assert len(fresh) == len(set(fresh)) == (144 if repeat else 1152)
        assert indices[:len(fresh)] == fresh


def test_failed_prefix_reuse_and_zero_variance(tmp_path):
    spec = dict(math_pool=descriptor(), batch=8, stage="R", k=8, seed=1, repeat=True, model_id="pi1",
                data_sha256=descriptor()["pool_sha256"])
    (tmp_path/"run.json").write_text(json.dumps(spec))
    (tmp_path/"execution.json").write_text(json.dumps(dict(spec, job_id="fixture", status="incomplete", steps=144)))
    groups, samples, metrics = [], [], []
    for i, pid in enumerate(order(1)[:8]):
        ids = list(range(8*i, 8*i+8))
        groups.append(dict(prompt_id=pid, group_id=i, exposure_ids=ids))
        samples.extend(dict(prompt_id=pid, group_id=i, exposure_id=j, reward=int(i == 0 and j == 0)) for j in ids)
    for i in range(3):
        metrics.append(dict(step=i+1, policy_lag=i, generation_policy_step=0, groups=groups,
                            frac_reward_zero_std=7/8, active_groups=1))
    for name, items in (("metrics", metrics), ("reward_samples", samples)):
        (tmp_path/(name+".jsonl")).write_text("".join(json.dumps(i)+"\n" for i in items))
    report = measured(tmp_path, "FAILED")
    assert not report["complete"] and len(report["indices"]) == 24 and len(report["fresh"]) == 8
    assert report["counts"]["initial"] == {"zero": 7, "groups": 8}
    assert report["counts"]["consumed"] == {"zero": 21, "groups": 24}
    with pytest.raises(ValueError, match="Duplicate"):
        paired([report, report])
