import json
from types import SimpleNamespace as NS

import pytest

from cascade.protocol import design, p1_gate, validate_stage2
from cascade.provenance import QWEN, content_id, model_fingerprint


def pilot(first=3.19, last=4):
    return [dict(seed=s, k=k, gain_pp=first if k == 1 else last, collapse=False, lr=1e-5,
                 step=48, complete=True, healthy_entropy=True, healthy_ratios=True)
            for k in (1, 8) for s in (101, 102)]


def test_pilot_priority_and_frozen_grid():
    assert p1_gate(pilot(), 1e-5, True) == dict(action="eligible_for_review", G_P1=3.1,
                                                grid_pp=[.62, 1.24, 1.86, 2.48, 3.1])
    assert p1_gate(pilot(3, 3), 1e-5, True)["G_P1"] == 3.0
    assert p1_gate(pilot(), 1e-5, False) == {"action": "pause"}
    assert p1_gate(pilot(2, 3), 1e-5, True) == {"action": "pause"}
    rows = pilot(2, 2)
    assert p1_gate(rows, 1e-5, True)["proposed_lr"] == 2e-5
    rows[0]["healthy_entropy"] = False
    assert p1_gate(rows, 1e-5, True) == {"action": "pause"}
    rows[3]["collapse"] = True
    assert p1_gate(rows, 1e-5, True)["proposed_lr"] == 5e-6
    with pytest.raises(ValueError):
        p1_gate(rows[:3] + [rows[0]], 1e-5, True)


def test_capacity_cut_order():
    assert list(design({"cut_level": 0})["I1"].values()) == [5, 3, 3, 5]
    assert design({"cut_level": 1})["R"] == {8: 0}
    with pytest.raises(ValueError, match="measured timing"):
        design({"cut_level": 2, "pilot_sd": .1})
    for level in range(2, 6):
        matrix = design(dict(cut_level=level, five_pairs_miss_dec18=True, capacity_evidence="timing"))
        assert matrix["I1"][1] == matrix["I1"][8] == 4
        assert matrix["I2"][8] == (1 if level >= 3 else 2)
        assert matrix["I1"][2] == (0 if level >= 4 else 3)


@pytest.mark.parametrize("stage", ["P1", "I1", "I2", "R"])
def test_stage2_fails_closed(stage, tmp_path):
    args = NS(model=None, stage=stage, stage1_id=None)
    with pytest.raises(ValueError, match="merged"):
        validate_stage2(args)
    args.model = tmp_path
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors").write_bytes(b"merged")
    expected = content_id(model_fingerprint(tmp_path))
    meta = dict(model_id=expected, source_id=content_id(QWEN["sha256"]),
                premerge_to_reload_max_abs=.002, premerge_to_reload_mean_abs=.001,
                merged_to_reload_max_abs=0, repeat_max_abs=0)
    (tmp_path / "merge.json").write_text(json.dumps(meta))
    args.stage1_id = "wrong"
    with pytest.raises(ValueError, match="content ID"):
        validate_stage2(args)
    args.stage1_id = expected
    args.protocol = tmp_path / "frozen.json"
    p = dict(stage1_id=expected, shared_lr=1e-5, batch=8, cut_level=0,
             p1=pilot(), budget_ok=True, grid_pp=[.62, 1.24, 1.86, 2.48, 3.1])
    args.protocol.write_text(json.dumps(p))
    args.protocol_id = content_id(p)
    vars(args).update(batch=8, learning_rate=1e-5, k=8, seed=101 if stage == "P1" else 1,
                      domain="math", steps=48 if stage == "P1" else 144, save_steps=8,
                      length=2048, full=False, repeat=stage == "R", beta=.05 if stage == "I2" else 0)
    assert validate_stage2(args) == p
    for key, value in [("steps", 16), ("batch", 32), ("learning_rate", 5e-6), ("protocol_id", "other")]:
        with pytest.raises(ValueError):
            validate_stage2(NS(**{**vars(args), key: value}))
    (tmp_path / "model.safetensors").write_bytes(b"drift")
    with pytest.raises(ValueError, match="content ID"):
        validate_stage2(args)
