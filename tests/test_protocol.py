import json
from types import SimpleNamespace as NS

import pytest

from cascade.protocol import design, freeze_balanced, p1_gate, validate_stage2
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


def test_all_five_seeds_requires_explicit_frozen_design(tmp_path):
    import hashlib
    from time import time_ns
    path = tmp_path / "protocol.json"
    start = time_ns()
    options = dict(stage1_id="a"*64, batch=8, shared_lr=1e-5, budget_ok=True,
                   p1=pilot(), if_cadence="full", synthetic=True)
    digest = freeze_balanced(path, **options)
    p = json.loads(path.read_bytes())
    assert start <= p["frozen_at_ns"] <= time_ns()
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest() == content_id(p)
    assert p["kind"] == "SYNTHETIC" and "protocol_id" not in p
    with pytest.raises(FileExistsError):
        freeze_balanced(path, **options)
    assert design(p) == {
        "I1": {1: 5, 2: 5, 4: 5, 8: 5}, "I2": {8: 2}, "R": {8: 2}, "P1": {1: 2, 8: 2}}
    for cut, n in ((0, 5), (1, 5), (0, 4), (0, "5")):
        with pytest.raises(ValueError, match="five-seed"):
            design({"cut_level": cut, "i1_seeds_per_k": n})
    for key, value in (("cut_level", False), ("design", "standard"), ("i1_counts", [5,3,3,5]),
                       ("i1_seeds", [True,2,3,4,5]), ("i1_seeds_per_k", 5.0), ("i2_count", 2.0),
                       ("r_count", True), ("frozen_at_ns", True), ("if_cadence", "other"),
                       ("protocol_id", digest), ("grid_pp", [1,2,3,4,5])):
        with pytest.raises(ValueError):
            design({**p, key: value})
    for key in ("design", "i1_counts", "i1_seeds", "i1_seeds_per_k", "frozen_at_ns", "if_cadence"):
        with pytest.raises(ValueError):
            design({k: v for k, v in p.items() if k != key})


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
def test_stage2_fails_closed(stage, tmp_path, monkeypatch, s1_run, analysis_exchange):
    args = NS(model=None, stage=stage, stage1_id=None)
    with pytest.raises(ValueError, match="merged"):
        validate_stage2(args)
    tmp_path = tmp_path/"merged"
    tmp_path.mkdir()
    args.model = tmp_path
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors").write_bytes(b"merged")
    expected = content_id(model_fingerprint(tmp_path))
    meta = dict(model_id=expected, source_id=content_id(QWEN["sha256"]),
                premerge_to_reload_max_abs=.002, premerge_to_reload_mean_abs=.001,
                merged_to_reload_max_abs=0, repeat_max_abs=0, **s1_run(expected))
    (tmp_path / "merge.json").write_text(json.dumps(meta))
    args.stage1_id = "wrong"
    with pytest.raises(ValueError, match="content ID"):
        validate_stage2(args)
    args.stage1_id = expected
    args.protocol = tmp_path / "frozen.json"
    p = dict(stage1_id=expected, s1_source_id=meta["s1_source_id"], shared_lr=1e-5, batch=8, cut_level=0,
             p1=pilot(), budget_ok=True, grid_pp=[.62, 1.24, 1.86, 2.48, 3.1])
    args.protocol.write_text(json.dumps(p))
    args.protocol_id = content_id(p)
    vars(args).update(batch=8, learning_rate=1e-5, k=8, seed=101 if stage == "P1" else 1,
                      domain="math", steps=48 if stage == "P1" else 144, save_steps=8,
                      length=2048, full=False, repeat=stage == "R", beta=.05 if stage == "I2" else 0)
    assert validate_stage2(args) == p
    changed = dict(p, s1_source_id="0"*64)
    args.protocol.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="Protocol S1 source"):
        validate_stage2(NS(**{**vars(args), "protocol_id": content_id(changed)}))
    args.protocol.write_text(json.dumps(p))
    (tmp_path / "merge.json").write_text(json.dumps(dict(meta, diagnostic_only=True)))
    with pytest.raises(ValueError, match="diagnostic"):
        validate_stage2(args)
    (tmp_path / "merge.json").write_text(json.dumps(meta))
    for key, value in [("steps", 16), ("batch", 32), ("learning_rate", 5e-6), ("protocol_id", "other")]:
        with pytest.raises(ValueError):
            validate_stage2(NS(**{**vars(args), key: value}))
    if stage == "I1":
        for k in (2, 4):
            with pytest.raises(ValueError, match="matrix"):
                validate_stage2(NS(**{**vars(args), "k": k, "seed": 4}))
    if stage != "P1":
        args.protocol = tmp_path / "balanced.json"
        options = dict(stage1_id=expected, stage1_model=tmp_path, batch=8, shared_lr=1e-5, budget_ok=True,
                       p1=pilot(), if_cadence="full")
        with pytest.raises(ValueError, match="prior P1"):
            freeze_balanced(args.protocol, **options)
        # Exercise protocol/source checks independently of the e409 raw-panel replay tests.
        monkeypatch.setattr("cascade.pilot_evidence.verify", lambda *args: {"fixture": "SYNTHETIC"})
        monkeypatch.setattr("cascade.pilot_evidence.bound", lambda p: None)
        args.protocol_id = freeze_balanced(args.protocol, **options)
        frozen = json.loads(args.protocol.read_bytes())
        assert frozen["s1_source_id"] == meta["s1_source_id"]
        if stage == "I1":
            analysis_exchange("protocol", args.protocol, meta["s1_source_id"])
        assert content_id(frozen) == args.protocol_id != content_id(dict(frozen, s1_source_id="0"*64))
        # A real Windows clock tick can encompass both write and validation.
        # Prove the exact boundary and simulate only the subsequent read time.
        stamp = json.loads(args.protocol.read_bytes())["frozen_at_ns"]
        monkeypatch.setattr("cascade.protocol.time_ns", lambda: stamp)
        with pytest.raises(ValueError, match="earlier"):
            validate_stage2(args)
        monkeypatch.setattr("cascade.protocol.time_ns", lambda: stamp+1)
        for k in ((1, 2, 4, 8) if stage == "I1" else (8,)):
            limit = 5 if stage == "I1" else 2
            for s in range(1, limit+1):
                assert validate_stage2(NS(**{**vars(args), "k": k, "seed": s}))["design"] == "balanced"
            for s in (limit+1, True):
                with pytest.raises(ValueError):
                    validate_stage2(NS(**{**vars(args), "k": k, "seed": s}))
        args.protocol = tmp_path / "fixture.json"
        args.protocol_id = freeze_balanced(args.protocol, synthetic=True, **options)
        with pytest.raises(ValueError, match="Synthetic protocol"):
            validate_stage2(args)
    (tmp_path / "model.safetensors").write_bytes(b"drift")
    with pytest.raises(ValueError, match="content ID"):
        validate_stage2(args)
