"""Formal scopes and staged reuse, with no model or scheduler."""
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from cascade import evaluate as ev
from cascade.eval_assets import BENCHMARKS, write_json
from cascade.eval_contract import CADENCE, FULL, FROZEN, GATE, scope
from cascade.provenance import QWEN, content_id, model_fingerprint


def test_planned_panels():
    assert scope(0, "S1", GATE, "s1_gate") == "s1_gate"
    assert scope(0, "S1", FULL) == "full"
    assert scope(16, "P1", CADENCE) == "cadence"
    assert scope(48, "I1", CADENCE) == "cadence"
    assert scope(32, "I2", FULL, "matched") == "matched"
    assert scope(144, "I1", ["gsm8k"], "partial") == "partial"
    for stage, end in (("P1", 48), ("I1", 144), ("R", 144), ("I2", 144)):
        assert scope(end, stage, FULL) == "full"
        with pytest.raises(ValueError):
            scope(end, stage, CADENCE)
    for args in [(0, "S1", GATE), (0, "S1", CADENCE), (16, "P1", GATE),
                 (16, "I1", CADENCE, "matched"), (16, "I1", ["ifeval"]*2),
                 (8, "I1", FULL), (64, "P1", FULL), (16, "G0", FULL)]:
        with pytest.raises(ValueError):
            scope(*args)


@pytest.mark.skipif(not os.getenv("CASCADE_EVAL_TEST_ASSETS"), reason="requires prepared assets")
def test_greedy_split_and_join(tmp_path, monkeypatch, s1_run, analysis_exchange):
    assets = Path(os.environ["CASCADE_EVAL_TEST_ASSETS"]).resolve()
    model = tmp_path / "merged"
    model.mkdir()
    write_json(model / "config.json", {})
    (model / "model.safetensors").write_bytes(b"synthetic for panel tests")
    mid = content_id(model_fingerprint(model))
    write_json(model/"merge.json", dict(
        source_id=content_id(QWEN["sha256"]), model_id=mid,
        premerge_to_reload_max_abs=.01, premerge_to_reload_mean_abs=.001,
        merged_to_reload_max_abs=0., repeat_max_abs=0., **s1_run(mid)))
    source = os.environ["CASCADE_S1_SOURCE_ID"]
    calls = []

    class Engine:
        def __init__(self, *a, **kw):
            self.tokenizer = self

        def apply_chat_template(self, messages, **kw):
            assert not kw["enable_thinking"]
            return [1]

        def generate(self, ids, **opts):
            assert opts == {"temperature": 0, "max_tokens": 2048}
            calls.extend(ids)
            return [NS(outputs=[NS(text="", token_ids=[1], stop_reason=1, finish_reason="stop")])] * len(ids)

    monkeypatch.setattr(ev, "VLLM", Engine)
    # The CPU fixture never represents a sealed production Linux environment.
    monkeypatch.setattr(ev.letters, "require_protocol", lambda root: ev.letters.identity(ev.letters.protocol(root)))
    args = NS(model=model, stage1_id=mid, step=0, formal=True, assets_dir=assets, limit=None,
              adapter=None, baseline_summary=None, gpu_memory_utilization=.85, **FROZEN["greedy"])
    args.output_dir = gate = tmp_path / "gate"
    args.benchmarks = ["ifeval"]
    args.panel_role = "s1_gate"
    args.seed = 7
    with pytest.raises(ValueError, match="decoding"):
        ev.evaluate(args)
    args.seed = 42
    pins = dict(FROZEN["benchmarks"]["ifeval"])
    with monkeypatch.context() as patch:
        patch.setitem(FROZEN["benchmarks"], "ifeval", dict(pins, rows=540))
        with pytest.raises(ValueError, match="revision"):
            ev.evaluate(args)
    with monkeypatch.context() as patch:
        patch.setitem(FROZEN["scorers"], "scorers/instruction_following_eval/instructions.py", "0"*64)
        with pytest.raises(ValueError, match="scorer"):
            ev.evaluate(args)
    assert not calls
    result = ev.evaluate(args)
    assert not result["panel_complete"] and result["panel_scope"] == "s1_gate"
    args.benchmarks = list(BENCHMARKS[1:])
    args.panel_role = "partial"
    args.output_dir = rest = tmp_path / "remaining"
    shard = ev.evaluate(args)
    assert not shard["formal"] and not shard["panel_complete"]
    args.output_dir = assembled = tmp_path / "full"
    args.benchmarks = BENCHMARKS
    args.panel_role = "full"
    args.reuse_panel = [gate, gate]
    with pytest.raises(ValueError, match="duplicate"):
        ev.evaluate(args)
    args.reuse_panel = [gate, rest]
    monkeypatch.setattr(ev, "VLLM", lambda *a, **kw: pytest.fail("regeneration"))
    result = ev.evaluate(args)
    assert result["formal"] and result["panel_complete"] and result["panel_scope"] == "full"
    assert result["s1_source_id"] == source and len(calls) == 2960
    analysis_exchange("panel", assembled, source)
    args.output_dir = tmp_path / "rejected"
    for changed in [dict(shard, s1_source_id="0"*64),
                    dict(shard, traces_sha256="0"*64), dict(shard, max_new_tokens=1024)]:
        write_json(rest / "summary.json", changed)
        with pytest.raises(ValueError, match="Different source"):
            ev.evaluate(args)
