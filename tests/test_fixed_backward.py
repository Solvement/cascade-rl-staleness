import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from hpc import fixed_backward as check
from hpc.fixed_control import Audit
from hpc.backward_compare import assess, compare


def test_archived_pins():
    hashes = json.loads(Path("docs/g0/76564-observed.json").read_bytes())["sha256"]
    for file, pin in check.PINS.items():
        assert hashes["Full-1/"+file] == pin


def test_repeats_and_accumulation(tmp_path):
    torch.set_num_threads(1)
    model = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
        num_key_value_heads=1, head_dim=8, use_cache=False, attention_dropout=0.0)).train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base = check.state_hash(model.state_dict())
    b = check.pack_tokens([[1, 3], [2]], [[4], [5, 6]], 0)
    with torch.no_grad():
        old, _ = check.token_logps(model, b)
    b.update(advantages=torch.tensor([1., -1., -1.]), dapo_tokens=6, old=old,
             sampling=old.clone(), reference=None)
    rng = dict(python=random.getstate(), numpy=np.random.get_state(), cpu=torch.get_rng_state())
    report = check.experiment(model, [b, b], rng, tmp_path, base)
    assert not report["comparisons"] and not report["reduction_instability"]
    assert len(report["runs"]) == 6 and check.state_hash(model.state_dict()) == base
    first, second = check.read_rows(tmp_path/"ordered-1.jsonl")
    assert first["backward"] == first["accumulated"] == second["backward"]
    assert second["accumulated"]["cpu_norm"] == 2 * first["backward"]["cpu_norm"] > 0
    assert second["accumulated"]["cpu_norm"] == pytest.approx(second["accumulated"]["norms"][0])
    assert "accumulated.gradient" in check.differences(first, second)
    assert report["runs"][0]["final_gradient"] == first["accumulated"]["gradient"]
    with pytest.raises(FileExistsError):
        check.experiment(model, [b, b], rng, tmp_path, base)


def test_nonfinite_or_missing():
    with pytest.raises(RuntimeError):
        check.gradient_report({"p": torch.tensor([float("nan")])})
    with pytest.raises(ValueError):
        check.gradient_report({"p": None})


def test_control_sums_and_matched_microbatch(tmp_path):
    torch.set_num_threads(1)
    model = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=24, hidden_size=8, intermediate_size=16, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=4, use_cache=False,
        attention_dropout=0.)).train()
    base = check.state_hash(model.state_dict())
    batches = []
    for i in range(32):
        b = check.pack_tokens([[2], [1, 3]], [[4], [1, 6]], 0)
        with torch.no_grad():
            old, _ = check.token_logps(model, b)
        b.update(advantages=torch.tensor([1., 1., -1.]) * int(i >= 4), dapo_tokens=96, old=old,
                 sampling=old.clone(), reference=None, exposure_ids=[192+2*i,193+2*i])
        batches.append(b)
    rng = dict(python=random.getstate(), numpy=np.random.get_state(), cpu=torch.get_rng_state())
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        report = check.experiment(model, batches, rng, tmp_path, base, observer=Audit())
    report.update(job="LOCAL", tokens=96, source_sha256={})
    (tmp_path/"report.json").write_text(json.dumps(report))
    assert report["active"] == 4
    for item in report["runs"]:
        assert item["audit"]["denominator"] == 96
        assert item["audit"]["manual_gradient"] == item["final_gradient"]
        assert item["audit"]["reference"] == (-1 if item["condition"] == "single" else -28)/96
    result = assess(tmp_path, tmp_path)
    assert not result["within"] and not result["cross_setting"]
    assert all(not x["changes"] and x["previous"] == [0,1,2,3] for x in result["single_vs_ordered"])
    rows = check.read_rows(tmp_path/"ordered-1.jsonl")
    assert all(not row["manual"]["changed_parameters"] for row in rows)
    with pytest.raises(ValueError, match="Different microbatch"):
        compare(rows[0], rows[1], cross_condition=True)
    altered = dict(rows[4], accumulated={})
    assert not compare(altered, rows[4], cross_condition=True)
    (tmp_path/"ordered-2.jsonl").write_text("")
    with pytest.raises(ValueError, match="Broken"):
        assess(tmp_path)
