import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from hpc import fixed_backward as check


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
