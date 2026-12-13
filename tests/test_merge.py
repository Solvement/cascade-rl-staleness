import json
from pathlib import Path

import pytest
import torch
from peft import LoraConfig, get_peft_model
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from cascade.merge import main, merge
from cascade.provenance import QWEN, model_fingerprint, require_pinned_source, require_stage1


def test_merge_reload(tmp_path, monkeypatch, capsys, s1_run):
    torch.manual_seed(7)
    source = str(tmp_path / "snapshots" / QWEN["revision"])
    model = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8,
        eos_token_id=2, pad_token_id=1, use_cache=False,
    ))
    model.save_pretrained(source)
    backend = Tokenizer(WordLevel({"[UNK]": 0, "[PAD]": 1, "[EOS]": 2,
                                   **{str(i): i + 2 for i in range(1, 9)}}, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]",
                                        pad_token="[PAD]", eos_token="[EOS]")
    tokenizer.chat_template = "{{ messages[0]['content'] }}"
    tokenizer.save_pretrained(source)
    policy = get_peft_model(Qwen3ForCausalLM.from_pretrained(source), LoraConfig(
        r=64, target_modules=["v_proj"], task_type="CAUSAL_LM", init_lora_weights=False))
    adapter, output = tmp_path / "adapter", tmp_path / "merged"
    policy.save_pretrained(adapter)
    # Use a tiny cached CPU fixture while exercising the real offline argument path.
    monkeypatch.setitem(QWEN, "sha256", model_fingerprint(Path(source)))
    adapter = s1_run(checkpoint=adapter)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    def no_network(*args, **kwargs):
        raise AssertionError("Offline merge attempted a network request")
    monkeypatch.setattr("socket.socket.connect", no_network)
    monkeypatch.setattr("socket.getaddrinfo", no_network)
    args = ["--source", source, "--adapter", str(adapter), "--output", str(output)]
    accounting = adapter.parent / "s1-terminal.sacct"
    good = accounting.read_bytes()
    accounting.write_bytes(good.replace(b"COMPLETED|0:0", b"FAILED|1:0", 1))
    with pytest.raises(ValueError, match="completed parent"):
        main(args)
    assert not output.exists()
    accounting.write_bytes(good)
    main(args)
    report = json.loads(capsys.readouterr().out)
    assert report == json.loads((output / "merge.json").read_text())
    assert report["examples"] == 8 and report["base_to_reload_max_abs"] > 0
    assert report["merged_to_reload_max_abs"] == report["repeat_max_abs"] == 0
    monkeypatch.setenv("CASCADE_S1_SOURCE_ID", report["s1_source_id"])
    (tmp_path/"independent.txt").write_text(report["s1_source_id"])
    monkeypatch.setenv("CASCADE_S1_SOURCE_ID_FILE", str(tmp_path/"independent.txt"))
    assert require_stage1(output, report["model_id"], step=0) == report["model_id"]
    with pytest.raises(ValueError, match="content ID"):
        require_stage1(output, report["source_id"], step=0)
    assert not (output / "adapter_config.json").exists()
    with pytest.raises(FileExistsError):
        merge(adapter, output, source)
    with pytest.raises(ValueError, match="different base"):
        merge(adapter, tmp_path / "bad", output)
    with (Path(source) / "tokenizer_config.json").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="pinned"):
        main(args)


def test_source_mismatch(tmp_path):
    path = tmp_path / QWEN["revision"]
    require_pinned_source(path, QWEN["sha256"])
    with pytest.raises(ValueError, match="pinned"):
        require_pinned_source(tmp_path, QWEN["sha256"])
    with pytest.raises(ValueError, match="pinned"):
        require_pinned_source(path, {**QWEN["sha256"], "tokenizer.json": "0" * 64})
