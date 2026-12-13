import json
import os
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from cascade import kl, kl_contract as rules
from cascade.eval_assets import read_jsonl, write_json
from cascade.provenance import QWEN, adapter_id, content_id, file_sha256, model_fingerprint, require_stage1


@pytest.fixture
def merged(tmp_path, s1_run):
    model = tmp_path / "merged"
    model.mkdir()
    write_json(model / "config.json", {})
    (model / "model.safetensors").write_bytes(b"mock merged model")
    model_id = content_id(model_fingerprint(model))
    write_json(model / "merge.json", dict(
        source_id=content_id(QWEN["sha256"]), model_id=model_id,
        premerge_to_reload_max_abs=.03, premerge_to_reload_mean_abs=.01,
        merged_to_reload_max_abs=0., repeat_max_abs=0., **s1_run(model_id)))
    return model, model_id


def test_source_and_checkpoint_binding(merged, tmp_path):
    model, expected = merged
    assert require_stage1(model, expected, step=0) == expected
    for wrong in (None, "wrong", content_id(QWEN["sha256"])):
        with pytest.raises(ValueError):
            require_stage1(model, wrong)
    with pytest.raises(ValueError):
        require_stage1(model, expected, step=16)
    checkpoint = tmp_path / "adapter"
    checkpoint.mkdir()
    write_json(checkpoint / "adapter_config.json", {})
    (checkpoint / "adapter_model.safetensors").write_bytes(b"weights")
    write_json(checkpoint / "checkpoint.json", dict(
        model_id=expected, adapter_id=adapter_id(checkpoint), step=16))
    require_stage1(model, expected, checkpoint, 16)
    for step in (0, 32):
        with pytest.raises(ValueError):
            require_stage1(model, expected, checkpoint, step)
    (checkpoint / "adapter_model.safetensors").write_bytes(b"other")
    with pytest.raises(ValueError):
        require_stage1(model, expected, checkpoint, 16)
    (model / "model.safetensors").write_bytes(b"other")
    with pytest.raises(ValueError):
        require_stage1(model, expected)


def test_formal_domains_and_savings(tmp_path):
    args = NS(formal=True, step=16, if_savings=None, domains=["math"], stage1_id="frozen")
    with pytest.raises(ValueError, match="together"):
        rules.select_domains(args)
    args.if_savings = tmp_path / "plan.json"
    decision = dict(stage="I1", stage1_id="frozen", extra_if_hours=8, matched_steps=[16, 32])
    write_json(args.if_savings, decision)
    with pytest.raises(ValueError, match="savings"):
        rules.select_domains(args)
    write_json(args.if_savings, dict(decision, extra_if_hours=8.1))
    with pytest.raises(ValueError, match="savings"):
        rules.select_domains(args)
    write_json(args.if_savings, dict(decision, deadline_risk=True))
    for step in (0, 16, 32, 48, 96, 144):
        args.step = step
        with pytest.raises(ValueError, match="together"):
            rules.select_domains(args)
    args.step = 64
    assert rules.select_domains(args) == ["math"]


def test_complete_bank_and_independent_denominators(merged, tmp_path, monkeypatch, analysis_exchange):
    from cascade import eval_kl
    model, expected = merged
    sources = {}
    for domain in rules.DOMAINS:
        path = sources[domain] = tmp_path / f"{domain}.jsonl"
        path.write_text("".join(json.dumps({"prompt": f"{domain}-{i}"}) + "\n"
                                for i in range(256)), encoding="utf-8")
    if data := os.environ.get("CASCADE_KL_TEST_HOLDOUTS"):
        sources = {d: Path(data)/f"{d}_holdout.jsonl" for d in sources}
        rules.check_sources(sources)
    else:
        monkeypatch.setattr(rules, "HOLDOUTS", {d: file_sha256(p) for d, p in sources.items()})
    math_prompts = {r["prompt"] for r in read_jsonl(sources["math"])}

    class Engine:
        def __init__(self, *args, **kwargs):
            self.tokenizer = self

        def apply_chat_template(self, messages, **kwargs):
            return [1 if messages[0]["content"] in math_prompts else 2]

        def generate(self, tokens, **kwargs):
            assert kwargs["temperature"] == 1.0 and kwargs["n"] == 4
            return [NS(outputs=[NS(token_ids=[3] * (ids[0] + i), index=i, text="mock",
                                   finish_reason="stop", stop_reason=None) for i in range(4)])
                    for ids in tokens]

    class Policy:
        def __init__(self, *args):
            pass

        def paired_scores(self, row, chunk):
            return [0.125 if row["domain"] == "math" else 0.5] * len(row["response_token_ids"])

    monkeypatch.setattr(kl, "VLLM", Engine)
    monkeypatch.setattr(eval_kl, "TransformersPolicy", Policy)
    bank = tmp_path / "bank"
    sample = NS(model=model, formal=True, stage1_id=expected, seed=42, chat_template=None,
                if_holdout=sources["if"], math_holdout=sources["math"], domains=["if", "math"],
                num_prompts=256, max_model_len=4096, max_new_tokens=2048, gpu_memory_utilization=.8,
                output_dir=bank, batch_size=64, responses_per_prompt=4)
    meta = kl.sample_reference(sample)
    if data:
        analysis_exchange("bank", bank, os.environ["CASCADE_S1_SOURCE_ID"])
    score = NS(formal=True, stage1_id=expected, step=0, current_adapter=None, if_savings=None,
               reference_dir=bank, domains=None, device="cpu", logit_chunk_size=4, output_dir=tmp_path / "out")
    result = kl.score_checkpoint(score)
    assert result["scope"] == "dual"
    banks = meta["domain_banks"]
    assert set(banks) == {"math", "if"}
    assert banks["math"]["rows_sha256"] != banks["if"]["rows_sha256"]
    assert result["s1_source_id"] == json.loads((model/"merge.json").read_bytes())["s1_source_id"]
    for d, entry in banks.items():
        assert entry["domain"] == d and entry["responses"] == 1024
        assert result["metrics"][d]["bank_id"] == entry["bank_id"]
        assert entry["s1_source_id"] == result["s1_source_id"] == result["metrics"][d]["s1_source_id"]
        assert entry["bank_id"] == content_id({k: v for k, v in entry.items() if k != "bank_id"})
    for other in ({"math": banks["math"]}, dict(banks, math=banks["if"]),
                  dict(banks, math=dict(banks["math"], s1_source_id="0"*64))):
        write_json(bank/"reference.json", dict(meta, domain_banks=other))
        with pytest.raises(ValueError, match="domain bank"):
            kl.score_checkpoint(score)
    write_json(bank/"reference.json", dict(meta, s1_source_id="0"*64))
    with pytest.raises(ValueError, match="different S1 execution"):
        kl.score_checkpoint(score)
    write_json(bank/"reference.json", meta)
    original = json.loads((model/"merge.json").read_bytes())
    write_json(model/"merge.json", dict(original, diagnostic_only=True))
    for action, args in [(kl.sample_reference, sample), (kl.score_checkpoint, score)]:
        with pytest.raises(ValueError, match="diagnostic"):
            action(args)
    write_json(model/"merge.json", original)
    for d, tokens, mean in [("math", 2560, .125), ("if", 3584, .5)]:
        metrics = result["metrics"][d]
        assert (metrics["n_active_tokens"], metrics["forward_kl_nats_sum"],
                metrics["forward_kl_nats_per_active_token"]) == (tokens, tokens * mean, mean)
        for phases in (meta["timing"], result["timing"]):
            assert phases[d]["active_tokens"] == tokens
            assert phases[d]["seconds"] > 0 and phases["startup"]["seconds"] >= 0
    rows = read_jsonl(bank / "responses.jsonl")
    with pytest.raises(ValueError, match="Incomplete"):
        rules.check_bank(dict(meta, token_sha256=rules.token_id(rows[:1024])), rows[:1024], expected)
    with pytest.raises(ValueError, match="together"):
        rules.check_bank(dict(meta, holdouts={"math": str(sources["math"])}), rows, expected)
    rows[0]["response_token_ids"].append(4)
    with pytest.raises(ValueError, match="token hash"):
        rules.check_bank(meta, rows, expected)
    rows[0] = rows[1]
    with pytest.raises(ValueError, match="duplicated"):
        rules.check_bank(dict(meta, token_sha256=rules.token_id(rows)), rows, expected)


def test_gate_rejects_source_switch_before_engine(merged, tmp_path, monkeypatch):
    from cascade import evaluate
    write_json(tmp_path / "manifest.json", {"benchmarks": {}})
    model, expected = merged
    args = NS(assets_dir=tmp_path, formal=True, model=model, step=0, limit=None,
              chat_template=None, adapter=None, stage1_id="wrong", benchmarks=[])
    monkeypatch.setattr(evaluate, "VLLM", lambda *_a, **_k: pytest.fail("Unexpected model load"))
    with pytest.raises(ValueError, match="content ID"):
        evaluate.evaluate(args)
    args.stage1_id = expected
    args.baseline_summary = tmp_path / "baseline.json"
    write_json(args.baseline_summary, {"model_id": "other", "step": 0, "formal": True})
    with pytest.raises(ValueError, match="Baseline"):
        evaluate.evaluate(args)
    meta = json.loads((model/"merge.json").read_bytes())
    del meta["diagnostic_only"]
    write_json(model/"merge.json", meta)
    with pytest.raises(ValueError, match="diagnostic"):
        evaluate.evaluate(args)
