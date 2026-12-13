import math
from argparse import Namespace
from types import SimpleNamespace

import pytest

from cascade import kl
from cascade.eval_assets import append_jsonl, read_jsonl


@pytest.fixture
def bank(tmp_path, monkeypatch):
    class Engine:
        def __init__(self, model, adapter, **kwargs):
            assert model == tmp_path / "merged-stage1"
            assert adapter is None
            self.tokenizer = self

        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["enable_thinking"] is False
            return [1, 2]

        def generate(self, token_lists, *, max_tokens, temperature, n, seeds):
            assert (temperature, max_tokens, n) == (1.0, 5, 4)
            assert len(seeds) == len(token_lists)
            return [
                SimpleNamespace(outputs=[
                    SimpleNamespace(token_ids=[3] * index + [4], index=index,
                                    text="sample", finish_reason="stop", stop_reason=4)
                    for index in range(n)
                ])
                for _ in token_lists
            ]

    monkeypatch.setattr(kl, "VLLM", Engine)
    holdout = tmp_path / "holdout.jsonl"
    with holdout.open("w", encoding="utf-8") as stream:
        for prompt in ("first question", "second question", "first question"):
            append_jsonl(stream, {"prompt": prompt, "target": "unused"})
    args = Namespace(
        model=tmp_path / "merged-stage1", chat_template=None, seed=42,
        if_holdout=holdout, math_holdout=holdout, domains=["if", "math"],
        num_prompts=2, max_model_len=20, max_new_tokens=5, gpu_memory_utilization=0.8,
        output_dir=tmp_path / "bank", batch_size=2, responses_per_prompt=4,
    )
    args.model.mkdir()
    (args.model / "config.json").write_text("{}", encoding="utf-8")
    (args.model / "model.safetensors").write_bytes(b"mock")
    kl.sample_reference(args)
    return args


def test_sample_bank_and_domain_selection(bank, tmp_path):
    rows = read_jsonl(bank.output_dir / "responses.jsonl")
    assert len(rows) == 16
    assert all(row["response_token_ids"][-1] == 4 for row in rows)
    math_rows = [row for row in rows if row["domain"] == "math"]
    assert [(row["source_row"], row["sample"]) for row in math_rows] == [
        (index, sample) for index in range(2) for sample in range(4)
    ]
    bank.domains = ["math"]
    bank.if_holdout = tmp_path / "missing.jsonl"
    bank.output_dir = tmp_path / "math-only"
    metadata = kl.sample_reference(bank)
    assert set(metadata["holdouts"]) == {"math"}
    assert read_jsonl(bank.output_dir / "responses.jsonl") == math_rows


def test_exact_kl_analytic():
    torch = pytest.importorskip("torch")
    from cascade.eval_kl import forward_kl

    p = torch.tensor([0.75, 0.25])
    q = torch.tensor([0.50, 0.50])
    expected = 0.75 * math.log(1.5) + 0.25 * math.log(0.5)
    assert forward_kl(p.log(), p.log()).item() == 0
    assert forward_kl(p.log(), q.log()).item() == pytest.approx(expected)


def test_prefill_and_reference_adapter_on_local_qwen3(bank, tmp_path):
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(42)
    config = Qwen3Config(
        vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8, max_position_embeddings=64,
    )
    base = Qwen3ForCausalLM(config).eval()
    base.save_pretrained(bank.model)
    bank.output_dir = tmp_path / "real-model-bank"
    kl.sample_reference(bank)
    base = Qwen3ForCausalLM.from_pretrained(bank.model, local_files_only=True).eval()
    adapter_path = tmp_path / "adapter"
    adapter = peft.get_peft_model(
        base, peft.LoraConfig(r=2, target_modules=["v_proj"], task_type="CAUSAL_LM")
    ).eval()
    with torch.no_grad():
        adapter.base_model.model.model.layers[0].self_attn.v_proj.lora_B.default.weight.fill_(1)
    adapter.save_pretrained(adapter_path)

    args = Namespace(
        reference_dir=bank.output_dir, current_adapter=None,
        domains=["math"], logit_chunk_size=1, device="cpu", output_dir=tmp_path / "identity",
    )
    result = kl.score_checkpoint(args)
    assert result["metrics"] == {"math": {"forward_kl_nats_sum": 0,
                                         "forward_kl_nats_per_active_token": 0,
                                         "forward_kl_nats_per_response": 0,
                                         "n_active_tokens": 20, "n_responses": 8}}

    args.output_dir = tmp_path / "changed"
    args.current_adapter = adapter_path
    result = kl.score_checkpoint(args)
    traces = read_jsonl(args.output_dir / "traces.jsonl")
    total_kl = math.fsum(row["forward_kl_nats"] for row in traces)
    assert result["metrics"]["math"]["forward_kl_nats_sum"] == pytest.approx(total_kl)
    assert total_kl > 0
    assert result["metrics"]["math"]["forward_kl_nats_per_response"] == pytest.approx(total_kl / 8)
    assert result["metrics"]["math"]["forward_kl_nats_per_active_token"] == pytest.approx(total_kl / 20)
    for row in traces:
        # Independently compute the unchunked shifted distributions with the standard LM forward.
        first = len(row["prompt_token_ids"]) - 1
        ids = torch.tensor([row["prompt_token_ids"] + row["response_token_ids"]])
        with torch.inference_mode():
            with adapter.disable_adapter():
                log_p = adapter(ids).logits[0, first:-1].log_softmax(-1)
            log_q = adapter(ids).logits[0, first:-1].log_softmax(-1)
            expected = (log_p.exp() * (log_p - log_q)).sum(-1)
        assert row["token_forward_kl_nats"] == pytest.approx(expected.tolist(), abs=2e-7)
        assert row["forward_kl_nats"] == pytest.approx(expected.sum().item(), abs=5e-7)

    with (bank.model / "config.json").open("a", encoding="utf-8") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="Frozen model differs"):
        kl.score_checkpoint(args)
    bank_path = args.reference_dir / "responses.jsonl"
    with bank_path.open("a", encoding="utf-8") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="differs from its metadata"):
        kl.score_checkpoint(args)
