import json
import os
from argparse import Namespace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from cascade import evaluate
from cascade.eval_assets import BENCHMARKS, read_jsonl
from cascade.eval_backend import chat_tokens, local_model


def test_answer_scoring(tmp_path):
    score = evaluate.score_response
    assert score("math500", {"target": r"\frac{1}{2}"}, r"Answer: \boxed{0.5}", tmp_path)["correct"]
    assert not score("math500", {"target": "4"}, r"\boxed{4} then \boxed{5}", tmp_path)["correct"]
    assert score("gsm8k", {"target": "-1234.5"}, "work\n#### -1,234.50", tmp_path)["correct"]
    assert not score("gsm8k", {"target": "4"}, "The result is 4", tmp_path)["correct"]
    assert score("mmlu_redux", {"target": "D"}, "d.", tmp_path)["correct"]
    assert not score("mmlu_redux", {"target": "D"}, "D or B", tmp_path)["correct"]
    assert score("mmlu_redux", {"target": "D"}, "B</think> D", tmp_path)["correct"]
    assert not score("gsm8k", {"target": "4"}, "#### 4\n</think> no answer", tmp_path)["correct"]
    assert score("gsm8k", {"target": "4"}, "3</think>#### 4", tmp_path)["correct"]


@pytest.mark.parametrize("raw,expected", [
    (" answer \n", " answer \n"), ("<think>oops", "<think>oops"),
    ("tail</think>", ""), ("</think> C", "C"), ("<think>1</think>2</think> 3", "3"),
])
def test_final_answer(raw, expected):
    assert evaluate.final_answer(raw) == expected


@pytest.mark.parametrize("benchmark", ["ifeval", "ifbench"])
def test_strict_scorer_receives_only_final_answer(monkeypatch, tmp_path, benchmark):
    received = []

    def check(example, answers):
        received.append(answers["test"])
        return SimpleNamespace(follow_all_instructions=True, follow_instruction_list=[True])

    fake = SimpleNamespace(InputExample=lambda *args: args, test_instruction_following_strict=check)
    monkeypatch.setattr(evaluate, "strict_scorer", lambda *args: fake)
    row = dict(key=7, instruction_ids=["rule"], prompt="test", kwargs=[{}])
    for raw in ("<think>work</think> answer", " answer  ", "<think>missing"):
        evaluate.score_response(benchmark, row, raw, tmp_path)
    assert received == ["answer", " answer  ", "<think>missing"]


def test_eval_traces_and_matched_baseline(monkeypatch, tmp_path):
    class Engine:
        def __init__(self, model, adapter, **kwargs):
            self.tokenizer = self

        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["enable_thinking"] is False
            assert kwargs["add_generation_prompt"] is True
            assert messages[0]["role"] == "user"
            return [7, 9]

        def generate(self, input_ids, **kwargs):
            assert kwargs == {"max_tokens": 17, "temperature": 0}
            completion = SimpleNamespace(text="B</think> A", finish_reason="stop", stop_reason=8,
                                         token_ids=[42, 8])
            return [SimpleNamespace(outputs=[completion]) for _ in input_ids]

    monkeypatch.setattr(evaluate, "VLLM", Engine)
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model.safetensors").write_bytes(b"mock")
    asset = tmp_path / "mmlu_redux.jsonl"
    asset.write_text(json.dumps({"id": "sample", "prompt": "Question", "target": "A"}), encoding="utf-8")
    manifest = {"benchmarks": {"mmlu_redux": sha256(asset.read_bytes()).hexdigest()}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    args = Namespace(
        assets_dir=tmp_path, benchmarks=["mmlu_redux"], model=tmp_path, adapter=None,
        chat_template=None, limit=None, output_dir=tmp_path / "out", batch_size=1,
        max_new_tokens=17, max_model_len=20, gpu_memory_utilization=0.8, seed=42,
        baseline_summary=None,
    )
    baseline = evaluate.evaluate(args)
    assert baseline["metrics"]["mmlu_redux"]["accuracy"] == 1
    trace, = read_jsonl(args.output_dir / "traces.jsonl")
    assert (trace["id"], trace["response"], trace["answer"], trace["correct"]) == (
        "sample", "B</think> A", "A", True)
    assert (trace["response_tokens"], trace["prompt_tokens"]) == (2, 2)
    args.baseline_summary = args.output_dir / "summary.json"
    args.output_dir = tmp_path / "current"
    assert evaluate.evaluate(args)["panel"]["mean_drop"] == 0


@pytest.mark.skipif(not os.getenv("CASCADE_EVAL_TEST_ASSETS"), reason="requires a prepared CPU bundle")
def test_prepared_official_assets():
    assets = Path(os.environ["CASCADE_EVAL_TEST_ASSETS"]).resolve()
    manifest = json.loads((assets / "manifest.json").read_text(encoding="utf-8"))
    for name, count in zip(BENCHMARKS, (541, 300, 500, 1319, 300), strict=True):
        assert sha256((assets / f"{name}.jsonl").read_bytes()).hexdigest() == manifest["benchmarks"][name]
        rows = read_jsonl(assets / f"{name}.jsonl")
        assert len(rows) == len({row["id"] for row in rows}) == count
        if name in ("ifeval", "ifbench"):
            for row in rows:
                score = evaluate.score_response(name, row, "", assets)
                assert score["correct"] is False
                assert len(score["instruction_correct"]) == len(row["instruction_ids"])


@pytest.mark.skipif(not os.getenv("CASCADE_EVAL_TEST_MODEL"), reason="requires a local Qwen3 tokenizer")
def test_local_model_overrides_prepared_weights(tmp_path):
    from transformers import AutoTokenizer

    path = Path(os.environ["CASCADE_EVAL_TEST_MODEL"])
    model = local_model(Namespace(model=path, assets_dir=tmp_path))
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    assert tokenizer.decode(chat_tokens(tokenizer, "Test")).endswith("<think>\n\n</think>\n\n")
