import json
import os
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import pytest

from cascade import b0


def test_upstream_response_handling():
    result = b0.response_for_checker("thinking</think> \n final <|im_end|> tail <|eot_id|>")
    assert result == {"response": "final", "reason": True, "reason_text": "thinking"}
    result = b0.response_for_checker("  answer \n<|end_of_text|>tail</think>")
    assert result == {"response": "  answer \n", "reason": False, "reason_text": ""}
    assert b0.response_for_checker("reason</think>answer</think>rest")["response"] == "answer</think>rest"


def test_timing_records_native_eos_caps_and_scorer_time(monkeypatch, tmp_path):
    scored = []

    def score(benchmark, row, response, assets):
        scored.append((benchmark, row["key"], response))
        return {"correct": True}

    class Engine:
        def generate(self, inputs, params, *, use_tqdm):
            assert use_tqdm is False
            assert [param.max_tokens for param in params] == [32766, 32765]
            assert all(not param.stop and not param.stop_token_ids and not param.ignore_eos for param in params)
            assert all(param.n == 1 and param.top_k == -1 for param in params)
            stop = SimpleNamespace(text="think</think> final<|im_end|>", token_ids=[6, 151645],
                                   finish_reason="stop", stop_reason=None)
            length = SimpleNamespace(text="partial", token_ids=[7], finish_reason="length", stop_reason=None)
            return [SimpleNamespace(prompt_token_ids=row["prompt_token_ids"], outputs=[out])
                    for row, out in zip(inputs, (stop, length), strict=True)]

    monkeypatch.setattr(b0, "score_response", score)
    monkeypatch.setattr(b0, "resolved_params", lambda params: vars(params).copy())
    rows = [{"key": 7, "prompt_token_ids": [1, 2], "max_new_tokens": 32766},
            {"key": 19, "prompt_token_ids": [1, 3, 2], "max_new_tokens": 32765}]
    stream = StringIO()
    seeds = (*b0.SAMPLE_SEEDS, None)
    assert seeds == (*range(1101, 1109), None)
    for seed in seeds:
        timing = b0.time_pass(Engine(), SimpleNamespace, rows, tmp_path, stream, seed=seed)
        assert (timing["n"], timing["n_truncated"], timing["generated_tokens"]) == (2, 1, 3)
        assert timing["generation_seconds"] >= 0
        assert timing["scorer_seconds"] >= 0
        params = timing["resolved_sampling"]
        assert "max_tokens" not in params
        assert (params["seed"], params["temperature"], params["top_p"]) == (
            (None, 0.0, 1.0) if seed is None else (seed, 0.6, 0.95)
        )
    traces = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert len(traces) == len(scored) == 18
    assert scored[:2] == [("ifeval", 7, "final"), ("ifeval", 19, "partial")]
    assert traces[0]["raw_response"] == "think</think> final<|im_end|>"
    assert traces[0]["response_token_ids"][-1] == 151645
    assert traces[1]["truncated"]
    assert all("correct" not in trace for trace in traces)


@pytest.mark.skipif(not os.getenv("CASCADE_B0_TEST_ASSETS"), reason="requires the prepared B0 tokenizer")
def test_pinned_nvidia_assets_and_non_thinking_tokenizer():
    from transformers import AutoTokenizer

    assets = Path(os.environ["CASCADE_B0_TEST_ASSETS"]).resolve()
    manifest = json.loads((assets / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["model"]["revision"] == "9b379bd8f8ecb1feb19825efefe319bd30d8a223"
    assert manifest["upstream"]["revision"] == "276a779fe0c1fe2d63a68fd573fec7b4b0a1907e"
    assert manifest["upstream"]["sha256"] == b0.UPSTREAM_SHA256
    model_path = assets / b0.MODEL_PATH
    assert b0.tokenizer_hashes(model_path) == manifest["model"]["tokenizer_sha256"]
    rows = b0.select_timing_rows(b0.checked_rows(assets))
    assert [row["key"] for row in rows] == manifest["prompt_keys"] == [
        3633, 286, 1908, 374, 2355, 2736, 1392, 2905, 3506, 2398, 3376, 2739, 152, 3335, 1980,
        334, 1287, 3534, 2070, 1154, 3409, 2921, 2229, 3425, 3324, 3084, 331, 1825, 3755, 1040,
        1498, 2243,
    ]
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    assert b0.verify_tokenizer(tokenizer, model_path) == manifest["tokenizer_probe"]
    requests = b0.timing_inputs(tokenizer, rows)
    for row in requests:
        assert row["rendered_prompt"].endswith(" /no_think<|im_end|>\n<|im_start|>assistant\n")
        assert len(row["prompt_token_ids"]) + row["max_new_tokens"] == 32768
    assert b0.score_response("ifeval", rows[0], "", assets)["correct"] is False
