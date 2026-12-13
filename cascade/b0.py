"""Prepare and time one pinned Nemotron-Cascade 8B IFEval checkpoint."""

import argparse
import json
import os
from hashlib import file_digest, sha256
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from cascade.eval_assets import (
    IFEVAL_REVISION, NLTK_RESOURCES, append_jsonl, download_files, instruction_rows, write_json,
)
from cascade.evaluate import score_response, strict_scorer

DEFAULT_ASSETS = Path("artifacts/raw/b0")
MODEL_REPO = "nvidia/Nemotron-Cascade-8B-Intermediate-ckpts"
MODEL_REVISION = "9b379bd8f8ecb1feb19825efefe319bd30d8a223"
MODEL_FOLDER = "Nemotron-Cascade-8B-IFRL"
MODEL_PATH = Path("models") / MODEL_REVISION / MODEL_FOLDER
UPSTREAM_REPO = "nvidia/Nemotron-Cascade-8B"
UPSTREAM_REVISION = "276a779fe0c1fe2d63a68fd573fec7b4b0a1907e"
IFEVAL_PATH = "evaluation/data/ifeval/input_data.jsonl"
UPSTREAM_SHA256 = {
    "evaluation/inference.py": "f2fc5a7c690188af4569ff34aa7617a750b48ef1ef331ad0774190520f4241e4",
    "evaluation/run.sh": "681a9416e58b34ae92eccf80f50b63d5fbde4d7e28a8b6cf1b30e7e2d3f801d2",
    IFEVAL_PATH: "67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49",
}
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                   "added_tokens.json", "vocab.json", "merges.txt")
ENGINE_VERSION = "0.8.5"
CONTEXT = 32768
BATCH_SIZE = 32
SAMPLE_SEEDS = tuple(range(1101, 1109))
EOS = 151645
PAD = 151643
IM_START = 151644
NATIVE_PREFIX = "<|im_start|>system\nYou are a helpful and harmless assistant.<|im_end|>\n"
ASSISTANT_PREFIX = "<|im_start|>assistant\n"
MARKERS = ("<|im_end|>", "<|end_of_text|>", "<|eot_id|>")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def tokenizer_hashes(model_dir):
    return {name: digest(model_dir / name) for name in TOKENIZER_FILES}


def checked_rows(assets):
    for name, expected in UPSTREAM_SHA256.items():
        if digest(assets / "upstream" / name) != expected:
            raise ValueError(f"Pinned NVIDIA asset differs from its SHA-256: {name}")
    rows = list(instruction_rows(assets / "upstream" / IFEVAL_PATH))
    if len(rows) != 541 or len({row["key"] for row in rows}) != 541:
        raise ValueError("Expected 541 distinct IFEval keys")
    return rows


def select_timing_rows(rows):
    return sorted(rows, key=lambda row: sha256(str(row["key"]).encode("utf-8")).digest())[:BATCH_SIZE]


def verify_weights(model_dir):
    index = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    shards = set(index["weight_map"].values())
    if not shards or any(not (model_dir / shard).is_file() for shard in shards):
        raise ValueError("Missing pinned model shards. Run B0 prepare without --tokenizer-only.")


def render_prompt(tokenizer, prompt):
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    expected = f"{NATIVE_PREFIX}<|im_start|>user\n{prompt} /no_think<|im_end|>\n{ASSISTANT_PREFIX}"
    if rendered != expected:
        raise ValueError("Unexpected Nemotron-Cascade non-thinking chat template rendering")
    return rendered


def verify_tokenizer(tokenizer, model_dir):
    special = tokenizer.convert_tokens_to_ids(["<|endoftext|>", "<|im_start|>", "<|im_end|>"])
    generation = json.loads((model_dir / "generation_config.json").read_text(encoding="utf-8"))
    model = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    if (special != [PAD, IM_START, EOS] or tokenizer.eos_token_id != EOS
            or tokenizer.pad_token_id != PAD or generation["eos_token_id"] != EOS
            or model["eos_token_id"] != EOS or model["max_position_embeddings"] != CONTEXT
            or model["architectures"] != ["Qwen3ForCausalLM"]):
        raise ValueError("Unexpected native EOS, special token IDs, architecture or context")
    probe = "B0 timing probe."
    rendered = render_prompt(tokenizer, probe)
    ids = tokenizer.encode(rendered, add_special_tokens=False)
    direct = tokenizer.apply_chat_template(
        [{"role": "user", "content": probe}], tokenize=True,
        add_generation_prompt=True, enable_thinking=False,
    )
    if ids != direct or ids[0] != IM_START or ids.count(IM_START) != 3 or ids.count(EOS) != 2:
        raise ValueError("Unexpected non-thinking probe tokenization")
    return {"raw_prompt": probe, "rendered_prompt": rendered, "prompt_token_ids": ids}


def prepare(assets, *, tokenizer_only=False):
    import nltk
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    assets.mkdir(parents=True, exist_ok=True)
    manifest_path = assets / "manifest.json"
    manifest_path.unlink(missing_ok=True)
    snapshot_download(UPSTREAM_REPO, revision=UPSTREAM_REVISION, local_dir=assets / "upstream",
                      allow_patterns=list(UPSTREAM_SHA256))
    rows = select_timing_rows(checked_rows(assets))

    names = ("evaluation_lib.py", "instructions.py", "instructions_util.py", "instructions_registry.py")
    paths = {f"instruction_following_eval/{name}": f"instruction_following_eval/{name}" for name in names}
    download_files("google-research/google-research", IFEVAL_REVISION,
                   {**paths, "LICENSE": "IFEval-LICENSE"}, assets / "scorers")
    for resource in NLTK_RESOURCES:
        nltk.download(resource, download_dir=str(assets / "nltk_data"), quiet=True, raise_on_error=True)

    model_dir = assets / MODEL_PATH
    patterns = [f"{MODEL_FOLDER}/*.json", f"{MODEL_FOLDER}/*.txt"]
    if not tokenizer_only:
        patterns.append(f"{MODEL_FOLDER}/*.safetensors")
    snapshot_download(MODEL_REPO, revision=MODEL_REVISION, local_dir=model_dir.parent,
                      allow_patterns=patterns)
    if not tokenizer_only:
        verify_weights(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    manifest = {
        "model": {"repo": MODEL_REPO, "revision": MODEL_REVISION, "path": MODEL_PATH.as_posix(),
                  "tokenizer_sha256": tokenizer_hashes(model_dir), "tokenizer_only": tokenizer_only},
        "upstream": {"repo": UPSTREAM_REPO, "revision": UPSTREAM_REVISION, "sha256": UPSTREAM_SHA256},
        "ifeval_scorer_revision": IFEVAL_REVISION,
        "prompt_keys": [row["key"] for row in rows],
        "tokenizer_probe": verify_tokenizer(tokenizer, model_dir),
    }
    write_json(manifest_path, manifest)
    return manifest


def make_engine(model_dir):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_NO_USAGE_STATS="1",
                      VLLM_USE_V1="0", TOKENIZERS_PARALLELISM="false")
    import torch
    from vllm import LLM, SamplingParams

    installed = version("vllm")
    if installed != ENGINE_VERSION:
        raise RuntimeError(f"Expected vLLM {ENGINE_VERSION}, got {installed}")
    settings = {
        "dtype": "bfloat16", "max_model_len": CONTEXT, "tensor_parallel_size": 1,
        "generation_config": "vllm", "gpu_memory_utilization": 0.90, "seed": SAMPLE_SEEDS[0],
        "enable_prefix_caching": False, "enable_chunked_prefill": True,
        "max_num_batched_tokens": 1024, "max_num_seqs": BATCH_SIZE, "trust_remote_code": False,
    }
    engine = LLM(model=str(model_dir), **settings)
    gpu = torch.cuda.get_device_properties(0)
    cache = engine.llm_engine.cache_config
    runtime = {
        **settings, "gpu_name": gpu.name, "gpu_total_memory_bytes": gpu.total_memory,
        "kv_cache_token_capacity": cache.num_gpu_blocks * cache.block_size,
    }
    return engine, SamplingParams, runtime


def timing_inputs(tokenizer, rows):
    requests = []
    for row in rows:
        prefix = render_prompt(tokenizer, row["prompt"])
        ids = tokenizer.encode(prefix, add_special_tokens=False)
        if not 0 < len(ids) < CONTEXT:
            raise ValueError(f"Prompt {row['key']} leaves no room for a response")
        requests.append({**row, "rendered_prompt": prefix, "prompt_token_ids": ids,
                         "max_new_tokens": CONTEXT - len(ids)})
    return requests


def response_for_checker(text):
    for marker in MARKERS:
        text = text.partition(marker)[0]
    reasoning, separator, answer = text.partition("</think>")
    if separator:
        return {"response": answer.strip(), "reason": True, "reason_text": reasoning}
    return {"response": text, "reason": False, "reason_text": ""}


def resolved_params(params):
    import msgspec

    values = {field.name: getattr(params, field.name) for field in msgspec.structs.fields(type(params))
              if not field.name.startswith("_")}
    return msgspec.to_builtins(values)


def time_pass(engine, sampling_params, requests, assets, results, *, seed):
    mode = "greedy" if seed is None else "sample"
    params = [sampling_params(n=1, seed=seed, temperature=0.0 if seed is None else 0.6,
                              top_p=1.0 if seed is None else 0.95, top_k=-1,
                              max_tokens=row["max_new_tokens"], ignore_eos=False,
                              stop=[], stop_token_ids=[])
              for row in requests]
    prompt_ids = [row["prompt_token_ids"] for row in requests]
    start = perf_counter()
    outputs = engine.generate([{"prompt_token_ids": ids} for ids in prompt_ids], params, use_tqdm=False)
    generation_seconds = perf_counter() - start
    if [list(output.prompt_token_ids) for output in outputs] != prompt_ids:
        raise RuntimeError("vLLM returned different or reordered prompt token IDs")

    records = []
    scorer_seconds = 0.0
    for row, output in zip(requests, outputs, strict=True):
        completion, = output.outputs
        ids = list(completion.token_ids)
        if not ids or len(ids) > row["max_new_tokens"] or completion.finish_reason not in ("stop", "length"):
            raise RuntimeError(f"Incomplete generation for timing prompt {row['key']}")
        result = {
            "key": row["key"], "mode": mode, "seed": seed, "raw_response": completion.text,
            **response_for_checker(completion.text), "response_token_ids": ids,
            "prompt_tokens": len(row["prompt_token_ids"]), "response_tokens": len(ids),
            "max_new_tokens": row["max_new_tokens"], "finish_reason": completion.finish_reason,
            "stop_reason": completion.stop_reason, "truncated": completion.finish_reason == "length",
        }
        start = perf_counter()
        score_response("ifeval", row, result["response"], assets)
        elapsed = perf_counter() - start
        scorer_seconds += elapsed
        records.append({**result, "scorer_seconds": elapsed})
    start = perf_counter()
    for record in records:
        append_jsonl(results, record)
    results.flush()
    io_seconds = perf_counter() - start
    settings = resolved_params(params[0])
    settings.pop("max_tokens")  # The per-prompt limits are recorded in prompts.jsonl.
    return {
        "mode": mode, "seed": seed, "generation_seconds": generation_seconds,
        "scorer_seconds": scorer_seconds, "io_seconds": io_seconds, "n": len(records),
        "n_truncated": sum(record["truncated"] for record in records),
        "generated_tokens": sum(record["response_tokens"] for record in records),
        "resolved_sampling": settings,
    }


def run_timing(assets, output_dir):
    assets = assets.resolve()
    total_start = perf_counter()
    manifest = json.loads((assets / "manifest.json").read_text(encoding="utf-8"))
    model_info = manifest["model"]
    model_dir = assets / MODEL_PATH
    if (model_info["repo"], model_info["revision"], model_info["path"], model_info["tokenizer_only"]) != (
            MODEL_REPO, MODEL_REVISION, MODEL_PATH.as_posix(), False):
        raise ValueError("Prepare the pinned B0 model weights before timing")
    if tokenizer_hashes(model_dir) != model_info["tokenizer_sha256"]:
        raise ValueError("Tokenizer differs from the prepared asset manifest")
    verify_weights(model_dir)
    rows = select_timing_rows(checked_rows(assets))
    if [row["key"] for row in rows] != manifest["prompt_keys"]:
        raise ValueError("Timing prompt keys differ from the prepared asset manifest")

    scorer_start = perf_counter()
    strict_scorer(assets, "ifeval")
    scorer_startup_seconds = perf_counter() - scorer_start
    engine_start = perf_counter()
    engine, sampling_params, settings = make_engine(model_dir)
    engine_startup_seconds = perf_counter() - engine_start
    tokenizer = engine.get_tokenizer()
    if verify_tokenizer(tokenizer, model_dir) != manifest["tokenizer_probe"]:
        raise ValueError("The vLLM tokenizer differs from the prepared tokenizer probe")
    requests = timing_inputs(tokenizer, rows)

    output_dir.mkdir(parents=True, exist_ok=False)
    with (output_dir / "prompts.jsonl").open("w", encoding="utf-8", newline="\n") as prompts:
        for request in requests:
            append_jsonl(prompts, request)
    with (output_dir / "traces.jsonl").open("w", encoding="utf-8", newline="\n") as traces:
        passes = [time_pass(engine, sampling_params, requests, assets, traces, seed=seed)
                  for seed in (*SAMPLE_SEEDS, None)]
    totals = {
        mode: {key: sum(run[key] for run in passes if run["mode"] == mode)
               for key in ("generation_seconds", "scorer_seconds", "io_seconds", "generated_tokens",
                           "n", "n_truncated")}
        for mode in ("sample", "greedy")
    }
    summary = {
        "timing_only": True, "assets": manifest,
        "runtime": {"vllm": ENGINE_VERSION, "torch": version("torch"),
                    "transformers": version("transformers"), "engine": "v0", **settings},
        "native_eos_token_id": EOS, "enable_thinking": False,
        "engine_startup_seconds": engine_startup_seconds, "scorer_startup_seconds": scorer_startup_seconds,
        "wall_seconds": perf_counter() - total_start, "totals": totals, "passes": passes,
    }
    write_json(output_dir / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Download the pinned B0 checkpoint and IFEval assets on CPU.")
    prep.add_argument("--assets-dir", type=Path, default=DEFAULT_ASSETS)
    prep.add_argument("--tokenizer-only", action="store_true", help="Check the protocol without model shards.")
    timing = commands.add_parser("time", help="Time eight sample passes and one greedy pass on one GPU.")
    timing.add_argument("--assets-dir", type=Path, default=DEFAULT_ASSETS)
    timing.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare(args.assets_dir, tokenizer_only=args.tokenizer_only)
    else:
        result = run_timing(args.assets_dir, args.output_dir)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
