"""Shared, offline vLLM entry points for checkpoint accuracy and forward KL."""

import json
import os
from pathlib import Path

from cascade.eval_assets import DEFAULT_ASSETS


def positive_int(value):
    from argparse import ArgumentTypeError

    count = int(value)
    if count < 1:
        raise ArgumentTypeError("expected a positive integer")
    return count


def add_model_args(parser, *, require_model=False):
    if not require_model:
        parser.add_argument("--assets-dir", type=Path, default=DEFAULT_ASSETS)
    model_help = ("Local standalone merged stage-1 model directory." if require_model else
                  "Local model directory, or the prepared model if omitted.")
    parser.add_argument("--model", type=Path, required=require_model, help=model_help)
    parser.add_argument("--chat-template", type=Path, help="Optional local Jinja chat template.")
    parser.add_argument("--max-new-tokens", type=positive_int, default=2048)
    parser.add_argument("--max-model-len", type=positive_int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    add_runtime_args(parser)


def add_runtime_args(parser):
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--batch-size", type=positive_int, default=64)


def local_model(args):
    if args.model is not None:
        return args.model.resolve()
    manifest = json.loads((args.assets_dir / "manifest.json").read_text(encoding="utf-8"))
    model = manifest["model"]
    if model is None or model["tokenizer_only"]:
        raise ValueError("Prepare model weights or pass --model with a local model directory")
    return (args.assets_dir / model["path"]).resolve()


def require_standalone_model(model):
    if not (model / "config.json").is_file() or (model / "adapter_config.json").exists():
        raise ValueError(f"Expected a standalone model directory at {model}")


def chat_tokens(tokenizer, prompt, template=None):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        chat_template=template,
    )


class VLLM:
    def __init__(self, model, adapter, *, max_model_len, gpu_memory_utilization, seed):
        require_standalone_model(model)
        lora_opts = {}
        if adapter is not None:
            adapter = adapter.resolve()
            config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
            rank = config["r"]
            # vLLM allocates LoRA buffers at a discrete set of supported ranks.
            rank_limit = next((n for n in (8, 16, 32, 64, 128, 256, 320, 512) if n >= rank), None)
            if rank_limit is None:
                raise ValueError(f"Unsupported LoRA rank {rank} in {adapter}")
            lora_opts = {"enable_lora": True, "max_lora_rank": rank_limit}

        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                          VLLM_NO_USAGE_STATS="1", VLLM_USE_V1="0")
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest

        self.sampling_params = SamplingParams
        self.max_model_len = max_model_len
        self.adapter = LoRARequest("checkpoint", 1, str(adapter)) if adapter else None
        self.engine = LLM(
            model=str(model), max_model_len=max_model_len, seed=seed,
            gpu_memory_utilization=gpu_memory_utilization, enable_prefix_caching=False,
            enable_chunked_prefill=True, max_num_batched_tokens=1024,
            generation_config="vllm", **lora_opts,
        )
        self.tokenizer = self.engine.get_tokenizer()
        config_path = model / "generation_config.json"
        config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
        eos = config.get("eos_token_id")
        if eos is None:
            eos = self.tokenizer.eos_token_id
        self.stop_ids = eos if isinstance(eos, list) else [eos] if eos is not None else []

    def generate(self, token_lists, *, max_tokens, temperature, n=1, seeds=None):
        if any(not ids or len(ids) + max_tokens > self.max_model_len for ids in token_lists):
            raise ValueError("A prompt plus its generation budget exceeds --max-model-len "
                             "or has zero tokens")
        options = dict(max_tokens=max_tokens, temperature=temperature, n=n, top_p=1.0,
                       top_k=-1, repetition_penalty=1.0, stop_token_ids=self.stop_ids)
        params = self.sampling_params(**options)
        if seeds is not None:
            params = [self.sampling_params(seed=seed, **options) for seed in seeds]
        outputs = self.engine.generate(
            [{"prompt_token_ids": ids} for ids in token_lists],
            params, lora_request=self.adapter, use_tqdm=False,
        )
        if [list(out.prompt_token_ids) for out in outputs] != token_lists:
            raise RuntimeError("vLLM returned different or reordered prompt token IDs")
        return outputs
