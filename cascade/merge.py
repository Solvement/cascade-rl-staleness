"""Publish a standalone BF16 policy and measure pre-merge vs reloaded drift."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from peft import PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from cascade.provenance import content_id, model_fingerprint, require_pinned_source
from cascade.s1_source import seal
from cascade.train import reference_batches
from cascade.train_ops import token_logps


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@torch.inference_mode()
def merge(adapter, output, source, device="cpu"):
    adapter = Path(adapter)
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    source = Path(source).resolve(strict=True)
    recorded = PeftConfig.from_pretrained(str(adapter), local_files_only=True).base_model_name_or_path
    if not recorded or Path(recorded).resolve() != source:
        raise ValueError("The adapter was trained on a different base")
    require_pinned_source(source, model_fingerprint(source))
    if adapter.name != "checkpoint-96" or adapter.is_symlink():
        raise ValueError("Only the original replacement checkpoint-96 may be merged")
    origin = seal(adapter.parent, None)
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    batches = reference_batches(tokenizer, device, 1024)

    def load(path):
        return AutoModelForCausalLM.from_pretrained(
            path, torch_dtype=torch.bfloat16, local_files_only=True
        ).to(device).eval()

    def evaluate(model):
        return torch.cat([token_logps(model, batch)[0].cpu() for batch in batches])

    policy = PeftModel.from_pretrained(load(source), str(adapter), local_files_only=True).eval()
    before = evaluate(policy)
    with policy.disable_adapter():
        base = evaluate(policy)
    merged = policy.merge_and_unload(safe_merge=True).eval()
    fused = evaluate(merged)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "model"
        merged.save_pretrained(staged, safe_serialization=True)
        tokenizer.save_pretrained(staged)
        del merged, policy
        gc.collect()
        restored = load(staged)
        after = evaluate(restored)
        repeated = evaluate(restored)
        torch.testing.assert_close(fused, after, rtol=0, atol=0.001)
        torch.testing.assert_close(after, repeated, rtol=0, atol=0.001)
        if not torch.isfinite(before).all() or not torch.isfinite(after).all():
            raise ValueError("Non-finite log probabilities")
        report = {
            "base_model": str(source), "device": device, "dtype": "bfloat16",
            "source_id": content_id(model_fingerprint(source)),
            "model_id": content_id(model_fingerprint(staged)),
            "adapter_sha256": digest(adapter / "adapter_model.safetensors"),
            "weights_sha256": {p.name: digest(p) for p in sorted(staged.glob("*.safetensors"))},
            "examples": len(batches), "tokens": before.numel(),
            "premerge_to_reload_max_abs": (before - after).abs().max().item(),
            "premerge_to_reload_mean_abs": (before - after).abs().mean().item(),
            "merged_to_reload_max_abs": (fused - after).abs().max().item(),
            "base_to_reload_max_abs": (base - after).abs().max().item(),
            "repeat_max_abs": (after - repeated).abs().max().item(),
        }
        origin["model_id"] = report["model_id"]
        if origin != seal(adapter.parent, report["model_id"]):
            raise ValueError("Source changed during merge")
        report.update(diagnostic_only=False, s1_source=origin, s1_source_id=content_id(origin))
        (staged / "merge.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        staged.rename(output)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args(argv)
    require_pinned_source(args.source, model_fingerprint(args.source))
    print(json.dumps(merge(args.adapter, args.output, args.source, device=args.device), indent=2))


if __name__ == "__main__":
    main()
