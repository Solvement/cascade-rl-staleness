"""Re-save an existing diagnostic delta on the same pinned base using S1's local-path code."""
import argparse
import json
import os
from pathlib import Path

import torch
from peft import PeftConfig, get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoTokenizer

from cascade.provenance import QWEN, model_fingerprint, require_pinned_source
from cascade.train import load_policy, reference_batches


def restore(source, old, out):
    if any(os.environ.get(key) != "1" for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")):
        raise ValueError("The merge regression must be offline")
    require_pinned_source(source, model_fingerprint(source))
    old_config = PeftConfig.from_pretrained(old, local_files_only=True)
    if old_config.base_model_name_or_path != QWEN["repo"]:
        raise ValueError("Use the original Qwen diagnostic adapter")
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    batches = reference_batches(tokenizer, "cpu", 1024)
    model, probe = load_policy(str(source), False, batches, "cpu")
    weights = load_file(old / "adapter_model.safetensors")
    set_peft_model_state_dict(model, weights)
    probe.verify(model)
    restored = get_peft_model_state_dict(model)
    if set(restored) != set(weights) or any(not torch.equal(restored[k], weights[k]) for k in weights):
        raise RuntimeError("Reloaded adapter differs from the diagnostic delta")
    out.mkdir(parents=True)
    model.save_pretrained(out, safe_serialization=True)
    config = json.loads((out / "adapter_config.json").read_text())
    if config["base_model_name_or_path"] != str(source):
        raise RuntimeError("S1 path was not persisted")
    print("Offline local-base round trip", len(restored), "unchanged adapter tensors")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("old", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    restore(args.source, args.old, args.out)
