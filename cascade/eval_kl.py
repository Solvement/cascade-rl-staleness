"""Memory-bounded, teacher-forced forward KL for causal language models."""

from contextlib import nullcontext

import torch
from torch.nn.functional import log_softmax

from cascade.eval_backend import require_standalone_model


def forward_kl(reference_logits, current_logits):
    """Return KL(reference || current) in nats at each vocabulary row."""
    if reference_logits.shape != current_logits.shape:
        raise ValueError("The policies must have the same vocabulary shape")
    p = log_softmax(reference_logits, dim=-1, dtype=torch.float32)
    q = log_softmax(current_logits, dim=-1, dtype=torch.float32)
    return (p.exp() * (p - q)).sum(dim=-1)


class TransformersPolicy:
    def __init__(self, model_path, device, adapter=None):
        from transformers import AutoModelForCausalLM

        require_standalone_model(model_path)
        self.device = torch.device(device)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            local_files_only=True,
            low_cpu_mem_usage=True,
            device_map={"": self.device},
            torch_dtype=torch.float32 if self.device.type == "cpu" else "auto",
            attn_implementation="sdpa",
        ).eval()
        # These architectures apply the output projection directly to decoder states.
        if self.model.config.model_type not in {"qwen2", "qwen3"}:
            raise ValueError("Chunked KL supports Qwen2 and Qwen3 causal LM checkpoints")
        self.adapter = None
        if adapter is not None:
            from peft import PeftModel

            self.adapter = PeftModel.from_pretrained(
                self.model, adapter, local_files_only=True, is_trainable=False,
            ).eval()

    def reference(self):
        return self.adapter.disable_adapter() if self.adapter is not None else nullcontext()

    def prefill(self, row):
        prompt = row["prompt_token_ids"]
        response = row["response_token_ids"]
        if not prompt or not response:
            raise ValueError("KL requires a nonempty prompt and sampled response")
        # Position i predicts input token i+1. The final sampled token is a target only.
        ids = torch.tensor([prompt + response[:-1]], dtype=torch.long, device=self.device)
        hidden = self.model.get_decoder()(input_ids=ids, use_cache=False,
                                          return_dict=True).last_hidden_state
        return hidden[0, len(prompt) - 1:]

    @torch.inference_mode()
    def paired_scores(self, row, chunk_size):
        with self.reference():
            reference = self.prefill(row)
        current = self.prefill(row) if self.adapter is not None else reference
        head = self.model.get_output_embeddings()
        scores = []
        for offset in range(0, len(reference), chunk_size):
            end = offset + chunk_size
            with self.reference():
                p = head(reference[offset:end])
            q = head(current[offset:end])
            scores.extend(forward_kl(p, q).tolist())
        return scores
