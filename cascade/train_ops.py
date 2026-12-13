"""Token operations for the pinned single-process GRPO trainer."""

from dataclasses import dataclass
from math import log

import torch
from peft import PeftModel
from torch.utils.checkpoint import checkpoint

IS_CAP = 3.0
LOGIT_CHUNK = 128
LOG_IS_CAP = log(IS_CAP)


@dataclass
class Sample:
    token_ids: list[int]
    logps: list[float]
    truncated: bool


def pack_tokens(prompts, completions, pad_id):
    """Left-pad prompt prefixes and right-pad completion suffixes within a microbatch."""
    prompt_width = max(map(len, prompts))
    completion_width = max(map(len, completions))
    input_ids, masks, completion_masks = [], [], []
    for prompt, completion in zip(prompts, completions, strict=True):
        left, right = prompt_width - len(prompt), completion_width - len(completion)
        input_ids.append([pad_id] * left + list(prompt) + list(completion) + [pad_id] * right)
        completion_masks.append([True] * len(completion) + [False] * right)
        masks.append([False] * left + [True] * len(prompt) + completion_masks[-1])
    return {
        "input_ids": torch.tensor(input_ids),
        "attention_mask": torch.tensor(masks, dtype=torch.long),
        "completion_mask": torch.tensor(completion_masks, dtype=torch.bool),
    }


def on_device(batch, device):
    return {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in batch.items()}


def token_logps(model, batch, *, entropy=False):
    """Exact selected-token log-softmax, with a bounded full-vocabulary projection."""
    if isinstance(model, PeftModel):
        model = model.get_base_model()
    input_ids, attention_mask = batch["input_ids"], batch["attention_mask"]
    mask = batch["completion_mask"]
    completion_width = mask.shape[1]
    positions = (attention_mask.cumsum(dim=1) - 1).clamp_min(0)
    hidden = model.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=positions,
        use_cache=False,
    ).last_hidden_state[:, -completion_width - 1 : -1]
    head = model.get_output_embeddings()

    def project(states, targets):
        logits = head(states).float()
        normalizer = logits.logsumexp(dim=-1)
        selected = logits.gather(1, targets[:, None]).squeeze(1) - normalizer
        if not entropy:
            return selected
        with torch.no_grad():
            normalized = logits.detach() - normalizer.detach()[:, None]
            values = -(normalized.exp() * normalized).sum(dim=-1)
        return selected, values

    logits_chunks = []
    entropy_chunks = []
    targets = input_ids[:, -completion_width:][mask]
    for states, ids in zip(hidden[mask].split(LOGIT_CHUNK), targets.split(LOGIT_CHUNK), strict=True):
        result = (
            checkpoint(project, states, ids, use_reentrant=False)
            if torch.is_grad_enabled()
            else project(states, ids)
        )
        if entropy:
            selected, values = result
            entropy_chunks.append(values)
        else:
            selected = result
        logits_chunks.append(selected)
    selected = torch.cat(logits_chunks)
    return selected, torch.cat(entropy_chunks) if entropy else None


def token_objective(current, old, sampling, advantages, reference, epsilon, beta):
    """Return per-token DAPO numerators and diagnostics before batch normalization."""
    ratio = (current - old).exp()
    clipped_ratio = ratio.clamp(1 - epsilon, 1 + epsilon)
    correction = (old - sampling).clamp(max=LOG_IS_CAP).exp()
    policy = -torch.minimum(ratio * advantages, clipped_ratio * advantages) * correction
    clipped = ((ratio < 1 - epsilon) & (advantages < 0)) | ((ratio > 1 + epsilon) & (advantages > 0))
    kl = None
    if beta:
        ref_delta = reference - current
        # TRL use_bias_correction_kl weights k3 by the unclipped current/old ratio.
        kl = (ref_delta.expm1() - ref_delta) * ratio
        policy = policy + beta * kl
    return policy, correction, ratio, clipped, kl


class ReferenceProbe:
    """Compare the same fixed continuations before and after installing LoRA."""

    @torch.no_grad()
    def __init__(self, standalone, batches):
        self.batches = batches
        self.expected = [token_logps(standalone, batch)[0] for batch in batches]
        self.floor = self._max_gap(standalone)
        if self.floor > 0.001:
            raise ValueError(f"Frozen checkpoint repeatability exceeds 0.001 ({self.floor:g})")

    def _max_gap(self, model):
        return max(
            (token_logps(model, batch)[0] - expected).abs().max().item()
            for batch, expected in zip(self.batches, self.expected, strict=True)
        )

    @torch.no_grad()
    def verify(self, policy):
        training = policy.training
        policy.eval()
        try:
            with policy.disable_adapter():
                gap = self._max_gap(policy)
        finally:
            policy.train(training)
        tolerance = max(0.001, 3 * self.floor)
        if not gap <= tolerance:
            raise ValueError(f"Disabled adapter reference differs from standalone checkpoint ({gap:g} > {tolerance:g})")
        return gap
