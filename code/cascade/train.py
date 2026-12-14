"""Single-GPU cascaded GRPO using the pinned TRL 0.18.1 training loop."""

import argparse
import hashlib
import json
import math
import os
import socket
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, get_peft_model
from peft.tuners.lora import LoraLayer
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import GRPOConfig, GRPOTrainer
from trl.trainer.grpo_trainer import RepeatSampler

from cascade import continuity, lag_metrics
from cascade.protocol import STAGE2, validate_stage2
from cascade.provenance import require_stage1
from cascade.provenance import QWEN, checkpoint_record, content_id, execution, model_fingerprint, require_pinned_source
from cascade.train_ops import IS_CAP, ReferenceProbe, Sample, on_device, pack_tokens, token_logps, token_objective

MODEL = QWEN["repo"]
GENERATIONS = 8
STALENESS = (1, 2, 4, 8)
ROLLOUT_STATE = "cascade_rollout.pt"
METRICS = "metrics.jsonl"
REWARD_SAMPLES = "reward_samples.jsonl"


class EpochRepeatSampler(RepeatSampler):
    def __init__(self, *args, epoch_block, **kwargs):
        super().__init__(*args, **kwargs)
        self.complete_prompts = self.num_samples // epoch_block * epoch_block

    def set_epoch(self, epoch):
        # Accelerate's skip_first_batches builds a new loader whose iteration
        # starts at 0. Keep the epoch already set by Trainer on the shared sampler.
        self.epoch = max(epoch, getattr(self, "epoch", 0))
        if self.shuffle:
            self.generator.manual_seed(self.seed + self.epoch)

    def __len__(self):
        return self.complete_prompts * self.mini_repeat_count * self.repeat_count

    def __iter__(self):
        indices = (
            torch.randperm(self.num_samples, generator=self.generator).tolist()
            if self.shuffle else list(range(self.num_samples))
        )
        for start in range(0, self.complete_prompts, self.batch_size):
            group = indices[start : start + self.batch_size]
            for _ in range(self.repeat_count):
                for index in group:
                    yield from (index,) * self.mini_repeat_count


def latest_checkpoint(output):
    checkpoints = []
    for path in output.glob("checkpoint-*"):
        suffix = path.name.removeprefix("checkpoint-")
        if suffix.isdecimal() and (path / ROLLOUT_STATE).is_file():
            checkpoints.append((int(suffix), path))
    if not checkpoints:
        raise ValueError(f"No complete Cascade checkpoint found in {output}")
    return max(checkpoints)[1]


def read_rollout_state(checkpoint, run_spec, cycle_steps):
    payload = torch.load(checkpoint / ROLLOUT_STATE, map_location="cpu", weights_only=True)
    if payload["spec"] != run_spec:
        raise ValueError("Resume must use the original data, adapter and training settings")
    step = payload["step"]
    trainer_step = json.loads((checkpoint / "trainer_state.json").read_text(encoding="utf-8"))["global_step"]
    if (
        step != trainer_step
        or checkpoint.name != f"checkpoint-{step}"
        or bool(payload["buffer"]) != bool(step % cycle_steps)
    ):
        raise ValueError(f"Inconsistent GRPO rollout state in {checkpoint}")
    return payload


def rewind_jsonl(path, step):
    if not path.exists():
        return
    temporary = path.with_suffix(".tmp")
    with path.open(encoding="utf-8") as source, temporary.open("w", encoding="utf-8") as destination:
        for line in source:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if not line.endswith("\n"):  # Interrupted append
                    break
                raise
            if row["step"] <= step:
                destination.write(line)
    temporary.replace(path)


class CascadeTrainer(GRPOTrainer):
    def __init__(self, *args, run_spec, reference_probe=None, model_source=None, journal=None, **kwargs):
        self.journal = journal
        if run_spec.get("stage") in STAGE2 or "math_pool" in run_spec:
            if journal is None or run_spec.get("attempt_id") != journal.attempt:
                raise ValueError("Missing registered continuous training attempt")
        # Keep the 0.18.1 Trainer, optimizer, and dataloader. Its vLLM constructor
        # has no sleep support and its rollout drops sampler log probabilities.
        super().__init__(*args, **kwargs)
        if self.accelerator.num_processes != 1 or self.accelerator.gradient_accumulation_steps != 1:
            raise ValueError("Cascade requires one process and Trainer-managed gradient accumulation")
        self.accumulation = self.args.gradient_accumulation_steps
        self.updates_per_rollout, remainder = divmod(self.args.steps_per_generation, self.accumulation)
        self.cycle_steps = self.updates_per_rollout * self.num_iterations
        if remainder or (self.updates_per_rollout > 1 and self.num_iterations > 1):
            raise ValueError("Use disjoint optimizer batches or repeat one optimizer batch")
        self.run_spec = run_spec
        if "math_pool" in run_spec:
            from cascade.math_pool import order
            self.ordered_prompts = order(run_spec["seed"])
        self.reference_probe = reference_probe
        self.reference_check = {}
        if reference_probe is not None:
            self.reference_check = {
                "reference_check_samples": len(reference_probe.batches),
                "reference_check_repeat_floor": reference_probe.floor,
                "reference_check_max_abs": reference_probe.verify(self.model),
                "reference_post_update_verified": False,
            }
            self._reference_versions = {
                name: weight._version for name, weight in self.model.named_parameters() if ".lora_" not in name
            }
        self.metrics_path = Path(self.args.output_dir) / METRICS
        self.reward_samples_path = Path(self.args.output_dir) / REWARD_SAMPLES
        self._buffered_inputs = None
        self._step_started = None
        self.llm = self._make_vllm(model_source) if model_source is not None else None

    def _get_train_sampler(self, dataset=None):
        dataset = self.train_dataset if dataset is None else dataset
        prompts_per_update = self.args.per_device_train_batch_size * self.accumulation // self.num_generations
        batch_size = self.args.generation_batch_size // self.num_generations
        # Use a common epoch boundary for every primary k so seeded prompt
        # ordering still matches when crossing epochs and resuming.
        epoch_block = prompts_per_update * max(STALENESS)
        if len(dataset) < epoch_block:
            epoch_block = batch_size
        return EpochRepeatSampler(
            dataset,
            mini_repeat_count=self.num_generations,
            batch_size=batch_size,
            repeat_count=self.cycle_steps * self.accumulation,
            shuffle=self.shuffle_dataset,
            seed=self.args.seed,
            epoch_block=epoch_block,
        )

    def _make_vllm(self, model_source):
        from vllm import LLM
        from cascade.v0_cleanup import pin_callbacks

        pin_callbacks()
        engine = LLM(
            model=model_source,
            dtype="bfloat16",
            tensor_parallel_size=1,
            distributed_executor_backend="external_launcher",
            seed=int(self.args.seed),
            gpu_memory_utilization=self.args.vllm_gpu_memory_utilization,
            max_num_seqs=min(64, self.args.per_device_train_batch_size * self.accumulation),
            max_model_len=self.max_prompt_length + self.max_completion_length,
            enforce_eager=True,
            enable_sleep_mode=True,
            generation_config="vllm",
        )
        engine.sleep(level=1)
        return engine

    @torch.no_grad()
    def _move_model_to_vllm(self):
        base = self.model
        if isinstance(self.model, PeftModel):
            base = self.model.get_base_model()
        runner = self.llm.llm_engine.model_executor.driver_worker.model_runner

        def weights():
            for name, param in base.named_parameters():
                if ".lora_" in name:
                    continue
                if name.endswith(".base_layer.weight"):
                    layer = base.get_submodule(name.removesuffix(".base_layer.weight"))
                    if isinstance(layer, LoraLayer):
                        # In-place BF16 merge/unmerge would drift the frozen reference.
                        param = (param + layer.get_delta_weight(self.model.active_adapter)).to(param.dtype)
                yield name.replace(".base_layer.", "."), param

        runner.model.load_weights(weights())
        self.llm.reset_prefix_cache()

    def _request_seed(self, index):
        update_width = self.args.per_device_train_batch_size * self.accumulation
        return (self.args.seed * 1_000_003 + self.state.global_step * update_width + index) % (2**63)

    def _sample_rollout(self, prompt_ids):
        from vllm import SamplingParams

        eos_ids = self.model.generation_config.eos_token_id
        params = [
            SamplingParams(
                temperature=1.0, top_p=1.0, top_k=-1, repetition_penalty=1.0,
                max_tokens=self.max_completion_length, logprobs=1,
                stop_token_ids=[eos_ids] if isinstance(eos_ids, int) else eos_ids,
                seed=self._request_seed(index),
            )
            for index in range(len(prompt_ids))
        ]
        if hasattr(self, "record_request_seeds"):
            self.record_request_seeds([p.seed for p in params])
        torch.cuda.empty_cache()
        device = self.accelerator.device
        free, total = torch.cuda.mem_get_info(device)
        memory = {"before_wake": total - free}
        self.llm.wake_up(tags=["weights"])
        memory["weights_awake"] = total - torch.cuda.mem_get_info(device)[0]
        self._move_model_to_vllm()
        memory["after_weight_sync"] = total - torch.cuda.mem_get_info(device)[0]
        self.llm.wake_up(tags=["kv_cache"])
        memory["kv_awake"] = total - torch.cuda.mem_get_info(device)[0]
        try:
            start = time.perf_counter()
            outputs = self.llm.generate(
                [{"prompt_token_ids": ids} for ids in prompt_ids], sampling_params=params, use_tqdm=False
            )
            seconds = time.perf_counter() - start
            memory["after_generate"] = total - torch.cuda.mem_get_info(device)[0]
            samples = []
            for request in outputs:
                completion, = request.outputs
                ids = list(completion.token_ids)
                logps = [
                    row[token].logprob for token, row in zip(ids, completion.logprobs, strict=True)
                ]
                samples.append(Sample(ids, logps, completion.finish_reason == "length"))
        finally:
            self.llm.sleep(level=1)
        memory["after_sleep"] = total - torch.cuda.mem_get_info(device)[0]
        return samples, seconds, memory

    @torch.no_grad()
    def _score_rollout(self, inputs):
        generated_at = self.state.global_step
        group_width = self.num_generations
        prompt_keys = [row["prompt_id"] for row in inputs]
        if "math_pool" in self.run_spec:
            from cascade.math_pool import prompts as expected_prompts
            expected = [pid for offset in range(self.updates_per_rollout)
                        for pid in expected_prompts(self.ordered_prompts, generated_at + offset,
                                                    repeat=self.run_spec["repeat"]) for _ in range(8)]
            if prompt_keys != expected:
                raise ValueError("e352 prompt stream diverged before generation")
        for start in range(0, len(inputs), group_width):
            if prompt_keys[start : start + group_width] != [prompt_keys[start]] * group_width:
                raise ValueError("All completions in a GRPO prompt group must stay together")
        prompts = [row["prompt"] for row in inputs]
        encoded = self.processing_class(prompts, add_special_tokens=False)["input_ids"]
        prompt_ids = [ids[-self.max_prompt_length :] for ids in encoded]
        samples, seconds, memory = self._sample_rollout(prompt_ids)
        if len(samples) != len(inputs) or any(
            not sample.token_ids
            or len(sample.token_ids) != len(sample.logps)
            or not all(map(math.isfinite, sample.logps))
            for sample in samples
        ):
            raise ValueError("Every sampled token must have a finite sampling log probability")
        completion_ids = [sample.token_ids for sample in samples]
        completions = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)
        reward_func, = self.reward_funcs
        rewards = torch.as_tensor(reward_func(
            prompts=prompts, completions=completions, completion_ids=completion_ids,
            target=[row["target"] for row in inputs],
        ), dtype=torch.float32)
        if rewards.shape != (len(inputs),) or not rewards.isfinite().all():
            raise ValueError("Reward function must return one finite reward per completion")
        grouped_rewards = rewards.view(-1, self.num_generations)
        means = grouped_rewards.mean(dim=1)
        stds = grouped_rewards.std(dim=1)
        advantages = grouped_rewards - means[:, None]
        if self.scale_rewards:
            advantages = advantages / (stds[:, None] + 1e-4)
        advantages = advantages.flatten()

        microbatches, step_metrics = [], []
        micro = self.args.per_device_train_batch_size
        update = micro * self.accumulation
        token_counts = [len(ids) for ids in completion_ids]
        self.state.num_input_tokens_seen += sum(map(len, prompt_ids)) + sum(token_counts)
        for update_start in range(0, len(samples), update):
            update_end = update_start + update
            lengths = token_counts[update_start:update_end]
            flags = [sample.truncated for sample in samples[update_start:update_end]]
            terminated = [length for length, clipped in zip(lengths, flags, strict=True) if not clipped]
            group_slice = slice(update_start // group_width, update_end // group_width)
            groups = []
            for start in range(update_start, update_end, group_width):
                first_id = generated_at * update + start
                groups.append({
                    "group_id": first_id // group_width,
                    "prompt_id": prompt_keys[start],
                    "exposure_ids": list(range(first_id, first_id + group_width)),
                })
            step_metrics.append({
                "reward": means[group_slice].mean().item(),
                "reward_sum": rewards[update_start:update_end].sum().item(),
                "reward_count": len(lengths),
                "reward_std": stds[group_slice].mean().item(),
                "frac_reward_zero_std": (stds[group_slice] < 1e-8).float().mean().item(),
                "prompt_groups": len(groups),
                "active_groups": (stds[group_slice] >= 1e-8).sum().item(),
                "groups": groups,
                "completions/mean_length": sum(lengths) / len(lengths),
                "completions/min_length": min(lengths),
                "completions/max_length": max(lengths),
                "completions/clipped_ratio": sum(flags) / len(flags),
                "completions/mean_terminated_length": sum(terminated) / max(1, len(terminated)),
                "completions/min_terminated_length": min(terminated, default=0),
                "completions/max_terminated_length": max(terminated, default=0),
                "dapo_tokens": sum(lengths),
            })
            for start in range(update_start, update_end, micro):
                end = start + micro
                packed = pack_tokens(
                    prompt_ids[start:end], completion_ids[start:end], self.processing_class.pad_token_id
                )
                device_batch = on_device(packed, self.accelerator.device)
                old, _ = token_logps(self.model, device_batch)
                reference = None
                if self.beta:
                    if self.ref_model is None:
                        with self.model.disable_adapter():
                            reference, _ = token_logps(self.model, device_batch)
                    else:
                        reference, _ = token_logps(self.ref_model, device_batch)
                packed.update(
                    old=old.cpu(),
                    sampling=torch.tensor([logp for sample in samples[start:end] for logp in sample.logps]),
                    reference=reference.cpu() if reference is not None else None,
                    advantages=advantages[start:end].repeat_interleave(torch.tensor(token_counts[start:end])),
                    dapo_tokens=sum(lengths),
                    exposure_ids=list(range(generated_at * update + start, generated_at * update + end)),
                    prompt_ids=[row["prompt_id"] for row in inputs[start:end]],
                )
                microbatches.append(packed)

        with self.reward_samples_path.open("a", encoding="utf-8") as output:
            for index, (row, completion, reward) in enumerate(zip(inputs, completions, rewards.tolist(), strict=True)):
                sample = {
                    "step": generated_at + 1,
                    "first_exposure_step": generated_at + index // update + 1,
                    "rollout": generated_at // self.cycle_steps + 1,
                    "sample": index,
                    "exposure_id": generated_at * update + index,
                    "group_id": (generated_at * update + index) // group_width,
                    "prompt_id": row["prompt_id"],
                    "prompt": row["user_prompt"],
                    "target": row["target"],
                    "completion": completion,
                    "reward": reward,
                }
                if self.journal:
                    sample["attempt_id"] = self.journal.attempt
                output.write(json.dumps(sample, ensure_ascii=False, allow_nan=False) + "\n")
        return {
            "generated_at": generated_at,
            "microbatches": microbatches,
            "step_metrics": step_metrics,
            "rollout_tokens": sum(token_counts),
            "generation_seconds": seconds,
            "generation_memory": memory,
        }

    def _prepare_inputs(self, inputs):
        if self.journal and self.journal.previous is None:
            self.journal.begin(continuity.initial_state(self))
        cycle_microsteps = self.cycle_steps * self.accumulation
        offset = self._step % cycle_microsteps
        if self._step % self.accumulation == 0:
            device = self.accelerator.device
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            self._step_started = time.perf_counter()
            self._step_sums = None
        if offset == 0:
            remaining = self.state.max_steps - self.state.global_step
            updates = min(self.updates_per_rollout, remaining)
            width = self.args.per_device_train_batch_size * self.accumulation
            selected = inputs[: updates * width]
            if len(selected) != updates * width:
                raise RuntimeError("The data loader returned a partial optimizer batch")
            self._buffered_inputs = self._score_rollout(selected)
        generation_microsteps = self.args.steps_per_generation
        if self._buffered_inputs is None:
            raise RuntimeError("A mid-cycle update requires the original rollout checkpoint")
        batch = self._buffered_inputs["microbatches"][offset % generation_microsteps]
        self._step += 1
        return on_device(batch, self.accelerator.device)

    def _compute_loss(self, model, inputs):
        current, entropy = token_logps(self.accelerator.unwrap_model(model), inputs, entropy=True)
        old, sampling = inputs["old"], inputs["sampling"]
        numerator, correction, ratio, clipped, kl = token_objective(
            current, old, sampling, inputs["advantages"], inputs["reference"], self.epsilon_low, self.beta
        )
        with torch.no_grad():
            gap = old - sampling
            sums = torch.stack([
                entropy.sum(), clipped.sum(), gap.sum(), gap.abs().sum(),
                # E_sampler[ratio - 1 - log(ratio)] estimates KL(sampler || trainer).
                (gap.expm1() - gap).sum(),
                correction.sum(), (gap > math.log(IS_CAP)).sum(), ratio.sum(),
                (current - old).abs().sum(),
                *lag_metrics.counts(ratio, inputs["advantages"], correction),
                numerator.sum(),
                kl.sum() if kl is not None else gap.new_zeros(()),
            ])
            self._step_sums = sums if self._step_sums is None else self._step_sums + sums
        # Transformers 4.52.4 divides each microbatch loss by accumulation
        # before backward. Cancel that scaling after using the full step count.
        return numerator.sum() / inputs["dapo_tokens"] * self.accumulation

    def log(self, logs, start_time=None):
        if "loss" not in logs or self._step_started is None:
            return super().log(logs, start_time)
        device = self.accelerator.device
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - self._step_started
        step = self.state.global_step
        rollout = self._buffered_inputs
        lag = step - 1 - rollout["generated_at"]
        metrics = rollout["step_metrics"][lag % self.updates_per_rollout]
        generated_tokens = rollout["rollout_tokens"] if lag == 0 else 0
        generation_seconds = rollout["generation_seconds"] if lag == 0 else 0.0
        names = ("entropy", "clip_fraction", "sampling_logp_gap", "sampling_abs_logp_gap",
                 "sampling_kl_k3", "is_correction_mean", "is_capped_fraction", "ppo_ratio_mean",
                 "policy_abs_logp_gap", *lag_metrics.COUNTS, "dapo_loss", "kl")
        if not self._step_sums.isfinite().all() or not math.isfinite(logs.get("grad_norm", 0)):
            raise FloatingPointError(f"Non-finite training statistics at optimizer step {step}")
        means = dict(zip(names, (self._step_sums / metrics["dapo_tokens"]).tolist(), strict=True))
        if (
            self.reference_probe is not None
            and not self.reference_check["reference_post_update_verified"]
            and logs.get("learning_rate", 0) > 0
            and logs.get("grad_norm", 0) > 0
        ):
            for name, version in self._reference_versions.items():
                weight = self.model.get_parameter(name)
                if weight.requires_grad or weight._version != version:
                    raise RuntimeError(f"Frozen reference parameter changed during training: {name}")
            self.reference_check["reference_post_update_max_abs"] = self.reference_probe.verify(self.model)
            self.reference_check["reference_post_update_verified"] = True
        side_totals = self._step_sums[-2-len(lag_metrics.COUNTS):-2].tolist()
        for name in lag_metrics.COUNTS:
            del means[name]
        sides = lag_metrics.fields(side_totals, metrics["dapo_tokens"])
        del sides["clip_fraction"]  # preserve the historical float32 metric
        if sides["clip_count"] != int(self._step_sums[1].item()):
            raise RuntimeError("Inconsistent side counts")
        step_logs = {
            **logs, **metrics, **means, **sides,
            "schema": "cascade-train-v2.1", "stage": self.run_spec.get("stage"),
            "seed": self.args.seed, "k": self.cycle_steps, "repeat": self.num_iterations > 1,
            "beta": self.beta, "bias_corrected": self.beta > 0, "finite": True,
            "model_id": self.run_spec.get("model_id"),
            "kl_sum": self._step_sums[-1].item() if self.beta else None,
            "active_tokens": metrics["dapo_tokens"],
            "num_tokens": self.state.num_input_tokens_seen,
            "rollout": rollout["generated_at"] // self.cycle_steps + 1,
            "generation_policy_step": rollout["generated_at"],
            "policy_lag": lag,
            "reuse": lag // self.updates_per_rollout + 1,
            "step_elapsed_seconds": elapsed,
            "generated_tokens": generated_tokens,
            "generation_seconds": generation_seconds,
            "generated_tokens_per_second": generated_tokens / generation_seconds if generation_seconds else None,
            "step_generated_tokens_per_second": generated_tokens / elapsed,
            "generation_device_memory_bytes": max(rollout["generation_memory"].values(), default=None) if lag == 0 else None,
            "generation_memory": rollout["generation_memory"] if lag == 0 else None,
            "peak_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
            "peak_reserved_memory_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
        }
        step_logs["clip_ratio/region_mean"] = means["clip_fraction"]
        if self.cycle_steps == 1:
            step_logs["k1_noise_floor_kl_k3"] = means["sampling_kl_k3"]
            step_logs["k1_noise_floor_abs_logp_gap"] = means["sampling_abs_logp_gap"]
        step_logs.update(self.reference_check)
        super().log(step_logs, start_time)
        row = {
            key: None if isinstance(value, float) and not math.isfinite(value) else value
            for key, value in self.state.log_history[-1].items()
        }
        if self.journal:
            row["attempt_id"] = self.journal.attempt
        raw = (json.dumps(row, allow_nan=False) + "\n").encode()
        with self.metrics_path.open("ab") as output:
            output.write(raw)
        if self.journal:
            self.journal.metric(step, raw)
        self._step_started = None

    def _save_checkpoint(self, model, trial):
        super()._save_checkpoint(model, trial)
        step = self.state.global_step
        assert self._step == step * self.accumulation
        checkpoint = Path(self._get_output_dir(trial)) / f"checkpoint-{step}"
        if isinstance(self.model, PeftModel):
            record = checkpoint_record(checkpoint, step, self.run_spec)
            (checkpoint / "checkpoint.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        buffer = self._buffered_inputs if step % self.cycle_steps else None
        temporary = checkpoint / f"{ROLLOUT_STATE}.tmp"
        torch.save({"spec": self.run_spec, "step": step, "buffer": buffer}, temporary)
        temporary.replace(checkpoint / ROLLOUT_STATE)
        if self.journal:
            self.journal.seal(step)

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        if self.run_spec.get("stage") in STAGE2 or "math_pool" in self.run_spec:
            raise ValueError("Continuous training cannot load a checkpoint")
        payload = read_rollout_state(Path(resume_from_checkpoint), self.run_spec, self.cycle_steps)
        buffer = payload["buffer"]
        if buffer is not None:
            needed = min(self.updates_per_rollout, self.args.max_steps - buffer["generated_at"])
            if len(buffer["step_metrics"]) < needed:
                raise ValueError("Cannot extend a completed run whose final disjoint rollout was shortened")
        super()._load_from_checkpoint(resume_from_checkpoint, model)
        self._step = payload["step"] * self.accumulation
        self._buffered_inputs = buffer
        rewind_jsonl(self.metrics_path, payload["step"])
        rewind_jsonl(self.reward_samples_path, payload["step"])

def read_dataset(path, tokenizer, minimum_rows):
    rows = []
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for line_number, line in enumerate(source, 1):
            digest.update(line)
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                prompt, target = row["prompt"], row["target"]
                if not isinstance(prompt, str) or not isinstance(target, str):
                    raise TypeError("prompt and target must be strings")
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"{path}:{line_number}: expected a JSON object with string prompt and target") from exc
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            rows.append({"prompt": rendered, "user_prompt": prompt, "target": target, "prompt_id": len(rows)})
    if len(rows) < minimum_rows:
        raise ValueError(f"{path} has {len(rows)} prompts but --batch requires {minimum_rows}")
    return Dataset.from_list(rows), digest.hexdigest()


def reward_function(domain):
    from cascade.rewards import score_if, score_math

    score = {"if": score_if, "math": score_math}[domain]

    def reward(completions, target, **_):
        return [float(score(text, answer)) for text, answer in zip(completions, target, strict=True)]

    reward.__name__ = score.__name__
    return reward


def load_policy(model_source, full, reference_batches, device, dtype=torch.bfloat16):
    base = AutoModelForCausalLM.from_pretrained(
        model_source, torch_dtype=dtype, use_cache=False
    ).to(device).eval()
    if full:
        return base, None
    probe = ReferenceProbe(base, reference_batches)
    config = LoraConfig(
        r=64, lora_alpha=128, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM"
    )
    return get_peft_model(base, config).eval(), probe


def reference_batches(tokenizer, device, prompt_length):
    batches = []
    for index in range(1, 9):
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": f"Write the number {index}."}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)[-prompt_length:]
        completion_ids = tokenizer.encode(f"The number is {index}.", add_special_tokens=False)
        batch = pack_tokens([prompt_ids], [completion_ids], tokenizer.pad_token_id)
        batches.append(on_device(batch, device))
    return batches


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--domain", choices=("if", "math"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--k", type=int, choices=STALENESS, default=1, help="Disjoint optimizer updates per rollout")
    parser.add_argument("--repeat", action="store_true", help="With --k 8, reuse one optimizer batch eight times")
    parser.add_argument("--steps", type=int, default=10, help="Total optimizer steps, including any already completed")
    parser.add_argument("--batch", type=int, default=8, help="Prompts per optimizer step, with eight completions each")
    parser.add_argument("--microbatch", type=int, default=2, help="Completions per forward/backward pass")
    parser.add_argument("--length", type=int, default=2048, help="Maximum completion tokens")
    parser.add_argument("--prompt-length", type=int, default=1024, help="Maximum prompt tokens, retaining the suffix")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stage1-id", help="Content ID of the frozen reload")
    parser.add_argument("--pool-revision", choices=["e352"])
    parser.add_argument("--protocol", type=Path, help="Frozen Stage-2 JSON")
    parser.add_argument("--protocol-id", help="Externally frozen canonical JSON SHA-256")
    parser.add_argument("--stage", choices=["G0", "S1", "P1", "I1", "I2", "R"])
    parser.add_argument("--beta", type=float, default=0.0)
    parser.add_argument("--model", type=Path, help="Standalone checkpoint with the Stage 1 adapter merged")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--full", action="store_true", help="Train all model weights")
    parser.add_argument("--save-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--vllm-memory", type=float, default=0.30, help="Fraction of GPU memory reserved for vLLM")
    args = parser.parse_args(argv)
    if continuity.continuous(args) and (args.resume or os.getenv("RESUME", "0") != "0"):
        parser.error("Continuous training cannot resume")
    if continuity.continuous(args) and not all((args.model, args.stage1_id, args.protocol, args.protocol_id)):
        parser.error("Stage 2 requires --model, --stage1-id, --protocol and --protocol-id")
    if args.repeat and args.k != 8:
        parser.error("--repeat requires --k 8")
    for name in ("k", "steps", "batch", "microbatch", "length", "prompt_length", "save_steps"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.steps % args.k or args.save_steps % args.k:
        parser.error("--steps and --save-steps must both end at complete rollout-wave boundaries (multiples of --k)")
    if args.batch * GENERATIONS % args.microbatch:
        parser.error("--microbatch must divide --batch times eight")
    if not math.isfinite(args.beta) or args.beta < 0:
        parser.error("--beta must be finite and nonnegative")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be finite and positive")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must fit an unsigned 32-bit integer")
    if not 0 < args.vllm_memory < 1:
        parser.error("--vllm-memory must be between zero and one")
    return args


def trainer_config(args):
    accumulation = args.batch * GENERATIONS // args.microbatch
    return GRPOConfig(
        output_dir=str(args.output),
        max_steps=args.steps,
        per_device_train_batch_size=args.microbatch,
        gradient_accumulation_steps=accumulation,
        steps_per_generation=accumulation if args.repeat else args.k * accumulation,
        num_generations=GENERATIONS,
        num_iterations=args.k if args.repeat else 1,
        max_prompt_length=args.prompt_length,
        max_completion_length=args.length,
        beta=args.beta,
        epsilon=0.2,
        loss_type="dapo",
        scale_rewards=True,
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        repetition_penalty=1.0,
        learning_rate=args.learning_rate,
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=10,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        use_vllm=False,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=args.vllm_memory,
        remove_unused_columns=False,
        dataloader_drop_last=True,
        disable_dropout=True,
        logging_steps=1,
        save_steps=args.save_steps,
        report_to=[],
        seed=args.seed,
    )


def configure_vllm():
    # The pinned TRL accesses vLLM's V0 driver worker for weight sync.
    os.environ["VLLM_USE_V1"] = "0"
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    if "MASTER_PORT" not in os.environ:
        with socket.socket() as listener:
            listener.bind(("", 0))
            os.environ["MASTER_PORT"] = str(listener.getsockname()[1])


def main(argv=None):
    args = parse_args(argv)
    model_hash = model_fingerprint(args.model)
    protocol = validate_stage2(args, model_hash) if args.stage in STAGE2 else None
    pool = None
    if args.domain == "math":
        from cascade.math_pool import check_run
        if args.stage == "G0":
            require_stage1(args.model, args.stage1_id, fingerprint=model_hash)
        elif args.stage not in STAGE2:
            raise ValueError("Require explicit math training stage")
        pool = check_run(args, protocol)
    journal = None
    if continuity.continuous(args):
        if protocol is None:
            protocol = json.loads(args.protocol.read_bytes())
        journal = continuity.enter(continuity.cell(args, protocol), args.output)
    if int(os.environ.get("WORLD_SIZE", "1")) != 1 or torch.cuda.device_count() != 1:
        raise SystemExit("Expose one CUDA GPU and run one training process")
    if not torch.cuda.is_bf16_supported():
        raise SystemExit("The training GPU must support BF16")

    resume = latest_checkpoint(args.output) if args.resume else None
    if not args.resume and (
        any((args.output / name).exists() for name in (METRICS, REWARD_SAMPLES))
        or any(args.output.glob("checkpoint-*"))
    ):
        raise SystemExit("Output already contains training progress. Pass --resume or choose another output")
    # Initialize a single-device Accelerator before installing the local rank
    # consumed by vLLM's external launcher, including under one-rank torchrun.
    os.environ.pop("LOCAL_RANK", None)
    config = trainer_config(args)
    device = config.device
    configure_vllm()
    set_seed(args.seed)
    model_source = str(args.model) if args.model else MODEL
    if args.stage == "S1":
        require_pinned_source(args.model, model_hash)
    tokenizer = AutoTokenizer.from_pretrained(model_source, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dataset, data_hash = read_dataset(args.data, tokenizer, args.batch * (1 if args.repeat else args.k))
    reward = reward_function(args.domain)
    run_spec = {
        key: getattr(args, key)
        for key in ("domain", "k", "repeat", "batch", "microbatch", "length", "prompt_length", "seed", "beta", "full",
                    "learning_rate", "vllm_memory")
    }
    run_spec.update(
        protocol="2.2", stage=args.stage, model_id=content_id(model_hash),
        model=MODEL if args.model is None else None, data_sha256=data_hash, model_sha256=model_hash,
        rollout_engine="vllm-v0", sleep_level=1, is_cap=IS_CAP, warmup_steps=config.warmup_steps,
    )
    if args.stage in STAGE2:
        run_spec.update(protocol_id=args.protocol_id, reference_model_id=args.stage1_id)
    if pool is not None:
        if data_hash != pool["pool_sha256"]:
            raise ValueError("Training pool changed during initialization")
        run_spec.update(math_pool=pool, reference_model_id=args.stage1_id, attempt_id=journal.attempt,
                        cell_id=journal.reg["cell_id"], protocol_id=args.protocol_id,
                        s1_source_id=os.environ["CASCADE_S1_SOURCE_ID"])
    if resume is not None:
        last_step = int(resume.name.removeprefix("checkpoint-"))
        if last_step > args.steps:
            raise SystemExit("--steps is lower than the latest checkpoint step")
        if args.stage in STAGE2:
            require_stage1(args.model, args.stage1_id, resume, last_step, fingerprint=model_hash)
        read_rollout_state(resume, run_spec, args.k)
        if last_step == args.steps:
            for name in (METRICS, REWARD_SAMPLES):
                rewind_jsonl(args.output / name, args.steps)
            print(f"{resume} already reached --steps {args.steps}")
            return

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "run.json").write_text(json.dumps(run_spec, indent=2) + "\n", encoding="utf-8")
    with execution(args.output, run_spec, args.steps, resume):
        train_policy(args, tokenizer, device, config, model_source, dataset, reward, run_spec, resume, journal)
        if latest_checkpoint(args.output).name != f"checkpoint-{args.steps}":
            raise RuntimeError("Training returned without the requested endpoint checkpoint")
        with (args.output / METRICS).open(encoding="utf-8") as stream:
            totals = lag_metrics.by_lag(json.loads(line) for line in stream)
        (args.output / "lag_metrics.json").write_text(json.dumps(totals, indent=2) + "\n", encoding="utf-8")
        if journal:
            journal.finish()


def train_policy(args, tokenizer, device, config, model_source, dataset, reward, run_spec, resume, journal=None):
    if continuity.continuous(args) and (resume is not None or not journal):
        raise ValueError("Expected a fresh registered attempt")
    samples = [] if args.full else reference_batches(tokenizer, device, args.prompt_length)
    model, reference_probe = load_policy(model_source, args.full, samples, device)
    trainer = CascadeTrainer(
        model=model,
        model_source=model_source,
        reference_probe=reference_probe,
        reward_funcs=reward,
        args=config,
        train_dataset=dataset,
        processing_class=tokenizer,
        run_spec=run_spec,
        journal=journal,
    )
    from cascade.v0_cleanup import train_and_close
    train_and_close(trainer, resume)


if __name__ == "__main__":
    main()
