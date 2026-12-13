# Cascade GRPO training

Run from the repository root with Python 3.11 and the packages pinned in `requirements-core.txt` and `requirements-data.txt`. The training entry point uses one Linux CUDA GPU with BF16 support. It keeps TRL 0.18.1's optimizer, scheduler, and data loader, with explicit rollout and loss implementations for vLLM 0.8.5.

```bash
python -m cascade.train --stage G0 --data data/math_train.jsonl --domain math \
  --output runs/G0-k8 --k 8 --steps 16 --batch 8 --length 2048 --seed 42 --beta 0
```

Use `--k 1 --steps 16` and a separate output directory for the matching G0 run. A one-rank `torchrun --standalone --nproc_per_node=1 -m cascade.train ...` launch also uses this entry point. Input rows have a plain user `prompt` string and a verifier `target` string. The checkpoint tokenizer renders Qwen's non-thinking template. vLLM and the training forwards share the same prompt token suffix, up to `--prompt-length` (default 1024).

## Batch and rollout schedule

- `--batch` specifies prompts per **optimizer update**, with eight responses per prompt. `--batch 8 --microbatch 2` accumulates gradients over 32 microbatches per update. Whole groups remain contiguous in the generation batch and each group is assigned to one update.
- For primary k, TRL has `num_iterations=1` and `steps_per_generation=k * gradient_accumulation_steps`. A rollout samples k disjoint optimizer batches from one policy snapshot. With k=8 they are consumed in order at policy lags 0 through 7. The arms see the same seeded prompt order and response counts. Generated responses can differ as the policies diverge.
- `--repeat --k 8` sets `num_iterations=8` and generates one optimizer batch. The next eight updates share its responses, sampling log probabilities, rollout-time trainer log probabilities, and within-update order.
- One shuffled epoch uses full blocks of eight optimizer batches so the primary arms share epoch boundaries. If a small diagnostic dataset has fewer than eight batches, it drops only the tail of its own generation batch. Seeded shuffled epochs repeat when necessary.
- `--steps` and `--save-steps` must be multiples of k. Checkpoints default to every eight optimizer steps. The LR increases linearly from zero over the first ten updates and stays at `--learning-rate` (default `1e-5`). The schedule does not depend on the run budget or k.

## Objective and sampling

The trainer centers rewards within each prompt group and divides by the sample standard deviation plus `1e-4`. It uses DAPO token-level normalization over the **sum of valid completion tokens in each optimizer update**, independent of neighboring updates. Tokens actually returned at the completion cap count toward this denominator. PPO uses the exact rollout-time trainer log probability and current trainer log probability, with epsilon 0.2. The policy loss also uses the sampled-token correction `min(3, exp(old_trainer - vllm_sampler))`. Sampling is untruncated by top-p or top-k, with temperature and repetition penalty both set to 1. Each request seed derives from the run seed and response ID.

With positive beta, the current-task reverse KL uses token-wise k3 multiplied by the unclipped `exp(current_trainer - old_trainer)`, matching TRL's bias-correction option. Inference log-probability correction is separate from the PPO ratio and the KL term. The logged k=1 noise floor includes the mean absolute log-probability gap and k3 estimate of KL from the vLLM sampler to the rollout-time trainer.

vLLM uses V0 and level-1 sleep, with separate wake calls for weights and KV cache. It receives the current LoRA delta without merging into or altering the frozen training weights. Trainer log probabilities stream the output-head projection in blocks of 128 valid tokens and recompute those projections during backward.

Implementation references are the [TRL 0.18.1 trainer](https://github.com/huggingface/trl/blob/v0.18.1/trl/trainer/grpo_trainer.py), [Transformers 4.52.4 training loop](https://github.com/huggingface/transformers/blob/v4.52.4/src/transformers/trainer.py), and [vLLM 0.8.5 offline API](https://docs.vllm.ai/en/v0.8.5/api/offline_inference/llm.html).

## Stage boundary and resume

```bash
python -m cascade.train --stage S1 --model "$(bash hpc/qwen.sh)" --data data/if_train.jsonl --domain if \
  --output runs/S1 --steps 96 --k 1 --batch 8 --seed 100

python -m cascade.train --stage I2 --data data/math_filtered.jsonl --domain math \
  --stage1-id "$PI1_ID" --protocol "$PROTOCOL" --protocol-id "$PROTOCOL_ID" \
  --output runs/I2-k8-s1 --model runs/S1-merged --steps 144 --k 8 --batch 8 --seed 1 --beta 0.05
```

S1 uses the local base snapshot, and `python -m cascade.merge --source "$(bash hpc/qwen.sh)" --adapter runs/S1/checkpoint-96 --output runs/S1-merged` uses that same source. Both verify the pinned revision, weights, configuration and tokenizer. Merge also checks the adapter’s recorded base path. Stage 2 points `--model` to the reloaded standalone checkpoint with the S1 LoRA merged and unloaded. It installs a fresh rank-64, alpha-128 all-linear adapter with dropout disabled. The KL reference is the merged checkpoint with the fresh adapter disabled. Eight fixed teacher-forced cases compare that path to the reloaded standalone checkpoint at initialization and after the first positive-LR, nonzero-gradient update. The same check measures repeatability of the frozen path. It requires repeat noise at most 0.001 and max token log-probability error at most `max(0.001, 3 * repeat_noise)`. The legacy `--full` flag is outside the 40 GB LoRA protocol and skips the adapter reference proof.

`execution.json` records the absolute adapter root, job ID, resume point, model and data IDs, and terminal status. A hard kill leaves the run incomplete. Each attempt appends to `events.jsonl`. Each committed PEFT checkpoint contains `checkpoint.json` with its step, original adapter path, adapter ID and base model ID. Use these records for the analysis manifest, including failed runs.

Resume with `--resume` and the original output, data, model and training settings. The trainer loads the most recent checkpoint whose `cascade_rollout.pt` commit marker is present. It restores optimizer, scheduler, RNG and adapter state. A checkpoint taken inside a wave also stores the original prepared responses and both kinds of log probabilities. Resume truncates later metric and reward rows, and consumes the rest of any cached wave before generating again. A run ending at a complete wave boundary can be extended with a larger compatible `--steps`.

## JSONL evidence

- `metrics.jsonl` has one row per optimizer step. It records consumed raw reward sum and count, group IDs, prompt IDs, exposure IDs, active groups, truncation, active tokens, entropy, KL sum and mean, DAPO loss, clipping, sampling diagnostics, policy lag, and LR. Repeat runs log the same exposure IDs at their actual optimizer updates.
- Generation rows include tokens, time, throughput, and device memory snapshots before wake, after weight wake and sync, after KV wake and generation, and after sleep. Each update also logs wall time and allocator peak bytes. Run throughput is total generated tokens divided by total optimizer-step wall time.
- `reward_samples.jsonl` has one row per newly generated response with the source prompt and target, decoded response, raw reward, rollout, group, sample ID, and first exposure step.

The checked-in [k=1](trace-k1.jsonl), [k=8](trace-k8.jsonl), and [repeat](trace-repeat.jsonl) traces were generated for 16 real optimizer steps on CPU using a tiny merged Qwen checkpoint, two prompt groups per update, and an injected sampling backend. The [DAPO trace](trace-dapo.jsonl) records the repeatability and direct gradient comparison with unequal completion lengths. The tests also compare rollout-time selected-token log probabilities, the two IS ratios, prompt and exposure identities, post-update reference invariance, and exact mid-wave resume. Set the `CASCADE_TRACE_DIR` environment variable to `docs` when running `python -m pytest -q tests/test_train.py` to regenerate the traces. The tests use an injected sampling backend. G0 measures the actual colocated vLLM memory headroom, timing, and sampling-vs-trainer noise floor with batch eight.

## Formal v2.2 runs after the isolated IF8 revision

Keep the IF8 trainer and wrapper together at 62fefce. The original CPU traces
document v2.1 and have no v2.2 side counts. Keep every checkpoint for analysis.
Use the reloaded merge.json model_id as PI1_ID. Freeze it independently at the
S1 gate and require it in the [step-zero panel and both KL domains](eval.md).
Stage 2 requires a local merged MODEL, PI1_ID, PROTOCOL path and PROTOCOL_ID.
Compute the latter once from the reviewed JSON with `cascade.provenance.content_id`
and archive it with the approval. SHARED_LR and BATCH must match the approved values.
Resume checks the run specification, checkpoint step, adapter digest and reference ID.

- P1 JSON needs stage1_id, batch, cut_level and shared_lr. The initial
  shared_lr is 0.00001. A rerun requires initial_p1 containing the previous
  four endpoint records. No command automatically changes LR or starts a run.
- For I1/I2/R add p1, budget_ok and grid_pp. p1 is the four-cell k × seed
  matrix at update 48 for k=1/8 and seeds 101/102. Each cell records k, seed,
  step, lr, gain_pp, complete, collapse, healthy_entropy and healthy_ratios.
  Call `cascade.protocol.p1_gate` to obtain the five grid levels on success.
  Save the resulting protocol under a new ID before I1. Never overwrite an
  existing run's JSON. The same ID applies to all later arms.
- cut_level implements the ordered cuts in [DECISIONS.md](plan/DECISIONS.md),
  starting at zero. From level two onward require five_pairs_miss_dec18=true
  and capacity_evidence pointing to measured G0/S1 timing and concurrency.
- Each metrics row keeps reward_sum and reward_count, policy_lag and active_tokens.
  clip_upper_count and clip_lower_count require strict threshold crossings
  with positive and negative advantages respectively. ratio_upper_count and
  ratio_lower_count ignore advantage. is_cap_count counts the applied correction
  at 3. The legacy is_capped_fraction is the strict pre-cap exceedance.
  Divide each count by all active tokens within that lag. lag_metrics.json
  aggregates counts from the deduplicated final trace. For generate-only tokens/s
  divide total fresh generated tokens by total generation seconds.
