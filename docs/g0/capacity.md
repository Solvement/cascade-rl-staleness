# Burst capacity checks and cost sensitivity

All times are UTC on December 12, 2026. Account `cs_gy_6923-2026fa`. Only test-only requests were used to check alternatives. Slurm did not allocate any hardware for them.

| Partition | Test and response |
| --- | --- |
| c12m85-a100-1 | Accepted one GPU for three hours at 01:50 and nine hours at 01:59. Slurm returned estimates 74446 and 74472. MaxTime was unlimited. |
| c24m170-a100-2 | Single-GPU request rejected as invalid for this job. Nodes are exclusive. |
| a100-4-std | Account or partition validation failed for one GPU. |
| g2-standard-12 | Account or partition validation failed with both generic and typed L4 requests. |

At 01:53 the single-A100 partition had 57 running, 27 configuring, and 134 pending jobs. The 200 L4 nodes were all powered down, with no active or queued L4 jobs. The Slurm association limit was 18,000 generic GPU-min. Both partition totals showed 12 billing units per one-GPU node. The account rejection prevents checking actual L4 debits. At 01:59:47 the single-A100 partition still had 131 pending and 30 configuring. The controller requeued failed provisions despite the submit flag. See [ledger and attempt history](../plan/LEDGER.md).

## L4 contingency, ineligible

A [24 GB L4](https://www.nvidia.com/en-us/data-center/l4/) has [compute capability 8.9](https://developer.nvidia.com/cuda-gpus), within the [pinned vLLM requirements](https://docs.vllm.ai/en/v0.8.5/getting_started/installation/gpu.html). The theoretical weight footprint is about 3.4 GB in BF16. The cached Qwen3 config has 28 layers, eight KV heads, head dimension 128. Each token needs 114,688 bytes of BF16 KV. Four prompts with four outputs and context 4,096 require at most 7 GiB for KV before padding and overhead. This suggests a smaller inference batch could fit. Host memory is 47,000 MB, below the 64 GiB A100 template. Neither software execution nor throughput has been measured on L4. No L4 output exists and no filter states should be mixed across backends.

## Observed cost and extrapolation limits

Job 74165 was a v1 repeated-sample diagnostic. Its 10 updates were two fresh batches and eight replays, with rewards 0.359375 on steps 1–8 and 0.921875 on steps 9–10. It took 402.71 s inside Trainer, 510 s for the successful Slurm allocation, and 1,746 s with provisioning failures. The [raw rows](74165-v1-R.jsonl) sum to 394.33 s of measured updates, 108,842 fresh tokens, and 40.72 s of generation. Mean update time was 39.43 s overall, 65.53 s on the two fresh updates, and 32.91 s per replay. Throughput was 2,673 generated tokens/s during decoding and 276 per measured update second. Device peak was 23,774 MiB. This run used the v1 training implementation. It cannot establish either v2 endpoint's capacity, timing, memory margin, or learning curve.

The four-draw filter requires 27,788 completions. At the v1 diagnostic mean of 850.33 tokens per completion this is 23.63M tokens. A throughput of 2,673 tokens/s would require about 147.3 minutes for decoding alone. At 4,000 or 6,000 tokens/s, decoding alone would take 98.5 or 65.6 minutes. These are sensitivities to an assumed length and speed. vLLM batch size, postprocessing and answer lengths can all change the result. The full filter is needed to establish counts with 1, 2 and 3 passes. Its yield remains unknown.

### Planning assumptions only

Applying 65.53 s per fresh update to every k at b=8 gives the following arithmetic. The proxy is based on two updates. No measured v2 throughput is available. A full cost forecast still needs per-k fresh generation, reference scoring, startup, checkpoint I/O and retries.

| Stage | Work | Illustrative A100-h |
| --- | ---: | ---: |
| S1 | 96 IF updates, math length proxy | 1.75 |
| P1 | 4 × 48 | 3.50 |
| I1 | 12 × 144 | 31.45 |
| I2 | 2 × 144, before extra reference cost | 5.24 |
| Optional R | 36 fresh and 252 repeated updates | 2.96 |
| G3 | one fresh 144-update rerun before evaluation | 2.62 |

The S1 launch contract specifies k=1, seed 100, r64, LR 1e-5 with 10-update linear warmup then constant and 2,048 new tokens. Linear scaling of the slower v1 fresh update (68.58 s) gives 1.83, 3.66 or 7.32 hours for b=8, 16 or 32. Template defaults of 4, 6 or 9 hours are provisional. The largest batch satisfying the measured endpoint, margin and budget gates is unknown.

The primary I1 grid alone needs 108 nonzero evaluation checkpoints plus the shared S1 baseline. The core panel costs 1,041 greedy responses and 1,024 math-prefix scores per checkpoint. A full panel uses 2,960 greedy responses plus IF KL. The v2.1 planning reserve of 20–25 evaluation hours still needs measurements, including secondary endpoints and G3. Keep filter expense separate from ongoing evaluation.

B0 requires 17,312 sampled responses plus 2,164 greedy responses, exclusive of the unscored 32-prompt timing subset. At one second per response in a batch, sampled and greedy decoding would cost 4.81 and 0.60 hours respectively. Double those estimates at two seconds, then add four checkpoint startups, scoring and I/O. The original 2–3 h greedy allowance cannot price the sampled campaign. No actual B0 rate, full-panel rate or promised wall-time feasibility follows from these scenarios.

The project ceiling and calendar must be reconciled after measurements. The protocol reserve with R was 97–122 A100-h before additional B0 sampling, filter overruns, retries and the G3 rerun. For future projections count actual E0 spend once, replace its provisional allowance, and add only remaining filter, evaluation, generation, setup and provisioning costs. The partition had no guaranteed warm GPU slot at the checks above.
