# Nemotron-Cascade deep dive: GitHub angle

Checked 2026-12-11 with `gh repo view`, `gh issue view` and the HF API. Star counts and push dates are live values from that day.

## Bottom line

- Use **verl** for the base framework. It has the most stars among RL-only frameworks, it was pushed to today, Cascade itself was built on it (per brief), and it already has an async "Reward Loop" (#4318).
- Use **Qwen3-1.7B** for the base model (fallback: Qwen2.5-1.5B-Instruct). It is dense, verl supports it, and 1.5B-class GRPO is documented to run on 1 GPU. On one A100 40GB it needs optimizer offload; see section 3.
- Best idea: a **small-scale controlled test of Cascade's central claim**. Does domain order matter (IF→Math vs Math→IF vs joint mix at equal compute), and does the KL drift on the earlier domain's prompts predict forgetting? Estimated cost: about 60–70 A100-40GB hours, run as parallel single-GPU jobs.

## 1. Repos (live stars, last push)

| Repo | Stars | Last push | Small-scale recipe / result (source = repo README unless noted) | Cost reported | Staged / multi-domain |
|---|---|---|---|---|---|
| verl-project/verl | 24,540 | 2026-12-11 | GRPO examples down to Qwen3-4B (`run_qwen3_4b_fsdp.sh`) and Qwen3.5-2B (`run_qwen3_5_2b_openr1_fsdp.sh`: batch 64, n=5, 1,536-token responses) | none in README | Rewards route by `data_source` (used by Guru/Reasoning360). `custom_dataloader` hook. No stage scheduler: chain runs from checkpoints. |
| huggingface/trl | 19,957 | 2026-12-11 | GRPOTrainer; README examples use Qwen2.5-0.5B / Qwen3-0.6B; `AsyncGRPOTrainer` is now stable | none | Multiple reward functions. Async reward functions were added (#3426, closed). |
| huggingface/open-r1 | 26,498 | 2026-10-26 | GRPO recipes for Qwen2.5-1.5B-Instruct and Qwen3-0.6B-Base; code reward; ships a Slurm `train.slurm` | "configured for 8×H100" | Goal "Step 3: multi-stage training" is in the README |
| OpenRLHF/OpenRLHF | 10,216 | 2026-11-27 | Ray + vLLM; ProRL V2 (1.5B, REINFORCE++-baseline) cited | "8×A100 quick-start template" | none found |
| THUDM/slime | 8,934 | 2026-12-04 | Megatron + SGLang; large scale | none | P1 (physics) built a "multi-stage RL training algorithm" on it |
| rllm-org/rllm (moved from agentica-project) | 5,943 | 2026-12-01 | DeepScaleR-1.5B | DeepScaleR model card: 8K context on 8×A100 for steps 0–1040, then 32×A100 for 16K/24K. AIME24 22.9→33 (8K), →43 (16K/24K). | Staged by **context length**, not by domain |
| hkust-nlp/simpleRL-reason (SimpleRL-Zoo) | 3,881 | 2025-12-23 | Qwen2.5-0.5B: avg 12.1→20.9; 1.5B: 18.5→36.1 (8K math examples, rule reward) | "min 1×A/H100-80G for 0.5B"; 7B/14B ≈ 100 steps in 15 h on 16×H100 (≈240 GPU-h) | Math only |
| NVIDIA-NeMo/RL | 2,198 | 2026-12-11 | `grpo_math_1B.yaml`: Qwen2.5-1.5B GRPO **on a single GPU**; on-policy distillation Qwen3-4B→Qwen3-1.7B-Base on 1 GPU | none | Multiple dataloaders for GRPO (#1603, closed). Nemotron-3-Nano curriculum = ordering of the data blend with shuffle off (#3117). |
| Jiayi-Pan/TinyZero | 13,276 | 2026-02-27 (deprecated → use verl) | Countdown; Qwen2.5-3B on 2 GPUs; "0.5B fails to learn reasoning" | "< $30" | — |
| LLM360/Reasoning360 (Guru) | 155 | 2026-07-03 | 92K RL examples across 6 domains on verl; Guru-7B/32B; full W&B logs public | multi-node | **Joint multi-domain**; paper "Revisiting RL for LLM Reasoning from a Cross-Domain Perspective" |
| alibaba/ROLL | API shows 0 (anomaly, do not cite) | 2026-12-11 | Qwen2.5-0.5B agentic examples | — | **`domain_batch_size`** = per-domain batch ratio inside one run |
| unslothai/unsloth | 83,400 | 2026-12-11 | Colab GRPO notebooks (Qwen3-4B) | "70% less VRAM" | — |

Also active but not small-scale or not multi-domain: AReaL 5,964 (async RL), SkyRL 2,615, prime-rl 2,303 (Qwen3-0.6B quick start). Open-Reasoner-Zero 2,103 is inactive since 2025-06 ("0.5B on a single A800/H800").

Cascade artifacts (HF API, ungated): `nvidia/Nemotron-Cascade-8B-Intermediate-ckpts` has **SFT, RLHF, IFRL, MathRL, CodeRL** folders (~16.4 GB each). Datasets: `Nemotron-Cascade-RL-Instruction-Following` (108,938 prompts with `instruction_id_list`/`kwargs` for a rule verifier), `-RL-Math`, `-RL-RLHF`, `-RL-SWE`, `-RM-Training`.

What is missing: none of these repos ships a **domain-sequential (cascade) recipe with forgetting metrics**. Guru and ROLL mix domains jointly. DeepScaleR stages by context length. NeMo-RL orders data by difficulty. A Cascade-style ordering experiment has to be assembled from chained runs.

## 2. Open issues that show unsolved problems

| Problem | Evidence |
|---|---|
| Entropy blow-up / collapse | verl #2738 (open, ~15 comments): with R1-Distill-1.5B, entropy rises suddenly and training crashes. One user fixed it by **dropping overlong/clipped responses** (clip ratio ≤5%). verl #5953: entropy collapse on Qwen3.5-35B-A3B. The thread also links the instability to long-CoT-distilled starts and truncated samples (length explosion). |
| Reward hacking via verifier bugs | verl #8656 (open, 2026-11-11): `prime_code` gives full reward to an answer whose `__eq__` always returns True. Hacking monitors were requested in verl #7004; the requester reports they "audit after the fact" but give no early warning. |
| Forgetting / FFT vs LoRA | verl #5308 (open): full fine-tuning RL underperforms; the replies attribute it to LR and forgetting. No resolution. |
| Multi-domain observability | NeMo-RL #2501 (open): GRPO validation **merges multi-dataset metrics into one accuracy**, so per-domain forgetting is invisible by default. A fix PR exists (#5396). |
| Reward throughput | verl #4318 RFC "Reward Loop": the legacy RewardManager scores a batch **sequentially**. The new version moves scoring into async CPU workers and will become the default. TRL #3426 did the same. Compare Cascade's 1,172 → 416 s speed-up (per brief). |
| Qwen3.5 framework risk | Its verl example pins a specific transformers commit (`run_qwen3_5_2b_openr1_fsdp.sh` header). |

## 3. Recommendation: one A100 40GB per job, 150–200 A100-h planned

Per `_compute-update.md`: ~288 A100-h left. Many single-GPU jobs can run in parallel.

- **Memory (my estimate; the day-1 smoke test settles it).** Full-param GRPO at 1.5–1.7B needs ~16 bytes/param, about 27 GB, for weights, grads and Adam. That leaves too little room for the vLLM KV cache. Fixes:
  - verl `actor.fsdp_config.optimizer_offload=True` (add `param_offload` if needed);
  - colocated vLLM freed during the update;
  - `rollout.gpu_memory_utilization≈0.4`;
  - gradient checkpointing.
  - Still OOM → LoRA (verl `examples/tuning/lora`) or Qwen3-0.6B.
- **Idle guard.** The GPU shuts down after 20 min idle. Do weight-delta math on the GPU, inside the same job as the evals.
- **Framework: verl** (FSDP backend + vLLM rollout, colocated on 1 GPU, Ray local mode).
  - Cascade's own stack, so comparisons need less translation.
  - `data_source` routing handles mixed IF + math batches.
  - Its Docker images convert with `singularity pull docker://...`.
  - Fallbacks: NeMo-RL (1-GPU 1.5B GRPO config) and TRL GRPOTrainer (simplest).
- **Model: Qwen3-1.7B** (non-thinking, ≤1K response tokens). Fallback: **Qwen2.5-1.5B-Instruct**, the size used by SimpleRL-Zoo and NeMo-RL's default config.
  - Avoid ≤0.5B: TinyZero reports 0.5B "fails to learn reasoning".
  - Avoid Qwen3.5 for the main runs (framework risk above).
- **IF verifier:** verl has no IFEval scorer. Port `open_instruct/IFEvalG` from allenai/open-instruct (3,962 stars, pushed 2026-12-10). It is CPU-only and matches the `instruction_id_list`/`kwargs` schema of the Cascade IF dataset.
- **Defaults from the issues:** mask truncated responses; log clip ratio and entropy; evaluate each domain separately.

## 4. Ideas

### Idea 1 (best): Does cascade order matter at small scale, and does KL on old-domain prompts predict forgetting?

- **Question / hypothesis.** Cascade claims domain-wise sequential RL avoids the interference of joint training. H1: at equal total steps, IF→Math keeps IFEval within 2 points of the post-IF peak, while Math→IF loses ≥3 points of MATH500, or the reverse. Order effects are asymmetric. H2: the drop on domain A after stage B correlates (Spearman ρ ≥ 0.7 across checkpoints) with KL(π_B‖π_A) measured **on domain-A prompts**. H1 and H2 are falsified if all orders land within seed noise, or if ρ < 0.3.
- **Closest work and gap.**
  - Nemotron-Cascade: one fixed order at 8B/14B; no order ablation at equal compute (verify in the paper).
  - Guru / Reasoning360: joint mixing only.
  - "RL's Razor: Why Online RL Forgets Less" (SakanaAI/rl-razor-mnist replicates its MNIST part): KL-predicts-forgetting, shown in single-task settings.
  - Gap: no public controlled order × mixture comparison with a per-domain KL predictor in multi-stage LLM RL.
- **Measured / baseline.**
  - Measured: IFEval (prompt-level strict), MATH500 or GSM8K, plus one held-out probe (e.g. an MMLU-Pro subset) after every stage. Also per-domain KL on 256 fixed prompts per domain, entropy, response length and clip ratio.
  - Baseline: the SFT/instruct model, then joint mixing at the same total steps and the same rollout budget.
  - Extension: 10% old-domain replay in stage 2.
- **Compute (estimate, verify day 1).** Qwen3-1.7B full-param with optimizer offload (or Qwen2.5-1.5B-Instruct) on 1×A100 40GB. Settings: 32 prompts × 8 rollouts, ≤1K response tokens (non-thinking), ~150 steps per stage. That is ≈60–90 s/step, ≈3–4 A100-h per stage. Stage-1 IF and stage-1 Math are reused across arms. Arms: IF→Math, Math→IF, Joint, +replay. That is ~7 stage-units × 2 seeds ≈ 50 A100-h, plus ~10 A100-h of evals and KL passes, ≈ **60–70 A100-h**. Each stage is one ≤4 h job, so all arms run in parallel.
- **Outcomes.**
  - Order matters + KL predicts → evidence for Cascade's design, and a cheap rule for choosing stage order.
  - No order effect at 1.7B → interference needs scale or long CoT. A valid negative result.
  - KL fails to predict → look at format or length drift instead.
- **Main risk / day-1 kill check.** At 150 steps, IF-RL may not move IFEval beyond noise. Day 1: run 30 IF-RL steps on 1 GPU. If IFEval strict does not rise by ≥3 points with a clear reward trend, switch domain A to Countdown (TinyZero data, an easy rule reward).

### Idea 2 (infra): Where does a small-scale RL step spend its time, and does async/bounded reward fix it without corrupting reward?

- **Question / hypothesis.** H: on one A100 with code tests, reward verification is ≥25% of step time under the legacy sequential manager. verl's async Reward Loop recovers most of it. Aggressive timeouts raise throughput but flip ≥X% of rewards. The hypothesis is falsified if reward stays below 10% of step time.
- **Closest work and gap.** Cascade's async reward (1,172→416 s at large scale), verl RFC #4318, TRL async rewards (#3426). Gap: no published breakdown at single-GPU scale, and no measure of how timeout policy changes reward correctness. verl #8656 shows the correctness side is real.
- **Measured / baseline.** Per-phase time (generate / reward / old-logprob / update), GPU idle %, tokens/s, and reward disagreement against a slow, hardened reference checker. Baseline: legacy RewardManager. Swept variables: worker count, timeout, and a hardened `__eq__`-safe comparison.
- **Compute.** Qwen2.5-1.5B-Instruct (or Qwen3-0.6B if 1.5B OOMs), ~12 configs × 30 steps on 1×A100 40GB ≈ **25–35 A100-h**. On one GPU, reward stalls show up directly as GPU idle time.
- **Outcomes.** A large reward share → a clean infra result with a Pareto curve of throughput against reward error. A small share → generation dominates at this scale. Pivot the second investigation to rollout length capping and its effect on entropy (#2738).
- **Risk / day-1 check.** Profile 10 steps with verl's timing metrics on code data. If reward is below 10% of step time, drop this idea.

### Idea 3 (zero-training analysis): what changes between the released Cascade stages?

- **Question / hypothesis.** H: each RL stage's weight delta is sparse and low-rank. Deltas of stages that interfere (RLHF hurt IFEval: 70.8→50.1, per brief) overlap more, by cosine or by shared touched parameters, than deltas of stages that do not interfere (IFRL→MathRL).
- **Closest work and gap.** Cascade reports per-stage scores but not where updates land (verify). The paper angle should check the "RL updates small subnetworks" line of work. Gap: no delta analysis on an official **domain-staged** checkpoint chain.
- **Measured / baseline.** Per-layer delta norm, sparsity, effective rank, and pairwise overlap across SFT→RLHF→IFRL→MathRL→CodeRL. Re-evaluate all 5 checkpoints on IFEval, a MATH500 subset and a small code set. Baseline: the overlap between random deltas of matched norm. Extension: merging or rolling back one stage's delta (task arithmetic) to test causality.
- **Compute.** Inference only, so it fits 1×A100 40GB: 8B bf16 weights ≈ 16.4 GB, which leaves ~15 GB for the vLLM KV cache. Cap thinking evals at 8K tokens. Compute deltas layer by layer in the eval job. Total ≈ **15–25 A100-h**.
- **Outcomes.** Overlap predicts interference → a mechanistic explanation of why the order works. No relation → interference is not visible in weight space. Point to activation-space or KL measures, which is Idea 1's tool.
- **Risk / day-1 check.** Download the SFT and IFRL checkpoints and confirm they load with the same tokenizer and shapes. Confirm that IFEval reproduces the reported RLHF/IFRL numbers within about 2 points.

Ideas 1 and 3 combine well: Idea 3 is cheap, needs no training, and gives the motivation. Idea 1 is the controlled test. Total ≈ 80–95 A100-h, which leaves ~60–100 A100-h of reserve inside the planned 150–200.

## Caveats

- ROLL shows 0 stars via the API (unverified). `agentica-project/rllm` is a stale mirror of `rllm-org/rllm`. `Ivis4ml/Cascade-RL` is unrelated code.
- The A100-h numbers in the ideas are my estimates. The day-1 checks replace them.
