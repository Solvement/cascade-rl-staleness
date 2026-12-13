# Nemotron-Cascade: paper, Cascade 2, released artifacts

2026-12-11.

**Sources.**
- [C1] arXiv 2512.13607v2, full PDF including Appendices B–E.
- [C2] arXiv 2603.19220v2, full PDF.
- [HF] Hugging Face API file trees and model/dataset cards, read 2026-12-11.
- Related work: arXiv abstracts only.

**Compute basis.** Each job gets ONE A100 40GB. The total budget is about 288 A100-h, and we plan for 150–200 (_compute-update.md).

## 1. Facts that matter

**Recipe [C1 §4.1.2].**
- GRPO, strictly on-policy: one gradient step per batch, so the importance-sampling ratio is 1.
- No KL term and no entropy term.
- Token-level loss.
- Framework: verl.

**Hyperparameters, 8B unified [C1 App. D].** All stages use AdamW with β = (0.9, 0.95).

| Stage | Max response | Batch × rollouts | LR | Temp | Steps |
|---|---|---|---|---|---|
| RLHF (half thinking / half non-thinking) | 12K, no overlong filter | 256×8 | 2e-6 | 0.6 | 800 |
| IF-RL (non-thinking) | 8K | 256×8 | 2e-6 | 0.6 | 2300+800 |
| Math RL | 24K→32K→40K | 128×8 | 2e-6 | 1/1/0.8 | 190/240/70 |
| Code RL | 44K→48K | 128×8 | 4e-6 | 1.0→0.8 | 90 |
| SWE RL | 16K→24K in, 16K out | 128×16 | 2.5e-6 | 1 | 30+30 |

- The 14B model differs in two stages:
  - Math RL: 28K→40K, temperature 1.2/1.1, 220 steps.
  - Code RL: 56K, 64 steps.
- [C1] text and tables disagree on RLHF/IF-RL batch (128 vs 256), IF-RL steps (2000/1000 vs 2300/800), Math set size (18K vs 14K; [HF] 14,476), and 14B Code-RL length (44–48K vs 56K).
- **The stages have very different lengths.**
  - IF-RL is 68% of all 8B RL steps (3,100 of 4,550).
  - Code RL is 90 steps and SWE RL is 60 steps.
  - So "later stages rarely degrade earlier ones" is confounded with "later stages are short".

**Per-stage results, 8B unified [C1 Tables 2, 4–8].** These match [HF]. IFEval is measured in non-thinking mode. Every other benchmark is measured in thinking mode.

| | SFT | RLHF | IF-RL | Math | Code | SWE=final |
|---|---|---|---|---|---|---|
| ArenaHard | 70.0 | 90.1 | 88.0 | 87.0 | 87.8 | 87.9 |
| IFEval strict-prompt | 70.8 | **50.1** | **90.4** | 92.1 | 90.7 | 90.2 |
| IFBench | 21.2 | 24.5 | 40.5 | 40.4 | 38.1 | 40.8 |
| AIME25 | 72.8 | 75.0 | 75.2 | 81.9 | 80.5 | 80.1 |
| LCB v6 | 56.7 | 67.2 | 66.7 | 67.4 | 71.5 | 71.1 |
| SWE-V | 26.1 | 28.2 | 28.3 | 30.6 | 31.6 | 37.2 |
| MMLU-Pro | 74.4 | 77.8 | 74.5 | 75.0 | 75.3 | 75.7 |

- The IFEval drop also hits thinking-only models: 8B 66.3 → 45.5, 14B 69.8 → 56.2.
- **ArenaHard never recovers after IF-RL.** The authors admit this [C1 §4.4.3]. 8B-Thinking scores 89.9 → 86.3 → 84.0 → 85.4 → 85.8.
- **No statistical controls.**
  - No error bars, no seeds, one run per stage.
  - Changes of 1–2 points are dismissed as "evaluation variance and checkpoint selection" without a test [C1 §4.5.3].

**Ablations with numbers.**
- **RLHF with a 72B vs a 7B reward model.** The 72B RM gives about +3 AIME25. Code changes by less than 1 point. The 7B RM hacks response length [C1 §6.2].
- **Stability tricks with the 7B RM [C1 Table 10].** Adding KL, then sequence-level loss, then tanh shaping:
  - Stable steps: 350 → 550 → 950.
  - ArenaHard: 46.63 → 48.71 → 50.78.
- **Stability tricks with the 72B RM [C1 Table 11].** The plain recipe is better:
  - ArenaHard: 91.04 plain vs 90.03 with tricks.
  - AIME25: 75.03 vs 73.80.
- **Math prompts inside RLHF** cost −2 AIME25 [C1 §4.3.1].
- **Async reward** cuts Code-RL verification per batch from 1172.4 s to 416.2 s [C1 §4.6.2].
- **IF-RL compresses reasoning.** It uses about 20% fewer LCB reasoning tokens for −0.5 accuracy [C1 §5.3].
- **SWE reward function [C1 Table 12].** avg@4 with top-4 localization:
  - Initial model: 38.8.
  - Lexical: 41.2. Lexical with shaping: 41.6.
  - Semantic: 42.3. Semantic with shaping: 42.1.

**Ablations reported in words only.** [C1 §4.4.2, §4.5.2, §5.2] give no numbers for these:
- Reversing RLHF and IF-RL was "much worse".
- Math RL directly after RLHF was "very similar".
- An early order with Math and Code first was worse.
- A naive IF verifier hurt ArenaHard.
- In Code RL, temperature 1.0 beat 0.6 and 0.8 but was unstable.

**Why cascade instead of joint RL [C1 §4.1.1].** The paper gives four arguments:
1. On-policy sampling keeps old behaviours alive.
2. RL fits reward, not token targets.
3. Rewards across domains agree.
4. Stages go from general to specialized, with minimal prompt overlap.

It also gives infrastructure reasons: heterogeneous lengths and verifier latencies, and per-domain hyperparameters [C1 §1].

**These claims are not tested.**
- [C1] never trains a joint-RL baseline on the same data.
- [C2 §4.4] says "well-designed Cascade RL substantially reduces catastrophic forgetting compared with vanilla sequential RL in an arbitrary order", with no table.

**The paper's two explanations for the IFEval drop are both untested [C1 §4.3.3]:**
- (a) Semantic overlap between RLHF prompts and IFEval.
- (b) The RM rewards qualities that conflict with strict constraints.

**Cascade 2 (30B-A3B MoE, Nemo-RL) [C2 §4].**
- **New order:** IF-RL → multi-domain RL → MOPD → RLHF → long-context RL → Code RL → SWE RL. C2 says the ordering "is not a universal constant".
- **IF-RL moves first.** It now runs in thinking mode with no RM. Stated reason: IF-RL hurts ArenaHard, while their GenRM-based RLHF barely hurts IF.
- **RLHF becomes thinking-only, with KL 0.03.** In C1 the KL term was 0. C2 reports that mixing both modes degraded IF and "cannot be fully recovered".
- **Rule for joint training:** two domains are trained together only if there is no degradation and their response length and verifier cost are similar. The joint mix is 55% MCQA, 30% tool calls, 15% structured output, for 70 steps.
- **Long-context RL mixed with other domains hurt unrelated benchmarks** (anecdote, no table).
- **MOPD** distils from intermediate checkpoints (reverse-KL token advantage; the math teacher is the SFT checkpoint). AIME25 92.0 in 30 steps vs GRPO 91.0 in 25; ArenaHard v2 hard 85.5 in 52 steps vs RLHF 80.7 in 160. So the cascade does drift, and C2 adds a repair stage.
- **C2 releases no per-stage tables and no intermediate checkpoints.**

**Released artifacts [HF].**
- **Data.** CC-BY-4.0: SFT Stage-1/2, SFT-SWE, RL-Math, RL-RLHF, RL-SWE (31.3 GB), RM-Training. ODC-BY: RL-Instruction-Following, Cascade-2-RL-data.
- **Models** (NVIDIA Open Model License): Cascade-8B, 8B-Thinking, 14B-Thinking, and `Nemotron-Cascade-8B-Intermediate-ckpts` = SFT, RLHF, IFRL, MathRL, CodeRL (16.4 GB BF16 each). Stage-end only: no within-stage, 14B, or 8B-Thinking intermediates.
- **Reward model.** `Qwen2.5-CascadeRL-RM-72B`, 142.9 GB in BF16.
- **Not released:** Cascade-1 Code-RL data; official training code (only a 3-star third-party repo).
- **Prior work.** No arXiv abstract analyses these intermediate checkpoints.

**Throughput limits on one A100 40GB.**
- 8B weights 16.4 GB leave about 18 GB KV cache ≈ 120K tokens (≈147 KB/token): only about 4 concurrent 32K sequences. Cap thinking evals at 16K. Assume 1–1.5K output tok/s; day 1 measures it.
- **The 72B RM does not fit, even at 4-bit** (about 40 GB of weights).

## 2. Ideas

### Idea 1: Anatomy of the IFEval collapse and recovery (inference) → KEEP, best

**Question.** Why does RLHF drop IFEval 70.8 → 50.1, and why does IF-RL restore it to 90.4? Test explanation (b): RM–verifier conflict.

**H1.**
- Draw 8 SFT samples per IFEval prompt.
- Picking the RM-argmax sample gives at least 5 points lower prompt-strict compliance than picking at random. The bootstrap CI must exclude 0.
- The conflict sits in at most 5 of the 25 instruction types (predicted: length and format types).
- H1 is false if RM-argmax compliance ≥ random compliance.

**H2.**
- The types that collapse at RLHF are the same types that recover at IF-RL.
- Response-length shift explains the failures on length-constrained types.

**Closest works and gap.**
- [C1 §4.3.3] states the conflict but does not measure it.
- [C2 §4.2] changes the design (IF-RL first, GenRM, thinking-only RLHF) but does not say which cause it fixed.
- Pyatkin et al. 2507.02833: RLVR improves precise instruction following, and models overfit to IFEval constraints. It does not measure how an RM ranks responses that satisfy vs violate constraints.
- RL's Razor 2509.04259 and Retaining-by-Doing 2510.18874: RL forgets less than SFT because of KL-minimal, on-policy updates. Both study task RL. Neither studies forgetting caused by an RM.
- **Gap:** no one has measured the conflict with the actual RM and the actual checkpoints of a pipeline.

**Measurements.**
- **Baseline.** Reproduce IFEval avg@8 (non-thinking, temperature 0.6) for all 6 checkpoints. Target: within ±2 points of the paper.
- **Investigation 1: selection pressure.**
  - Score the SFT samples under four selection rules: random, RM-argmax, verifier, and the paper's combined reward [C1 §4.4.2].
  - Report compliance and RM score per instruction type.
  - Best-of-N stands in for the direction RL pushes the policy.
- **Investigation 2: length and mode.**
  - Track per-type response length across the 6 checkpoints.
  - Run thinking-mode IFEval on all 6 checkpoints. The paper reports only one value, 85.3, at IF-RL.
- **Failure analysis.**
  - Per-type tables.
  - Hand-annotated examples where the RM prefers a constraint-violating response.

**RM on 40 GB.** Scoring is prefill-only, so layer-streamed inference works:
- Load one layer at a time.
- Push the whole batch of about 10–20K responses through that layer.
- Each full pass reads 143 GB from disk.

**Compute.**
- IFEval generation: about 3 A100-h non-thinking and about 10 A100-h thinking (16K cap).
- RM scoring: about 10–20 A100-h. Most of this time is I/O.
- Core total: about 25–35 A100-h.

**Outcomes.**
- *Positive:* the "forgetting" is a reward conflict, and IF-RL is a reward-design repair. This would explain C2's reordering.
- *Negative:* the RM does not prefer violators. Then the cause is length compression or mode mixing, which matches C2's switch to thinking-only RLHF.

**Main risks and day-1 checks.**
- **Risk 1: streamed or quantized RM scoring is wrong.**
  - Check: score 200 pairs from `Nemotron-Cascade-RM-Training` and require ≥85% pairwise accuracy.
  - Also time one layer-streamed pass. If it takes more than 3 h per pass, restrict scoring to the 3–5 suspect instruction types.
- **Risk 2: the IFEval drop does not reproduce.**
  - Check: evaluate the SFT and RLHF checkpoints.
  - If the 20-point drop is absent (chat template or `/no_think` flag problem), kill the idea.

### Idea 2: Item-level forgetting forensics across 5 transitions (inference + CPU) → CHANGE

**Change.** Benchmark-level KL vs delta gives about 40 points, mostly 1–2-point deltas without CIs. Go item-level instead: sample from π_old per domain, score under π_new (prefill only), and predict which items flip from correct to wrong.

**Hypothesis.** The KL predictor reaches AUROC ≥ 0.65 and beats response-length change as a predictor. It is false if AUROC ≈ 0.5.

**Second investigation (CPU).**
- Compute principal angles between stage deltas, matrix by matrix.
- Compute cos(Δ_RLHF, Δ_IF): does IF-RL undo RLHF?
- Transplant deltas, e.g. SFT + Δ_IF, and evaluate (task arithmetic, 2212.04089).
- Do not report sparsity. The checkpoints are BF16, and "The Path Not Taken" (2511.08567) shows that BF16 precision hides micro-updates.

**Closest works and gap.**
- RL's Razor: KL on the new task predicts forgetting. Shown only for single stages.
- Mukherjee et al. 2505.11711: RL updates sparse but full-rank subnetworks.
- The Path Not Taken: RL updates move off the principal directions.
- **Gap:** none of these use a real multi-stage pipeline with labelled checkpoints and documented regressions. Here we have IFEval −20.7 at RLHF, ArenaHard −2.1 at IF-RL that never recovers, and AIME25 −1.4 at Code RL.

**Compute.** Thinking evals at 16K (AIME 60×8, LCB 100×4, GPQA 198×4) about 24 A100-h, plus 8 A100-h of KL prefill: about 30–35 A100-h. Shares IFEval generations with Idea 1.

**Outcomes.** Positive: a cheap early-warning monitor for stage design. Negative: RL's Razor does not explain forgetting in a cascade.

**Risk.** Too few items flip. Day-1 check: if fewer than about 50 items flip per transition, restrict the analysis to the IFEval transitions.

**Decision.** This becomes Idea 1's second controlled investigation.

### Idea 3: Cascade vs joint vs reversed at small scale (retraining) → CHANGE

**Target.** This is the paper's central untested claim. Order effects are reported in words only, and stage length is confounded with forgetting.

**Hypothesis.**
- At matched total rollouts, a cascade A→B keeps domain A within 1 point of joint training.
- The cascade beats the reversed order by at least 2 points.
- Forgetting of A grows with the number of B steps. If it does, low forgetting is an artefact of short stages. If it stays flat, the paper's claim holds.

**Closest works and gap.**
- Omni-Thinker 2507.14783: ordering by backward transfer beats joint training by 6.2%.
- Li et al. 2507.17512: multi-domain GRPO on Qwen2.5-7B.
- C2's rule for joint training.
- **Gap:** no strict on-policy, no-KL comparison of cascade vs joint with a sweep over stage length. No comparison pairs an RM domain with a verifier domain.

**Change.**
- Drop the math + IF pair. Math RL raised IFEval (90.4 → 92.1), so it is unlikely to interfere.
- Run RLHF (small open RM) + IF-RL on Qwen3-0.6B/1.7B: full-parameter GRPO on one A100 40GB, responses ≤1K tokens, released prompts.
- Arms: RLHF→IF, IF→RLHF, joint 50/50 (2 seeds each), plus second-stage length 50/200/400 steps.

**Compute.**
- About 6–8 A100-h per run, about 60–80 A100-h in total.
- Runs execute in parallel jobs.
- Combined with Idea 1, the total is about 100–120 A100-h, which leaves a reserve.

**Risk.** At 1.7B with a weak RM, the two stages may not interfere at all. Day-1 check: a 30-step RLHF pilot must move IFEval by at least 3 points, or kill this idea.

**Outcomes.**
- *Positive:* the first controlled evidence for or against the paper's core claim.
- *Negative:* small models show no interference. This is still reportable, but it is the weakest link to the 8B results.

### Idea 4: Heterogeneity tax of joint on-policy batches → CHANGE into a side measurement

**Hypothesis.**
- In synchronous on-policy RL, a joint batch of math + code + IF takes at least 1.5× the token-weighted mean of the per-domain step times. The cause is straggler responses at maximum length and slow verifiers.
- Async verification closes less than half of that gap.

**Method.**
- Measure per-domain length distributions from the released checkpoints.
- Measure verifier latency on CPU.
- Build a discrete-event simulator and validate it against one 0.5B verl run.

**Closest works.**
- AReaL 2505.24298: fully asynchronous RL.
- C1: async reward cut verification from 1172 s to 416 s.
- C2: 427.2 s per 2,048 code executions on 384 cores.

**Decision.** Demote: no Cascade-1 Code-RL data, the result is close to max-vs-mean arithmetic, and 0.5B cannot reproduce 40K-token tails. Keep it only as step-time logging inside Idea 3. It has the best fit with infrastructure, but adds little as a standalone study.

## 3. Recommendation

Run Idea 1, with Idea 2's item-level KL analysis as its second controlled investigation.

- **Scope:** inference only, on released artifacts.
- **Compute:** about 55–70 A100-h on 1×A100 40GB jobs.
- **Baseline:** the paper's per-stage IFEval numbers, which are reproducible.
- **Novelty:** it tests a stated cause that neither paper measures.
- **Both outcomes teach something.**

Add Idea 3, as changed, as a causal retraining arm if day-1 checks pass. That brings the total to about 130–150 A100-h.
