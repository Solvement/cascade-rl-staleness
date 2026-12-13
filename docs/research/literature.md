# Nemotron-Cascade: literature angle (2026-12-11)

Scope: Dec 2025 - Dec 2026, plus the 2025 papers these build on. One source per claim. "est." = my estimate, sized for one A100 40GB per job, 150-200 A100-h.

## 0. What the paper itself does and does not show

- Order: SFT, then RLHF -> IF-RL -> Math RL -> Code RL -> SWE RL, "from more general domains towards more specialized ones". GRPO, strict on-policy, one gradient update per batch, KL term removed, token-level loss. Math RL: batch 128, 8 rollouts, LR 2-2.5e-6, entropy and KL coefficients 0, about 100-200 steps per stage. ([2512.13607](https://arxiv.org/html/2512.13607))
- The IFEval drop is real: 8B unified SFT 70.8 -> RLHF 50.1 -> IF-RL 90.4 (Table 4 deltas). Later stages move earlier scores by about 1-3 points (IF-RL: AIME25 8B-Thinking 75.1 -> 72.3; Code RL: unified IFEval -1.4). ([2512.13607](https://arxiv.org/html/2512.13607))
- **No cascade-vs-mixed ablation exists in the paper.** The reason given for cascading is engineering: response length and verification latency differ across domains. Order ablations exist only inside the cascade (RLHF before IF-RL; reverse order is "much worse"). ([2512.13607](https://arxiv.org/abs/2512.13607))
- No explicit forgetting analysis. No KL-to-previous-stage measurement. Smallest policy is 8B. ([2512.13607](https://arxiv.org/html/2512.13607))
- Released: SFT, RLHF, IFRL, MathRL, CodeRL checkpoints of the 8B unified model; final = after SWE RL. ([HF repo](https://huggingface.co/nvidia/Nemotron-Cascade-8B-Intermediate-ckpts))
- Cascade 2 (30B-A3B MoE) changes the order (IF-RL -> multi-domain RL -> MOPD -> RLHF -> long-context RL -> Code RL -> SWE RL). It now mixes domains in one stage ("we do not observe performance degradation ... when training on the blended domains") and adds multi-domain on-policy distillation (MOPD) to "recover benchmark regressions". MOPD teachers are earlier checkpoints of the same run (Math teacher = the SFT checkpoint). Convergence in 40-50 steps. Efficiency vs GRPO is shown in steps, not GPU-hours. ([2603.19220](https://arxiv.org/html/2603.19220))

So NVIDIA itself moved toward "mix where safe + distill to repair". The central choice (sequential over mixed) was never ablated.

## (a) Multi-domain RL: cascade vs mixed vs curriculum vs merge

**Established**
- Mixed RLVR over math/code/science/IF/agent on Qwen3-4B-Base shows "little inter-task interference"; math, code, science help each other. Mixed RL cost 10,050 GPU-h vs about 15,779 for separate domain RL + merging. Some pairs hurt: Coding+IF drops LCB v5 by 5.7, Math+Agent drops AIME24 by 4.7. ([2602.12566](https://arxiv.org/html/2602.12566), PKU + Samsung Research)
- Order matters and effects are asymmetric: math->science 83%/41% vs science->math 77%/25%; sequential favors math, mixed favors science and logic. ([2602.01365](https://arxiv.org/abs/2602.01365))
- Math-only RL then code-only RL works; math RL alone lifts LCB by +6.8/+5.8 (7B/14B). ([AceReason-Nemotron, 2505.16400](https://arxiv.org/abs/2505.16400), NVIDIA)
- DeepSeek-V3.2 merges reasoning, agent and alignment into one RL stage. ([2512.02556](https://arxiv.org/html/2512.02556))

**Contested**
- Does sequential forget? Cascade says "rarely". A perturbation study (Code -> Math -> QA -> CW) finds forgetting is selective: later stages damage Math (to 57.66); a short Re-Math refresh brings it to 66.04; domain gradients can be near-orthogonal while damage still happens. ([2606.02398](https://arxiv.org/abs/2606.02398))
- Do RL experts merge well? "Sparsity curse": RLVR task vectors are sparse and far apart, so standard merging degrades. ([2606.18521](https://arxiv.org/abs/2606.18521), KDD 2026). Other work says RL's sparse, disjoint updates need RL-specific merging. ([2601.13572](https://arxiv.org/abs/2601.13572))
- Same-point gradient alignment misses "cross-step" interference; log-prob rebound between adjacent checkpoints predicts damage better (Qwen3-30B-A3B). ([2609.06469](https://arxiv.org/abs/2609.06469))
- Mixed batches underperform the best experts; module-level gradient surgery adds +4.3/+4.5 points. ([2602.02301](https://arxiv.org/abs/2602.02301))

**Gap a small run can close.** Mixed vs merged is already measured at 4B with 10k+ GPU-h. A 1.5B re-run adds little. What nobody isolates: *which training knob* makes a cascade stage safe or unsafe for the previous stage.

## (b) Forgetting and interference in RL post-training

**Established**
- RL's Razor: forgetting is predicted by forward KL from the base, measured on the new task, E_{x~new}[KL(pi0||pi)]. R^2 = 0.96 (ParityMNIST), 0.71 (Qwen2.5-3B-Instruct). The key factor is on-policy data, not negative gradients (1-0 REINFORCE tracks GRPO; SimPO tracks SFT). ([2509.04259](https://arxiv.org/html/2509.04259), MIT)
- Same conclusion with Llama and Qwen: on-policy data, not KL regularization or advantage estimation, drives RL's lower forgetting; "approximately on-policy" data keeps much of the benefit. ([2510.18874](https://arxiv.org/abs/2510.18874), Princeton)
- RL-tuned math models transfer to other domains; SFT-tuned ones forget; SFT shifts representations more. ([2507.00432](https://arxiv.org/abs/2507.00432), CMU)
- RLVR raises pass@1 but base models win at large pass@k. ([Yue et al. 2504.13837](https://neurips.cc/virtual/2025/oral/119945), NeurIPS 2025 oral, best-paper runner-up per the [NeurIPS slides](https://nips.cc/media/neurips-2025/Slides/119944.pdf))

**Contested**
- How big is forgetting? Suite averages stay flat while the worst held-out benchmark drops up to 67% under plain RL post-training (Qwen3-VL 2B-8B). ([CFA, 2611.39202](https://arxiv.org/abs/2611.39202)) Cascade reports averages and tracked benchmarks only.
- Does prolonged RL expand the boundary? ProRL (NVIDIA, 1.5B) says yes and keeps a KL term with reference resets. ([2505.24864](https://arxiv.org/abs/2505.24864)) This conflicts with Yue et al.

**Gaps**
- RL's Razor: "Off-policy RL algorithms were not studied." ([2509.04259](https://arxiv.org/html/2509.04259)) A targeted search found no paper that measures forgetting as a function of staleness or update reuse. ([M2PO 2510.01161](https://arxiv.org/html/2510.01161v1) studies staleness for stability, not retention.)
- RL's Razor measures forgetting of base-model skills. In a cascade the thing at risk is a skill that the *previous RL stage* built. Whether forward KL from the stage-(n-1) policy predicts that loss is untested.

## (c) GRPO variants: what each fixes

| Variant | Fixes | Source |
|---|---|---|
| DAPO | Clip-Higher (entropy collapse), dynamic sampling (zero-advantage groups), token-level loss (long responses under-weighted), overlong shaping (truncation noise); KL removed | [2503.14476](https://arxiv.org/html/2503.14476v2), ByteDance Seed |
| Dr. GRPO | Optimization bias that inflates length, mostly on wrong answers | [2503.20783](https://arxiv.org/abs/2503.20783), Sea AI |
| GSPO | Token-level ratios; uses sequence-likelihood ratio; stabilizes MoE RL | [2507.18071](https://arxiv.org/abs/2507.18071), Qwen |
| Entropy mechanism | R = -a e^H + b; entropy change driven by covariance of prob and advantage; Clip-Cov / KL-Cov | [2505.22617](https://arxiv.org/abs/2505.22617) |
| ScaleRL | PipelineRL and PPO-off-policy reach similar asymptote, PipelineRL more efficient; GSPO and CISPO beat DAPO on asymptote; FP32 logits 0.52 -> 0.61; off-policy k=8 best; no KL | [2510.13786](https://arxiv.org/html/2510.13786v1), Meta, ICLR 2026 oral |
| TIS | vLLM vs FSDP logprob mismatch makes "on-policy" RL off-policy; truncated importance sampling repairs it | [NeurIPS 2025](https://neurips.cc/virtual/2025/loc/san-diego/124259) |

**Established**: KL-free GRPO is standard for reasoning RL (DAPO, ScaleRL, Cascade). Entropy collapse is real and tied to the clip/advantage mechanics.

**Contested**: strict on-policy vs off-policy. AceReason/Cascade credit "the stabilizing effect of on-policy parameter updates" ([2505.16400](https://arxiv.org/abs/2505.16400)). ScaleRL finds off-policy with k up to 8 costs no asymptote and saves compute ([2510.13786](https://arxiv.org/html/2510.13786v1)). Both judge only the trained domain.

**Key observation**: with one gradient step per batch (Cascade), the importance ratio is 1, so clipping, Clip-Higher, GSPO and CISPO are all inert; the objective is REINFORCE with group baselines ([2512.13607](https://arxiv.org/html/2512.13607)). The GRPO-variant debate only matters once you reuse rollouts. That makes "how off-policy" the real dial, and it is an infra dial (async rollout, PipelineRL, mini-batch reuse).

## (d) On-policy distillation (OPD) as an alternative to RL stages

**Established**
- Thinking Machines: per-token reverse KL on student samples, discount 0. Qwen3-8B-Base reaches 70% AIME24 in about 150 steps from a 60% SFT start; 9-30x cheaper than RL by FLOPs. Qwen3 report figures (as cited there): off-policy distill 55.0 -> +RL 67.6 (17,920 GPU-h) vs +OPD 74.4 (1,800 GPU-h). ([TM blog](https://www.thinkingmachines.ai/blog/on-policy-distillation/))
- Same blog, continual learning: mid-training Qwen3-8B on internal docs cut IFEval 85 -> 79 (70/30 mix); OPD with the *earlier model as teacher* on Tulu3 prompts restored 83 with QA 36 -> 41. ([TM blog](https://www.thinkingmachines.ai/blog/on-policy-distillation/))
- Cascade 2 MOPD repairs RL regressions with earlier checkpoints as teachers; ArenaHard Hard Prompt 81.7 (RLHF 100 steps) vs 85.5 (MOPD 52 steps). ([2603.19220](https://arxiv.org/html/2603.19220))
- Replay toward the previous-stage student closes most of the gap to joint MOPD in sequential distillation (1.5B, five domains). No RL stages, no merging baseline. ([2611.02746](https://arxiv.org/abs/2611.02746))
- LoRA matches full fine-tuning for policy-gradient RL even at rank 1; LoRA LR about 10x full LR. ([TM LoRA blog](https://thinkingmachines.ai/blog/lora/)) This is what makes 1.5B RL cheap on one GPU.

**Contested**: Is OPD cheaper per GPU-hour, not per step? Cascade 2 reports steps only; TM says "comparing compute costs across methods is nontrivial". Does OPD repair beat zero-training repair (weight interpolation, sparse rollback in [2606.02398](https://arxiv.org/abs/2606.02398))? Nobody compares them.

**Gap**: head-to-head repair after an RL stage at matched GPU-hours: OPD-to-earlier-self vs replay RL vs weight interpolation.

## Ideas

### Idea 1 (best): the retention cost of rollout reuse in a cascade

- **Question.** Cascade pays for strict on-policy updates. ScaleRL shows off-policy reuse is free *on the trained domain*. Is it free for the *previous* stage's skill?
- **Hypothesis H1 (falsifiable).** In a two-stage cascade, raising the number of gradient steps per rollout batch k (1, 2, 4, 8) increases forgetting of the stage-1 skill at *matched stage-2 gain*, and RL's Razor forward KL from the stage-1 policy, measured on stage-2 prompts, explains it with one curve across all k. H0: at matched gain, forgetting does not depend on k (then async/off-policy infra is free for retention, and strict on-policy is wasted throughput).
- **Closest work and gap.** RL's Razor: KL predicts forgetting, but on-policy only and base-skill only. Retaining by Doing: "approximately on-policy" helps, no staleness dial. ScaleRL: k up to 8 costs no asymptote, but measures only the trained domain. Gap: k vs retention of an RL-built skill, plus the throughput side of the same trade-off.
- **Measured.** Stage-2 gain (math accuracy), stage-1 retention (IFEval-style strict accuracy) and a panel of 4-5 held-out benchmarks reporting both mean and worst drop (per CFA). Forward KL(pi_stage1 || pi) on stage-2 prompts. Entropy, length. GPU-hours and tokens/s. Noise floor: vLLM-vs-FSDP logprob mismatch at k=1.
- **Baseline.** (i) Reproduce one row of the paper: IFEval on released 8B SFT / RLHF / IFRL checkpoints (70.8 / 50.1 / 90.4) in non-thinking mode, plus KL between them. (ii) k=1 strict on-policy cascade at 1.5B = Cascade recipe in small.
- **Controlled investigations.** 1: k in {1,2,4,8}, verl `ppo_mini_batch_size = train_batch/k`. 2: KL penalty to the stage-1 policy (beta 0, 0.01, 0.05) at k=1 and k=8: is KL control a cheaper fix than strict on-policy? 3 (optional): at k=8, PPO-clip vs Clip-Higher vs GSPO: do the variants differ in retention once they are no longer inert?
- **Setup (est., one A100 40GB per job per `_compute-update.md`).** Qwen2.5-1.5B-Instruct or Qwen3-1.7B non-thinking, max 2K tokens, verl GRPO with colocated vLLM, KL-free, batch 128 x 8, gradient checkpointing; if full-parameter OOMs at 40GB, LoRA rank 32-64 (TM: LoRA matches full RL). Checkpoint every 10 steps (20-min idle shutdown). Stage pair picked on day 1. Stage 1 once (~5 h). Stage 2: 4 k x 3 seeds x ~4 h = 48; KL arm 8 runs = 32; evals ~10. **Total ~95 A100-h**; with Idea 2 baseline (~30) about 125, leaving 25-75 reserve inside the 150-200 plan.
- **Outcomes.** Positive H1: async RL needs a retention budget; one KL curve gives a cheap early-warning metric for stage boundaries. H0: reuse is free for retention at this scale; Cascade's strict on-policy is a cost, not a safety feature. KL does not collapse k onto one curve: RL's Razor breaks for off-policy updates (its own stated limit). All three are reportable.
- **Main risk.** At 1.5B, stage 2 causes no measurable forgetting even at k=8. **Day-1 check:** 30 steps of stage 2 at k=8 on both orders; kill or switch pair if the stage-1 drop is below 2x seed std. Fallback pair with known conflict: Coding+IF ([2602.12566](https://arxiv.org/html/2602.12566)).
- **Decision: KEEP.** Reason: the gap is verified (RL's Razor names it; search found no staleness-vs-forgetting paper); the dial is an infra dial; three controlled investigations fit the budget; every outcome teaches something.

### Idea 2: is cascade forgetting shallow? Audit of the released 8B checkpoints

- **Question.** Are the drops in Table 4 (IFEval after RLHF, AIME25 after IF-RL) loss of capability or a shift in the sampling distribution?
- **Hypothesis.** Stage-induced drops appear at pass@1 but mostly vanish at pass@16, and track entropy/length change. This would explain why 40-50 MOPD steps ([2603.19220](https://arxiv.org/html/2603.19220)) or a short refresh ([2606.02398](https://arxiv.org/abs/2606.02398)) repair them.
- **Closest.** Yue et al. (pass@k across RL); 2606.02398 (selective damage, fast refresh); RL's Razor (KL). Gap: nobody has done the pass@k + KL audit on a real production cascade with released stage checkpoints.
- **Measured.** pass@1/pass@16 on IFEval, AIME25, an LCB subset for 6 checkpoints; KL between consecutive checkpoints on each domain's prompts; entropy, length. Baseline: the paper's own per-stage table.
- **Compute (est.).** 8B bf16 (16GB) in vLLM on one A100 40GB leaves ~20GB KV cache, so long AIME traces run at low concurrency: ~25-40 A100-h for all 6 checkpoints; IFEval-only slice ~3 h.
- **Outcomes.** Shallow: stage boundaries need little repair; argues for cheap OPD. Deep: cascades lose real capability; argues for mixing.
- **Risk.** Only 5 transitions, so the KL-forgetting link is descriptive, not statistical. Day-1 check: reproduce IFEval 70.8 / 50.1 within 2 points; if not, the eval setup is wrong.
- **Decision: CHANGE**, fold into Idea 1 as the quantitative baseline and motivation. Reason: cheap and grounded in the award paper, but no training extension alone, and n=5 is too small for the rubric's controlled investigations.

### Idea 3: repair after a stage, per GPU-hour

- **Question.** After stage 2 erodes stage 1, which repair gives the best retention vs new-gain Pareto per GPU-hour: OPD to the stage-1 checkpoint (Cascade 2 / TM style), mixed replay RL, weight interpolation theta = a*theta1 + (1-a)*theta2 (zero training), or two-teacher MOPD?
- **Hypothesis.** OPD-to-earlier-self recovers >= 80% of the lost stage-1 score in <= 50 steps and beats replay RL per GPU-hour; interpolation is within 2 points of OPD at zero training cost.
- **Closest.** Cascade 2 MOPD (steps, not GPU-h; no interpolation baseline); 2611.02746 (distillation-only stages, no RL, no merging); 2606.02398 (refresh vs rollback, no OPD). Gap: the four-way comparison after an RL stage at matched compute.
- **Compute (est.).** Reuses Idea 1's two stages; 4 repairs x 3 seeds x ~2-3 GPU-h + a-sweep ≈ 40 GPU-h at 1.5B.
- **Outcomes.** Interpolation wins: repair needs no training; RL updates are near-linear in this regime. OPD wins: Cascade 2's design is justified on cost. Replay wins: OPD's step efficiency does not survive the teacher-forward cost at small scale.
- **Risk.** OPD implementation time (custom per-token advantage in verl, or TRL's GKD trainer; check its beta semantics on day 1). Same day-1 forgetting check as Idea 1.
- **Decision: KEEP as runner-up / add-on.** Reason: clean gap and big-lab anchors, but more code than Idea 1 and partial overlap with 2611.02746. Interpolation alone is a one-line add-on to Idea 1.

### Idea 4: cascade vs mixed vs merge at 1.5B

- **Question.** Does the cascade beat mixed RL at matched compute on small models?
- **Closest.** 2602.12566 (4B, mixed vs merge, 10k+ GPU-h), 2602.01365 (order and mixed), 2602.02301 (sequential and mixed both interfere).
- **Decision: KILL.** Reason: already measured at larger scale; a 1.5B re-run adds only noise. The infra half (verifier latency) belongs to the verifier-scheduling idea in `synthesis.md`.

## Ranking

1. Idea 1 with Idea 2 as baseline and interpolation from Idea 3 as an add-on.
2. Idea 3.
3. Idea 2 alone (inference-only fallback).
4. Idea 4 (killed).
