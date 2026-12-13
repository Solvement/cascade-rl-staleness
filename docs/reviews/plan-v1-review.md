# Independent Review: Project3 Plan v1 (`docs/plan/PLAN.md`)

**Reviewer:** Antigravity (Gemini 4 Hydrogen, XHigh)  
**Date:** 2026-12-11  
**Reviewed artifact:** `docs/plan/PLAN.md` (commit `62931e9` on `main`)  
**Context checked:** `docs/research/*.md`, `neurips-read:docs/research/cascade-codex.md`, `p0-access-env:docs/compute-ledger.md`, `p0-access-env:docs/env.md`, and the course brief (`project3.pdf`).

---

## Verdict: **REVISE**

The research question—whether off-policy rollout reuse ($k > 1$) erodes retention of an earlier RL-built skill at matched Stage-2 gain, and whether RL's Razor forward KL from $\pi_{\text{stage1}}$ collapses all $k$ onto one curve—is **original, falsifiable, and well-matched to the course rubric**. However, the current `v1` plan has critical design and accounting bugs that will invalidate comparisons or exhaust the 10-day / ~100–115 A100-h budget if executed as written: (1) TRL `num_iterations` vs. ScaleRL $k$ conflation plus missing stopping-rule, LR-schedule, and TRL importance-sampling controls; (2) a silent LoRA `disable_adapter()` reference-policy bug in `I2`; (3) an underpowered `P1`/`G1` pilot run from the raw Instruct model rather than `S1` (against `Nemotron-Cascade`'s own finding that Math-RL *raised* IFEval `90.4 -> 92.1`) paired with an unbuilt `Code + IF` sandbox fallback; (4) severe underestimation of checkpoint evaluation (`E`) and `k=8` compute; and (5) trajectory autocorrelation and small-$n$ overfitting traps in `H1`/`H2`.

Hold launching `P1`/`I1`/`I2` until `PLAN.md` v2 resolves the ranked change requests below (`E0` cluster/account verification and `B0` greedy inference can proceed in parallel).

---

## 1. Research Question & Literature Gap Check

**Assessment:** **The gap is real and not yet answered**, though `PLAN.md` misses key 2026 papers—one of which matches its exact `num_iterations` mechanism and another of which directly undermines `I2`.

### Spot-check of cited gap claims
- **ScaleRL (`arXiv:2510.13786`, *The Art of Scaling Reinforcement Learning Compute for LLMs*):** Claim holds on the trained domain, **with a critical mechanism mismatch**. ScaleRL evaluates `PPO-off-policy-k` (generating $B = k\hat{B}$ prompts and taking $k$ *disjoint* mini-batch updates, 1 pass per rollout) and `PipelineRL-k` (streaming async generation with lag $\le k$, 1 pass per rollout), finding $k=8$ matches asymptote while boosting throughput. Neither reuses the same completion $k$ times (`num_iterations = k`), and neither measures retention of prior-stage skills.
- **RL's Razor (`arXiv:2509.04259`, Shenfeld et al.):** Claim holds. Shows $\mathbb{E}_{x \sim \tau}[\mathrm{KL}(\pi_0 \parallel \pi)]$ predicts catastrophic forgetting across single-stage on-policy tasks (including `Qwen2.5-3B-Instruct`), and explicitly leaves off-policy RL and cascaded RL-built skills unstudied.
- **M2PO (`arXiv:2510.01161`, *Prosperity before Collapse*):** Claim holds. Bounds the second moment of importance weights to prevent training collapse up to $\ge 256$ stale updates across 1.7B–32B and 8 reasoning benchmarks; evaluates stability/accuracy on reasoning tasks, not forgetting of earlier skills.
- **PACE (`arXiv:2609.36830`, *Where Does Staleness Accumulate?*):** Claim holds. Decomposes generation staleness vs. waiting staleness for async RL and evaluates accuracy/GPU-hours on math and multi-turn tool reasoning; does not measure retention of prior skills.
- **`arXiv:2607.01083` (*Scaling Laws for Collapse in Asynchronous GRPO*, Song et al.):** Claim holds. Derives stability-boundary ($S\eta$) and collapse-time ($\eta^{-1}$) scaling laws for async GRPO; studies training collapse, not prior-skill retention.

### Newer / omitted 2025–2026 works that affect framing and design
1. **$\mu$-GRPO (`arXiv:2605.17570`, May 2026, *How Off-Policy Can GRPO Be?*):** Directly studies multi-update reuse $\mu$ of a single rollout generation phase—**the exact mechanism implemented by TRL `num_iterations = k`**—identifying the clipping dilemma and negative-advantage suffix collapse on math reasoning (~2× speedup). Like M2PO/PACE, it does **not** test forgetting of earlier skills. Cite this alongside ScaleRL instead of conflating multi-epoch reuse with ScaleRL's 1-pass staleness lag.
2. **RL Forgets! Towards Continual Policy Optimization (`arXiv:2607.04364`, Jul 2026, Luo et al.):** Challenges RL's Razor in continual multi-stage RL (`MRCL` benchmark), showing standard RL **does** forget due to **objective mismatch** (KL penalties are evaluated on *current-task* data rather than *prior-task* distributions). It does not vary rollout reuse $k$, **but directly predicts that `I2` (TRL's current-task reverse KL) is suboptimal for preserving Stage-1 behavior**.
3. **Retaining by Doing (`arXiv:2510.18874`, ICML 2026, Chen et al.):** Already summarized in `docs/research/literature.md` but omitted from `PLAN.md`. Shows on-policy data drives retention and that **"approximately on-policy"** data (e.g., refreshed per epoch) keeps much of the benefit over SFT, without sweeping $k \in \{1,2,4,8\}$ in a cascade or testing the single-KL-curve hypothesis (`H2`).
4. **Multi-domain RL interference (`2606.02398`, `2609.06469`, `2611.39202`):** Study sequential degradation and worst-case benchmark drops (`CFA`), not rollout reuse $k$.

---

## 2. Experimental Design Validity

### 2.1 Definition of $k$ and TRL `GRPOTrainer` semantics
1. **Multi-epoch reuse (`num_iterations = k`) vs. 1-pass staleness (`ScaleRL`):**  
   In TRL `GRPOTrainer`, `generation_batch_size = per_device_train_batch_size * num_processes * steps_per_generation` (where `steps_per_generation` defaults to `gradient_accumulation_steps`). With `steps_per_generation == gradient_accumulation_steps`, `num_iterations = k` runs **$k$ full epochs over the exact same completions** (repeating each trajectory $k$ times, matching $\mu$-GRPO), whereas ScaleRL `PPO-off-policy-k` uses $k$ disjoint mini-batches once (`steps_per_generation = k * gradient_accumulation_steps, num_iterations = 1` in TRL). Repeating identical rollouts confounds **staleness** with **sample repetition / trajectory overfitting**.
2. **Unspecified TRL config flags that break `k=1` parity and stability:**
   - `steps_per_generation` must be explicitly pinned to `gradient_accumulation_steps` (otherwise `num_iterations = 1` still executes multiple optimizer updates per generation batch).
   - `vllm_importance_sampling_correction` defaults to `True` in current TRL `GRPOConfig`. Even at `k = 1`, TRL multiplies gradients by a truncated/masked vLLM-vs-PyTorch ratio `old_per_token_logps - sampling_per_token_logps` (which can collapse toward 0 if `top_p < 1`, `top_k > 0`, or `repetition_penalty != 1.0`). You must explicitly lock `top_p=1.0`, `repetition_penalty=1.0`, set `vllm_importance_sampling_correction` deliberately, and log vLLM-vs-PyTorch KL at `k = 1` as a noise floor.
   - `loss_type` (TRL defaults to `"dapo"`, token-level, whereas `"grpo"` normalizes per-sequence and introduces length bias) and `scale_rewards` are unspecified.
   - For optional `I3` (GSPO via `importance_sampling_level="sequence"`), TRL/GSPO uses sequence geometric-mean ratios with `epsilon=3e-4, epsilon_high=4e-4`, **not** `0.2` from line 23 (at `0.2`, sequence-level clipping is virtually inert).

### 2.2 Matched-gain, matched-rollout, and matched-step comparison
- **Stopping rule contradiction:** `PLAN.md` budgets `4 A100-h` per run across all $k \in \{1,2,4,8\}$ (`I1`: 12 runs = `48 A100-h`) and checks `< 100 stage-2 steps` at `G0`. In TRL, `global_step` counts **optimizer updates**, not rollout batches:
  - If you match **optimizer steps** (e.g., 100 steps), `k=8` only draws **12.5 rollout batches** (~800–1,600 prompts), starving Stage 2 of distinct prompts and making "matched rollouts" trivial/short.
  - If you match **rollout batches** (e.g., 100 rollout batches), `k=8` executes **800 optimizer steps**, taking ~2–2.5× longer than `k=1` (violating the flat 4h/run budget) and decaying a cosine/linear LR schedule 8× slower per rollout batch unless **`lr_scheduler_type="constant"`** (with optional short warmup) is used.
- **Overlapping gain domain:** Matched-gain interpolation fails if `k=8` collapses early or plateaus below `k=1`. The plan needs a pre-registered common gain grid `[g_min, g_max]` across all non-collapsed arms and an explicit rule for plateaued/collapsed runs.

### 2.3 KL estimator (`RL's Razor` forward KL)
- Line 34 (`Monte Carlo over responses sampled from pi_stage1, summed over tokens, averaged over responses`) omits:
  1. **Sampling temperature:** Must be `temperature=1.0, top_p=1.0, top_k=-1` (no truncation). Sampling at `T=0.6` estimates a sharpened cross-entropy difference, not $\mathrm{KL}(\pi_{\text{stage1}} \parallel \pi)$.
  2. **Estimator variance:** Raw trajectory `k1` ($\sum_t (\log \pi_1 - \log \pi)$) can go negative on individual samples and suffers high variance over 2,048-token sequences. At 1.7B (`~3.4 GB` BF16), exact Rao-Blackwellized per-token KL $\sum_t \sum_{v} \pi_1(v|x,y_{<t}) \log \frac{\pi_1(v|x,y_{<t})}{\pi(v|x,y_{<t})}$ is strictly $\ge 0$, removes token-sampling variance completely, and is fast via chunked vocab softmax (for 8B `B0`, use per-token Schulman `k3` on $y \sim \pi_1$, which is unbiased and strictly $\ge 0$).
  3. **Caching:** Sample `M` trajectories from $\pi_{\text{stage1}}$ (and cache their logprobs/token-dists) **once**, reducing all checkpoint KL measurements to prefill-only forward passes.

### 2.4 Confounds
1. **Silent `I2` LoRA `disable_adapter()` bug:** In TRL `GRPOTrainer`, when `is_peft_model(model)` and `beta > 0`, `self.ref_model` is set to `None` and reference logprobs are computed via `model.disable_adapter()`. If `S1` trains a LoRA adapter and Stage 2 continues training LoRA without first **merging and unloading** the `S1` LoRA into a standalone checkpoint, `I2` will silently penalize drift from the **pre-S1 instruct model**, not `pi_stage1`! Moreover, sharing the exact Stage-1 LoRA subspace across Stage 2 can mechanically amplify weight interference compared to full fine-tuning or merged-then-fresh LoRA.
2. **Mismatched baseline (`B0`) vs. training pair (`IF-RL -> Math-RL`):** `B0` reproduces `SFT -> RLHF -> IFRL` (where **RLHF** caused the `70.8 -> 50.1` IFEval drop), whereas `S1 -> I1` skips RLHF and trains `IF-RL -> Math-RL`—the exact pair where `Nemotron-Cascade` 8B **gained** `+1.7` on IFEval (`90.4 -> 92.1`, as `docs/research/paper.md` line 217 already warned). Meanwhile, `P1` runs Math-RL from the **raw Instruct model** instead of `S1`, missing any fragility specific to the newly learned `S1` RL skill.
3. **Train/test decontamination & difficulty fit:** `MATH-500` is drawn from the MATH test set, and `DeepScaleR` (~40k competition math prompts) is much harder than `MATH train`—under 1.7B **non-thinking** at 2,048 tokens, competition problems risk zero-variance (all-zero reward) groups, killing GRPO gradients. Both `RLVR-IFeval` and the math training split must be exact/near-duplicate deduplicated against `IFEval` (541), `IFBench` (300), and `MATH-500` (500).

### 2.5 Seeds and statistical power (`H1`, `H2`, `P1`, `I2`)
- **`H1` (`n=3` seeds per `k`):** With $n=3$ per group (`df = 4`), a two-sided $t$-test at $\alpha=0.05$ needs $|\Delta| > 2.776 \sqrt{2/3}\,s \approx 2.27\,s_{\text{pooled}}$. "`> 2 seed std`" is ambiguous (which `k`'s std? pooled? SE?) and slightly below $p<0.05$ two-sided. Also, all 12 runs share one `S1` checkpoint; pairing the 3 Stage-2 random seeds across `k` gives a cleaner paired test of Stage-2 `k` variance, while `I2` currently has **only 1 seed per cell** (zero error bar on Investigation 2).
- **`P1` (`n=2` at `k=8` only):** Estimating `2x seed std` from $n=2$ runs (`df = 1`) is statistically unstable, and lacking a `k=1` pilot arm cannot distinguish whether any drop comes from $k=8$ vs. math training itself.
- **`H2` (`R^2 >= 0.6` and `Delta R^2 <= 0.05`):** Two statistical traps:
  1. **Autocorrelation / pseudoreplication:** Pooling every 10-step checkpoint across 12 runs (~120+ correlated points) treats within-run time-series points as i.i.d., artificially inflating $R^2$ and invalidating $\Delta R^2$.
  2. **Small-$n$ overfitting if tested cross-sectionally:** At the run level ($n = 12$ across 4 values of $k$), adding $k$ as a 3-dummy categorical factor consumes 3 of 10 remaining df and raises $R^2$ by ~$3(1-R^2)/10 \approx 0.09 > 0.05$ from noise alone! Pre-register a 1-df term ($\log k$) and evaluate `H2` via **run-level / matched-gain cross-validation** (e.g., leave-one-$k$-out RMSE) or a **mixed-effects model with run random intercepts/slopes**.

---

## 3. Feasibility (`1× A100 40GB`, `~100–115 A100-h`, `10 days`)

### Riskiest Assumption (Flagged)
**Scientifically riskiest assumption:** That `IF-RL -> Math-RL` on `Qwen3-1.7B` non-thinking will cause a measurable `IFEval` drop across $k$ within ~100 steps—despite `Nemotron-Cascade` 8B showing Math-RL *improved* `IFEval` (`90.4 -> 92.1`)—while the `G1` fallback (`Code + IF` on Dec 13) assumes a multi-language/Python code execution sandbox that **does not exist in the plan or repo**. Building and validating a safe code-execution sandbox in Singularity on Dec 13–14 with 9 days left is a major schedule trap.

**Systematically under-budgeted engineering/compute assumptions:**
1. **Checkpoint evaluations (`E` = `10–15 A100-h`) are ~3–4× too low:** Evaluating `MATH-500` (500) + `IFEval` (541) + `IFBench` (300) + `GSM8K` (1,319) + `MMLU-Redux` (~500) + `KL` (256×2 prompts × $M$ rollouts) **every 10 optimizer steps** across 17–21 runs (~170–300+ checkpoints × ~15–20 min/ckpt on 1.7B) costs **~45–60 A100-h**, not 10–15h.
2. **`I1` (`48 A100-h` = flat 4h/run) ignores `k`-scaling cost:** Under matched rollouts, `k=8` executes $8\times$ PyTorch forward/backward updates per rollout batch (~8–10h vs. ~4h at `k=1`), making `I1` ~65–75 A100-h instead of 48.
3. **40 GB VRAM & missing Burst/TRL verification on `main`:** `PLAN.md` relies on `Project2/hpc/` and `~288 A100-h left`, but `main` (`62931e9`) contains no `scripts/` directory, `e0-rl-stack` has not started, and `p0-access-env:docs/compute-ledger.md` logged on Dec 11 that the actual `cs_gy_6923-2026fa` remaining Slurm balance was still **pending Slurm query** and direct SSH to Burst failed (requiring Burst OOD). On 40 GB A100 with `vllm_mode="colocate"`, a microbatch of 8 × 2,560 tokens over Qwen3's 151,936 vocab creates ~6.2 GB BF16 (~12.4 GB FP32) logit tensors; LoRA + `vllm_enable_sleep_mode=True` + microbatch 2–4 + chunked/Liger logprobs is required (full-parameter RL with colocated vLLM will almost certainly OOM on 40 GB). Also, dataset downloads, deduplication, and heavy CPU parsing must run on CPU jobs so the 20-minute GPU idle shutdown never kills a Slurm GPU allocation.

---

## 4. Rubric Fit (`project3.pdf`)

| Rubric / Deliverable Requirement | Current Mapping in `PLAN.md` | Gap / Risk |
|---|---|---|
| Research question & motivation (2 pts) | §1 (`H1`/`H2`/`H0`) | Strong; fix ScaleRL vs. $\mu$-GRPO distinction & cite `2607.04364` / `2510.18874`. |
| Quantitative baseline + reproduce paper finding | `B0` (8B `SFT->RLHF->IFRL`) + `I1 (k=1)` | `B0` omits `MathRL` (`90.4 -> 92.1`), which is the stage `I1` actually models; `S1` lacks a minimum gain gate before `I1`. |
| Independently motivated extension (3 pts) | `I1` (`k > 1`) + `H2` (KL curve) + `I2` (KL penalty) | `I2` has 1 seed, wrong KL direction/data (`2607.04364`), and LoRA `disable_adapter()` bug. |
| Quantitative comparison & $\ge 2$ controlled investigations (4 pts) | Inv. 1: `I1` ($k$ sweep); Inv. 2: `I2` ($\beta$ sweep); Inv. 3: `I3` (opt.) | If `I2` is cut to 1 seed or dropped, Inv. 2 weakens/vanishes (`H2` is observational). Keep `I2` controlled with $\ge 2$ seeds on `k=8`. |
| Visualizations & failure analysis (3 pts) | §3 & §4 (per-type IFEval loss, length/entropy, collapses) | Missing paired **qualitative example model outputs** (explicitly listed in `project3.pdf` Task 3) and pre-registered matched-gain interpolation rule. |
| Fair comparisons, seeds, train/val/test split | `I1` 3 seeds; matched gain/rollouts/steps | Missing train/val/test decontamination against `MATH-500`/`IFEval`/`IFBench`, validation split for hyperparam tuning, and LR/budget parity across `k`. |
| Codebase, reproducibility, 8-page report (8 pts) | `G3` clean rerun, README, roles | Add explicit report placeholders for **individual member contributions**, **repo URL on p.1**, and **coding LLM/external code acknowledgment**. |

---

## 5. Cuts (If Time or Compute Runs Short)

Keep **two controlled investigations** (`I1` + `I2`) and **clean matched-gain / failure analysis** intact; cut in this exact order:
1. **Drop `I3` (clip variants at `k=8`) immediately** (−8 to 12 A100-h + avoids GSPO/Clip-Higher tuning overhead).
2. **Restrict checkpoint sweeps (`E`) to `MATH-500` + `IFEval` + cached-rollout Stage-2 `KL` every ~20 optimizer steps (6–8 checkpoints/run)**; evaluate `IFBench`, `GSM8K`, `MMLU-Redux`, and Stage-1 `KL` only on `S1` and final/matched-gain endpoints (saves ~30–40 real A100-h relative to evaluating the full 5-benchmark panel every 10 steps).
3. **Slim `I2` from 4 single-seed runs to `k = 8, beta = 0.05` × 2 seeds** (2 new runs ≈ 8–10 A100-h; cuts `I2` cost ~50% while *adding* seed variance for Investigation 2, reusing `k=8, beta=0` from `I1`).
4. **Slim `I1` from `k in {1, 2, 4, 8}` (12 runs) to `k in {1, 4, 8}` × 3 seeds (9 runs)** (saves 25% of `I1` while keeping 3 levels of $k$ for `H2` curve fitting; if desperate by Dec 17, drop `k=4` to 2 seeds).
5. **Trim `B0` to greedy-only `IFEval` on `SFT / RLHF / IFRL / MathRL`** (~2 A100-h, skipping 8B KL passes and multi-sample generation; keeps paper reproduction without starving `I1`/`I2`).
6. **Replace the `Code + IF` `G1` fallback** with either a sandbox-free verifiable pair (e.g., `RLHF` via a small ≤3B open reward model -> `IF-RL`, or `IF-RL -> Countdown` / synthetic rule conflict) or, if time is critical (<5 days left), pivot cleanly to the 8B checkpoint/RM forensics study (`docs/research/paper.md` Idea 1+2).

---

## 6. Numbered Change Requests (Ranked by Importance)

1. **Pin TRL `k` semantics, stopping rule, LR schedule, and TRL defaults (`PLAN.md` §2, §3, §4 `I1`).**  
   Explicitly set `steps_per_generation == gradient_accumulation_steps` (so `k=1` is strictly 1 optimizer step per generation batch), `lr_scheduler_type="constant"` (with brief warmup), `loss_type="dapo"` (token-level, matching Cascade), `top_p=1.0`, and an explicit `vllm_importance_sampling_correction` setting (logging vLLM-vs-PyTorch logprob drift at `k=1`). Pre-register a fixed **rollout-batch budget** across `k` (recalculating `I1` hours from `G0` step timings since `k=8` takes ~2× `k=1` time), or run one `PPO-off-policy-8` control (`steps_per_generation = 8 * grad_accum, num_iterations = 1`) to separate staleness from sample repetition (`mu-GRPO`). *Reason:* Currently `TRL num_iterations = k` confounds staleness, LR decay, step counts, and ScaleRL's 1-pass `k` definition, while `I1`'s flat 4h/run budget assumes zero backward-pass cost.

2. **Fix the `I2` LoRA `disable_adapter()` bug and document the reverse-KL limitation (`PLAN.md` §2, §4 `S1`/`I2`).**  
   Mandate **merging and unloading** `S1`'s LoRA adapter into a standalone `pi_stage1` checkpoint before initializing Stage-2 LoRA (`I1`/`I2`), and add an automated assertion at `I2` startup that `ref_logps` match `pi_stage1` (not `Qwen3-1.7B`). Give `I2`'s primary cell (`k=8, beta=0.05`) at least 2 seeds and explicitly frame `I2` as testing whether *current-task reverse KL* (`beta`) mitigates Stage-1 drift (noting `arXiv:2607.04364`). *Reason:* Unmerged LoRA causes TRL's `disable_adapter()` to silently regularize toward the pre-S1 model instead of `pi_stage1`, invalidating Investigation 2.

3. **Run `P1` (`G1`) from `S1` (not raw Instruct) with a `k=1` control, and replace the unbuilt `Code + IF` fallback (`PLAN.md` §4 `P1`, §5 `G1`).**  
   Sequence `S1` first on `12/13`, run `P1` from `S1` at `k=8` **and** `k=1` (1–2 seeds each, 40–60 rollout batches), and judge the drop against a pre-registered practical threshold (e.g., $\ge 3$ IFEval points + bootstrap CI over 541 prompts) rather than `df=1` `2x seed std`. Replace `Code + IF` in `G1` with a pre-verified, sandbox-free fallback (small ≤3B RM `RLHF -> IF-RL`, or report `H0` + 8B checkpoint forensics if `Math-RL` shows zero forgetting). *Reason:* Cascade 8B showed `Math-RL` *improved* IFEval (`90.4 -> 92.1`), `P1` from raw Instruct misses `S1`-specific forgetting, and building a safe code sandbox mid-week risks missing Dec 22.

4. **Rescope checkpoint evaluation (`E`) and fix `H1`/`H2` statistical protocol (`PLAN.md` §1, §3, §4 `E`).**  
   Evaluate `MATH-500` + `IFEval` + cached-rollout Stage-2 `KL` every ~20 optimizer steps (6–8 points/run) and run the full 5-benchmark panel only at `S1` and endpoints. Pre-register the exact `H1` variance definition (paired Stage-2 seed `t`/bootstrap test across `k=1` vs. `k=8`) and fit `H2` using a 1-df `log(k)` term with run-level / leave-one-$k$-out cross-validation or mixed-effects modeling rather than pooling correlated trajectory checkpoints or adding 3 categorical dummies on $n=12$. *Reason:* Full-panel evals every 10 steps cost ~45–60 A100-h (not 10–15h), and pooling correlated checkpoints invalidates `R^2` / `Delta R^2`.

5. **Specify an unbiased, low-variance KL estimator and pre-cache `pi_stage1` rollouts (`PLAN.md` §3).**  
   Sample $M \ge 4$ responses per prompt from `pi_stage1` at `temperature=1.0, top_p=1.0` **once** and cache them; compute **per-token exact Rao-Blackwellized forward KL** ($\sum_t \sum_v \pi_1 \log(\pi_1/\pi)$) via chunked softmax on 1.7B (and per-token `k3` on 8B `B0`). *Reason:* Unspecified temperature or noisy `k1` sequence differences can go negative or bias `H2`.

6. **Verify `cs_gy_6923-2026fa` remaining hours, `Project2` TRL+vLLM colocate fit, and dataset difficulty/decontamination at `E0`/`G0` (`PLAN.md` §2, §5 `G0`, §8).**  
   Run `sacct`/`sreport` on Burst OOD on day 1 to confirm the ~288h estimate; test 40 GB VRAM with `vllm_enable_sleep_mode=True` and microbatch 2–4; check `MATH train` vs. `DeepScaleR` reward variance (`0 < pass@1 < 1`) under 1.7B non-thinking; deduplicate train sets against `MATH-500`/`IFEval`/`IFBench`; add `MathRL` to `B0` greedy evals; drop `I3` and schedule qualitative paired failure examples + LLM/contribution acknowledgments for the 8-page report. *Reason:* Closes the repo/cluster verification gap before multi-seed spending begins and fulfills every `project3.pdf` rubric item.
