# Independent Review: Project3 Plan v2 (`main` at `f5f43d8`)

**Reviewer:** Antigravity (Gemini 4 Hydrogen, XHigh)  
**Date:** 2026-12-11  
**Reviewed artifacts:** `docs/plan/PLAN.md` and `docs/plan/CHANGELOG.md` at `main` commit `f5f43d8`  
**Comparison basis:** v1 review (`8e74703`, `docs/reviews/plan-v1-review.md`), `docs/research/*.md`, `p0-access-env:docs/compute-ledger.md`, and `project3.pdf`.

---

## 1. Phase Verdicts

| Phase | Verdict | Summary Rationale |
|---|---|---|
| **E0 / G0** (Env, `sacct`, dedup, MATH filter, verifier audit, `k=1`/`k=8` 40 GB smoke) | **GO** | Safe diagnostic gating; generates the empirical `B-hat`, throughput, VRAM/sleep, and `sacct` numbers required before committing real compute. Add `G0`'s ~3–5 A100-h to §4 and verify `scale_rewards="group"` + step-0 `dapo` loss scaling across `k=1` and `k=8` during smoke. |
| **8B Baseline (`B0`) & Paired Pilot (`S1` + `P1` / `G1`)** | **REVISE** *(targeted fixes before `P1`; `B0` greedy check is **GO**)* | `B0` can run immediately once §3 (`k3` KL) vs. §4 (`greedy IFEval` only) is reconciled and `T=0.6 avg@8` vs. greedy discrepancy is checked. `P1` must be fixed before launch: `50` steps is not divisible by `k=8`, `G1` lacks a Stage-2 `MATH-500` minimum-gain gate, and the `RM-RL <= 2B` fallback lacks a named RM, dataset, and matched-gain metric. |
| **Later Sweeps (`I1`, `I2`, `R`, `E`)** | **REVISE** *(hold until `G0` + `G1` and v2.1 fixes land)* | `N=150` and `10`/`20`-step cadences are not divisible by `k=8`, discarding wave rollouts and evaluating `k=8` mid-wave; `H2` dropped the goodness-of-fit floor (`R^2 >= 0.6`) and leaves the run-level gain summary unspecified while `log2(k)` extrapolates under leave-one-$k$-out; `R` has an unstated step/rollout stopping rule contradicting its `8–10 A100-h` budget; `I2` omits `use_bias_correction_kl` and seed-pairing IDs. |

---

## 2. Resolution of v1 Change Requests (`8e74703` CR1–CR6)

| v1 Request | What `f5f43d8` Applied | Remaining / Newly Introduced Gaps |
|---|---|---|
| **CR1** (TRL `k`, stopping rule, LR, defaults) | Switched primary `k` to ScaleRL `PPO-off-policy-k` (`num_iterations=1, steps_per_generation=k*grad_accum`), pinned `k=1` parity, separated repetition into `R`, set `loss_type="dapo"`, constant LR + 10-step warmup, `top_p=1.0`, `vllm_importance_sampling_correction=True`, fixed `N` steps. | **`N=150` not divisible by `k=8`** (discards 25% of wave 19); `scale_rewards` and `num_items_in_batch` scaling across `steps_per_generation` unpinned; **`R`'s budget/step rule contradicts Line 35**; `PPO-off-policy-k` tests lag, not 1-GPU rollout FLOP savings. |
| **CR2** (`I2` LoRA merge, reverse KL, seeds) | Mandated merging/unloading `S1` LoRA into standalone `pi_stage1`, added 8-sample `ref_logps` startup assertion, upgraded `I2` to `k=8, beta=0.05, 2 seeds`, framed `I2` via `2607.04364`. | Startup assertion needs a **BF16 tolerance** (not exact float equality); `use_bias_correction_kl` (`True` vs `False`) unspecified; `I2` (2 seeds) vs `I1` (3 seeds) pairing unspecified. |
| **CR3** (`P1` from `S1`, `k=1` control, fallback) | Sequenced `S1` (`>= +5` IFEval) before `P1`; added `k=1` alongside `k=8` (2 seeds each); replaced `Code+IF` with sandbox-free `RM-RL <= 2B` fallback. | **`P1 = 50` steps not divisible by `k=8`**; `G1` checks IFEval drop without checking whether Stage 2 moved `MATH-500` yet; `RM-RL` fallback names no model, dataset, or non-math Stage-2 gain metric. |
| **CR4** (Eval cadence `E`, `H1`/`H2` stats) | Core evals every 20 steps, full panel at endpoints (`E` = `20–25 A100-h`); `H1` paired by seed + 541-prompt bootstrap + 3-pt threshold; `H2` run-level/mixed-effects with 1-df `log2(k)` and leave-one-$k$-out RMSE. | **Eval cadence `20` and ckpt `10` misalign with `k=8`**; **`H2` lost its `R^2 >= 0.6` floor** (noise trivially passes `<= 10%` RMSE drop); `H2` run-level gain level unspecified & `log2(k)` extrapolates at `k=8`; `n=3` paired $t$-test (`df=2`) is low-power (`t_0.975,2 = 4.303`). |
| **CR5** (Unbiased KL estimator & caching) | `M=4` cached `pi_stage1` rollouts at `T=1.0, top_p=1.0` on 256 held-out Stage-2 prompts; chunked exact per-token forward KL for 1.7B, per-token `k3` for 8B `B0`. | **§3 (Line 42) specifies 8B `k3` KL for `B0`, but §4 (Line 51) omits KL** and budgets only `2–3 A100-h` for greedy IFEval; `top_k=-1` should also be fixed during `KL` rollout sampling. |
| **CR6** (`G0`, `MATH` filter, dedup, `B0`, `I3` cut) | Added `sacct`, `vllm_enable_sleep_mode=True`, micro-batch `2–4`, chunked/Liger log-probs, `MATH` `(0,1)` filter (`>=3,000`), test dedup, `200`-prompt val split, `MathRL` in `B0`, cut `I3`, added §8 report checklist. | **`G0` compute (~3–5 A100-h) missing from §4 table**; `B0` uses greedy whereas `paper.md` noted `avg@8, T=0.6` (risks false mismatch); `MATH` 7,500 base split vs `200` val + `256` KL holdouts need explicit accounting. |

---

## 3. Focused Technical & Rubric Assessment

### 3.1 Disjoint Lag `k` vs. Repeated-Example `R` vs. Original Reuse Question
- **Does disjoint `PPO-off-policy-k` answer the staleness question?** Yes—and far more cleanly than v1. Under `num_iterations=1, steps_per_generation=k*grad_accum`, each completion is trained on **once** with policy lag $0 \dots k-1$ steps relative to $\pi_{\text{gen}}$ (`old_per_token_logps`), matching the 1-pass staleness regime of `ScaleRL` (`2510.13786`), `M2PO` (`2510.01161`), `PACE` (`2609.36830`), and `2607.01083` while keeping total prompts, completions, and optimizer steps equal across $k$.
- **Does it answer the original *rollout reuse* / single-GPU *throughput* question?** **Only partially.**
  1. In `PPO-off-policy-k`, **every `k` generates the exact same total number of tokens ($N \hat{B} \times 8$ completions)**. On one colocated GPU, `k=8` does *not* amortize rollout FLOPs (the dominant runtime cost); it only reduces vLLM `sleep/wake` and weight-sync transitions (whereas multi-node `PipelineRL` overlaps async generation across trainers). Thus, **systems throughput wins measured on 1 colocated GPU under `PPO-off-policy-k` will appear small** and reflect sync amortization, not reduced generation compute.
  2. True rollout reuse (generating $1/k$ as many completions per update, matching $\mu$-GRPO `2605.17570`) now lives solely in **optional `R` ("cut first")**. If `R` is dropped, the project studies *policy staleness* (rename §1/abstract language cleanly so reviewers aren't confused—the v2 title already updated to *"rollout staleness"*, which is accurate, though Line 11 still blends both).

### 3.2 Batch, Sample Budgets, and TRL `GRPOTrainer` Mechanics
- **Confirmed divisibility flaw (`N = 150`, `P1 = 50`, cadences `10` / `20`):** Under `steps_per_generation = 8 * gradient_accumulation_steps`, each `k=8` generation call produces **8 optimizer steps** of rollouts.
  - `N = 150` (`18 * 8 + 6`) triggers a 19th wave of 8 steps and **discards 2 optimizer steps (25% of the wave)**; `P1 = 50` (`6 * 8 + 2`) **discards 75% of wave 7**! That wastes GPU time and breaks equal prompt/completion counts across $k$.
  - Checkpoint cadence `10` and eval cadence `20` evaluate `k=8` **mid-wave** (steps 10, 20, 30, 60, 100, 140) and complicate Slurm resume of TRL's `_buffered_inputs`. Align `P1 = 48`, `N = 144` or `160` (multiple of `8`), and checkpoint/eval cadences to **`16` or `24` steps**.
- **Confirmed contradiction in `R` (`Line 56`):** Under Line 35 (`fixed N optimizer steps = 150`), `R` (`num_iterations=8`) runs only `~19` generation waves—**$1/8$ as many unique prompts/completions** as `I1`, taking ~2–3 A100-h (not `8–10 A100-h`) and confounding sample repetition with $8\times$ prompt starvation. Conversely, matching `I1`'s `N` generation batches requires `8N` optimizer steps (~15–20h for 2 seeds). Explicitly state whether `R` matches **$N$ optimizer steps** (clean per-update reuse comparison, 2–3h total) or **$N$ generation batches**.
- **TRL `GRPOTrainer` internals requiring verification at `G0`:**
  - Confirm `scale_rewards="group"` (TRL default; `"batch"` would normalize std over $k\times$ more prompts at `k=8`).
  - Confirm `loss_type="dapo"` (`inputs["num_items_in_batch"]`) normalizes per **optimizer step** (`gradient_accumulation_steps`) rather than summing tokens across all `steps_per_generation` (`k * grad_accum`)—check via identical step-0 loss/grad-norm on a frozen batch at `k=1` vs `k=8`.
  - Note that TRL's `_prepare_inputs` runs `shuffle_sequence_dict(generation_batch)` over the entire `k * B-hat * 8` wave before `split_tensor_dict`, so `k=8` mixes completions across all 8 mini-batches after group advantages are computed. Thus "paired by seed (shared data order)" matches prompt sets over **8-step blocks**, not individual micro-steps.

### 3.3 Policy Identities After Merging `S1` (`pi_stage1`)
- **Confirmed improvement:** Merging and unloading `S1` LoRA into a standalone `pi_stage1` checkpoint cleanly resolves the `disable_adapter()` bug where TRL's `beta > 0` would otherwise regularize back toward `Qwen3-1.7B` instead of `pi_stage1`.
- **Remaining spec gaps:**
  1. **Assertion tolerance (Line 31):** *"reference log-probs equal `pi_stage1`'s on 8 fixed samples"* should specify **PyTorch eval-mode forward pass on fixed token IDs with BF16 tolerance** (e.g., max $|\Delta \log p| < 10^{-3}$), not bit-exact equality or vLLM-vs-PyTorch comparison, plus an explicit check that Stage-2 LoRA starts at zero delta (`B=0`) and vLLM weights sync cleanly from `pi_stage1`.
  2. **`I2` `use_bias_correction_kl` & seed pairing (Line 55):** TRL's `use_bias_correction_kl` (default `True` in recent TRL) multiplies `per_token_kl` by the importance ratio $\exp(\log \pi_\theta - \log \pi_{\text{old}})$, which differs from `1` at `k=8`. Pin `use_bias_correction_kl` explicitly, and state which 2 of `I1`'s 3 seeds (`s=1,2`) pair with `I2`.

### 3.4 Held-Out Data, Filtering, and Decontamination
- **Strengths:** Adding test-set dedup against `IFEval` (541), `IFBench` (300), and `MATH-500` (500), filtering `MATH train` to pass rate $\in (0, 1)$ on 4 samples (`>= 3,000` prompts), and reserving `200` validation prompts per domain cleanly addresses train/val/test leakage and zero-variance GRPO groups.
- **Confirmed accounting check:** Ensure `MATH` starts strictly from the **7,500 official `MATH` train split** (never `12,000` test-contaminated mixes), and hold out **both** the `200` validation prompts **and** the `256` Stage-2 KL prompts *before* Stage-2 training (`>= 3,000 - 456 = 2,544` train prompts). At `B-hat = 32` × `160` steps = `5,120` prompt-steps (~1.5–2 epochs over train), prompt reuse across epochs is identical across `k`. Also verify `256` held-out Stage-1 KL prompts are likewise excluded from `S1` training.

### 3.5 Power and Uncertainty with Three Seeds (`H1`, `H2`, `P1`, `I2`)
- **Confirmed statistical reality (`H1`):** With $n=3$ paired Stage-2 seeds (`df = 2`), a two-sided paired $t$-test at $\alpha = 0.05$ has critical value **$t_{0.975, 2} = 4.303$**, requiring mean difference $> 2.48\,s_{\text{diff}}$ to reject `H0`! Because `S1` also runs once (`Line 52`), Stage-2 variance is conditioned on a single Stage-1 checkpoint. **Fix:** Report **all three layers transparently**—within-seed 541-prompt bootstrap 95% CIs (high power: SE $\approx 1.7$ pts per seed, ~1.0 pt pooled), paired differences across the 3 matched seeds, and effect size vs. the 3-point threshold—rather than relying solely on a `df=2` $p$-value.
- **Note on `P1` -> `I1` reuse:** `P1` runs `k=1` and `k=8` for 2 seeds (48–50 steps). Continuing those exact 2 seeds (or matching `P1` seeds `s=1,2` into `I1`) avoids re-running 200 steps (~6 A100-h saved) if `N` and eval cadences align!

### 3.6 KL Direction and Out-of-`k` Prediction (`H2` and `I2`)
- **`H2` confirmed flaws (Line 16):**
  1. **Missing goodness-of-fit floor:** v2 removed `R^2 >= 0.6`. As written, *"adding `log2(k)` ... does not reduce leave-one-k-out RMSE by > 10%"* passes even if `KL` predicts retention with **$R^2 = 0.05$** (pure noise)! Restore an explicit explanatory-power floor (e.g., run-level $R^2 \ge 0.6$ and leave-one-$k$-out RMSE beating the constant-mean baseline by $\ge 20\%$, or out-of-$k$ $R^2 > 0.5$).
  2. **Unspecified run-level target across `G`:** Line 45 defines 5 gain levels in `G`, while Line 16 tests 1 number per run (`n=12`). Specify whether `H2`'s run-level target is retention loss at $g_{\max}$ or mean retention loss across the 5 `G` levels.
  3. **Out-of-`k` extrapolation with `log2(k)`:** In leave-one-$k$-out CV on $k \in \{1,2,4,8\}$, holding out `k=8` forces the `KL + log2(k)` regression fitted on $\{1,2,4\}$ to extrapolate `log2(k)` to `3.0` (and collinearity between `KL` and `log2(k)` on 9 points can swing slope estimates). Compare `KL`-only vs `KL + log2(k)` with **ridge/exact leave-one-run-out** alongside **leave-one-$k$-out**, and report both!
- **KL direction (`I2` vs `H2`):** Properly framed via `2607.04364` (`H2` uses forward $\mathrm{KL}(\pi_{\text{stage1}} \parallel \pi)$ on held-out Stage-2 and Stage-1 prompts; `I2` tests current-task reverse KL $\beta=0.05$ on Stage-2 math rollouts). Note: `M=4` KL sampling (`Line 42`) should also explicitly set `top_k=-1, min_p=0.0` so vocabulary support is untruncated.
- **`B0` KL inconsistency:** Line 42 specifies per-token `k3` KL for `8B B0`, while Line 51 `B0` budgets only `2–3 A100-h` for greedy IFEval. Clarify `B0` is greedy IFEval only (move 8B `k3` KL strictly to the `G1` forensics fallback, or rebudget `B0` to `~6–8 A100-h`).

### 3.7 Pilot Thresholds (`S1`, `P1` / `G1`) and Fallback
- **Confirmed flaws in `G1` (Line 65):**
  1. **Missing Stage-2 math gain check in `G1`:** Passing `P1` at step 48 (`50`) solely on `IFEval` loss ($\ge 3$ pts) ignores whether Stage 2 actually learned math (`MATH-500`) in 48 steps. If `k=8` loses 3 IFEval points while gaining 0% math (collapse/noise), that is not matched-gain forgetting; require `MATH-500` gain $\ge 3$ points (or positive reward slope) in at least one arm alongside the 3-point IFEval threshold.
  2. **Unspecified `RM-RL` fallback (`<= 2B`):** Name the exact fallback reward model (e.g., `Skywork/Skywork-Reward-V2-Qwen3-0.6B`, 1.2 GB BF16—far safer on 40 GB VRAM than a 1.7B RM alongside a 1.7B actor + vLLM!), the RLHF prompt dataset (e.g., `Nemotron-Cascade-RL-RLHF` subset), and the Stage-2 gain metric for matched-gain analysis (held-out validation RM score, since `MATH-500` does not apply to RLHF).
- **Check needing GPU evidence (`S1 >= 5` IFEval headroom):** Verify `Qwen3-1.7B` non-thinking's baseline `IFEval` score at `G0`; literature/benchmarks place `Qwen3-1.7B` non-thinking around ~71–83% strict prompt accuracy—if it starts near ~80%+, confirm `S1` can gain $\ge 5$ points cleanly without collapsing `MATH-500`.

### 3.8 GPU Feasibility (`1× A100 40GB`, `~95–115 A100-h`, 10 Days)
- **Budget check:** Rebudgeting `E` to `20–25 A100-h` (core evals every 20 steps, full panel at endpoints) and `I1` to `45–55 A100-h` fixes v1's largest overrun—**except** `G0` (~3–5 A100-h for 7,500×4 `MATH` pass-rate filtering + `k=1`/`k=8` smoke runs) is omitted from §4, bringing the true total to **`~97–126 A100-h` (or `~89–116` without `R`)**.
- **Checks needing GPU evidence at `G0`:**
  1. **`sacct` balance & Slurm concurrency:** `p0-access-env:docs/compute-ledger.md` noted on Dec 11 that `cs_gy_6923-2026fa` remaining balance was still unqueried and Burst required OOD. Confirm remaining hours and max concurrent `c12m85-a100-1` jobs per user (12 `I1` runs over Dec 14–17 require $\ge 2$–3 concurrent jobs or ~18h/day throughput).
  2. **40 GB `vllm_enable_sleep_mode=True` stability on `k=8` waves:** At `B-hat = 32`–`64`, `k=8` generates `2,048`–`4,096` completions in one continuous `vllm.generate()` wave (~10–20 min) followed by `old_per_token_logps` (and `ref_per_token_logps` in `I2`). Verify zero CUDA fragmentation/OOM across multiple `sleep/wake` waves and verify CPU RAM holds the wave buffers cleanly.
  3. **Setting `B-hat` and `N`:** To keep `I1` at `3.75–4.6h/run` (`45–55h` total), `B-hat` will likely need to be `~32` prompts/step (`256` completions/step) rather than `64`.
  4. **`B0` decoding match:** Confirm whether greedy non-thinking reproduces `70.8 / 50.1 / 90.4 / 92.1` within ±2 points; if not, test NVIDIA's `T=0.6, top_p=0.95` (`avg@4`/`avg@8`) before flagging a bug, and pre-stage the four 8B checkpoints (`~65.6 GB`) via CPU/scratch before starting GPU jobs.

### 3.9 Rubric Fit (`project3.pdf`)
All rubric criteria map cleanly once the fixes above are applied: baseline (`B0` + `I1 k=1`), independent extension (`I1 k>1` + `H2` KL curve + `I2`), $\ge 2$ controlled investigations (`I1` staleness sweep + `I2` KL mitigation with 2 seeds), failure analysis (per-type IFEval loss, length/entropy shifts, collapsed runs, paired qualitative examples), train/val/test separation, and §8 report requirements. Ensure `B0` or `I2` is **not** both reduced to zero controlled arms if cuts are invoked (`I2` at 1 seed is acceptable only as a late cut; keep $\ge 2$ seeds if possible).

---

## 4. Confirmed Flaws vs. Checks Needing GPU Evidence

| Category | Confirmed Flaws (Fix in Plan Text Before Running) | Checks Needing GPU / Cluster Evidence (`G0` / `B0` / `G1`) |
|---|---|---|
| **TRL `k` & Cadence** | `N=150`, `P1=50`, and cadences `10`/`20` are not divisible by `k=8` (discards partial waves & misaligns evals); `R`'s stopping rule contradicts Line 35 & `8–10h` estimate; `PPO-off-policy-k` doesn't save 1-GPU rollout tokens. | Verify `scale_rewards="group"`, step-0 `loss_type="dapo"` (`num_items_in_batch`) equality between `k=1` and `k=8`, and `sleep_mode` fragmentation across `k=8` waves (`2,048–4,096` completions). |
| **Stats & `H1`/`H2`** | `H2` lost its `R^2 >= 0.6` floor, leaves the run-level `G` metric undefined, and extrapolates `log2(k)` when holding out `k=8`; `n=3` paired $t$-test (`df=2`) has high critical threshold ($4.303$). | Measure actual stage-2 seed variance (`s_diff`), `G` overlap width, and whether `k=8` collapses before reaching `k=1`'s math gain. |
| **Stage 1, Pilot & `I2`** | `G1` lacks a `MATH-500` gain gate; `RM-RL` fallback lacks named model ID, prompts, and gain metric; `I2` omits `use_bias_correction_kl` and `S1` merge assertion BF16 tolerance. | Measure `Qwen3-1.7B` baseline IFEval ceiling (`S1 >= +5` feasible?), `MATH train` survival count after `(0,1)` filter (`>= 3,000`?), whether `Math-RL` from `pi_stage1` drops IFEval at step 48, and 40 GB fit with `RM <= 2B`. |
| **Budget & `B0`** | `G0` (~3–5 A100-h) missing from §4 totals; §3 Line 42 (`k3` KL on 8B `B0`) contradicts §4 Line 51 (`greedy IFEval` only). | Confirm `cs_gy_6923-2026fa` remaining balance via `sacct`, Burst concurrent job cap, actual sec/step at `B-hat = 32` vs `64`, chunked KL timing, and whether `B0` greedy matches `70.8/50.1/90.4/92.1`. |

---

## 5. Summary of v2 Assumptions & Stage Gates

- **Core assumptions:** (1) `Qwen3-1.7B` non-thinking LoRA r=64 with `vllm_enable_sleep_mode=True` fits 40 GB A100 across `k=8` waves; (2) `S1` gains $\ge 5$ IFEval points on `RLVR-IFeval` and `MATH train` yields $\ge 3,000$ `(0,1)` pass-rate prompts; (3) `Math-RL` from `pi_stage1` causes $\ge 3$ points IFEval drop in `P1` (else `RM-RL <= 2B` fallback); (4) `PPO-off-policy-k` isolates staleness without token-FLOP reduction while `R` tests sample reuse; (5) `cs_gy_6923-2026fa` has $\ge 125$ A100-h remaining with $\ge 2$–3 concurrent job slots.
- **Stage gates:**
  - **G0 (`12/12`):** 40 GB fit + `k=1,8` step times/throughput, 50-sample verifier audit, `>= 3,000` filtered `MATH` prompts, dedup complete, `sacct` confirmed -> sets `B-hat` and `N`.
  - **G1 (`12/13–14`):** `S1` gains $\ge 5$ IFEval -> merge `pi_stage1` -> `P1` (`k=1, 8` × 2 seeds) shows $\ge 3$ IFEval drop (+ math gain) -> else switch Stage 2 to `RM-RL <= 2B` -> else by `12/15` pivot to `H0` + `B0` forensics.
  - **G2 (`12/17`):** `I1` complete -> run analysis (`H1`/`H2`, `I2`).
  - **G3 (`12/20`):** Clean-checkout rerun of one main result + report draft complete (`12/22` submit).

---

## 6. Smallest Actionable Fixes (Ranked)

1. **Align all step/cadence integers to multiples of `k_max = 8` (`PLAN.md` §2, §3, §4):** Set `P1 = 48` steps, `N = 144` or `160` steps, checkpoint/eval cadence = `16` (or `24`) steps, and note that `P1` `k=1, k=8` seeds 1–2 can resume into `I1` (saving ~6 A100-h).
2. **Restore `H2` explanatory-power floor and specify `G` target (`PLAN.md` §1, §3):** Require run-level $R^2 \ge 0.6$ (and beating constant-mean RMSE) alongside `<= 10%` RMSE drop from adding 1-df `log2(k)`, specify `H2`'s run-level target (e.g., mean retention across `G` or at `g_max`), and report both leave-one-run-out and leave-one-$k$-out CV.
3. **Add `MATH-500` gain check to `G1` and specify the `RM-RL` fallback (`PLAN.md` §5 `G1`):** Require `MATH-500` gain $\ge 3$ points (or positive reward trend) alongside the 3-point IFEval drop in `P1`; name `Skywork/Skywork-Reward-V2-Qwen3-0.6B` (1.2 GB BF16), the RLHF prompt split, and held-out RM score for matched gain.
4. **Fix `R` stopping rule, `I2` flags, and `S1` merge assertion (`PLAN.md` §2, §4):** Specify `R` runs `N` optimizer steps (`1/8` rollouts, ~2–3 A100-h) or `8N` steps; pin `scale_rewards="group"` and `use_bias_correction_kl=True`; add BF16 tolerance ($< 10^{-3}$) to the `pi_stage1` assertion and name `s=1,2` pairing for `I2`.
5. **Reconcile `B0` KL & `G0` budget (`PLAN.md` §3, §4):** Add `G0` (`3–5 A100-h`) to §4; remove 8B `k3` KL from Line 42 unless `G1` triggers forensics fallback (and note `T=0.6` check if `B0` greedy deviates $> 2$ pts from `70.8/50.1/90.4/92.1`). Subtract `256` KL + `200` val prompts from the `7,500`-prompt `MATH` base before Stage-2 training.
