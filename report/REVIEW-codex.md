# Codex cross-review of the cascade draft

**Decision — revise before freezing I1.** 2 CRITICAL · 6 HIGH · 8 MEDIUM · 2 LOW. The primary question is testable. The current equation misstates I2, and the matching procedure can change the target after seeing which runs succeed.

Reviewed `report/main.tex` (T) and `report/OPEN_QUESTIONS.md` (Q) at `fae46c0`. The e0-rl-stack branch advanced to `62fefce` during review with no changes under `cascade/` or `docs/`. Stack paths below use `git show 971b156:<path>` (e0-rl-stack), with Python filenames relative to `cascade/`. Toy means `f6e87cb:docs/toy/README.md`. A and W denote the supplied `plan-v2.2-amendment.md` and `staleness-closest-work.md` respectively, dated 2026-12-12. Line numbers refer to these snapshots. I checked source, recounted the committed CPU traces, and computed power in memory. No new model runs. The reported G0 status is historical (`docs/g0/README.md:3–9`).

## Five fixes to make first

1. Put the ratio-weighted KL inside the same token mean as the policy loss. Identify the custom loss override (C1).
2. Freeze the gain grid and failure rule before I1. Keep a fixed-step comparison if matching fails (C2).
3. Choose one sign for the endpoint contrast and distinguish direction, practical magnitude and equivalence (HIGH-1).
4. Size the endpoint pairs using the SD of differences. Five pairs can still have only 61% power for 2 pp (HIGH-2).
5. Specify the paired slope, balanced prediction cohort and the consequences of dropping an arm (HIGH-3, HIGH-5).

## CRITICAL

### C1 · The printed I2 term has free indices and the stock loss cannot reproduce it

T:67–75,86 and Q:12. `requirements-core.txt:1–6` pins TRL 0.18.1 and Transformers 4.52.4. `train.py:609–645` really passes `loss_type="dapo"`. It is a string accepted by [GRPOConfig](https://github.com/huggingface/trl/blob/v0.18.1/trl/trainer/grpo_config.py#L436-L447). The [stock loss](https://github.com/huggingface/trl/blob/v0.18.1/trl/trainer/grpo_trainer.py#L1371-L1378) implements only grpo, bnpo and dr_grpo and would raise for dapo. [compute_loss](https://github.com/huggingface/trl/blob/v0.18.1/trl/trainer/grpo_trainer.py#L1314-L1324) dispatches to the subclass. The actual objective comes from `train.py:274–284,309–334,386–405` and `train_ops.py:22–35,89–102`.

**Replace Eq. 1** with the following, indexing every returned completion token in one optimizer update. Let c, o, u, f be log probabilities from current trainer, frozen rollout-time trainer, vLLM and merged S1 respectively, at the same sampled prefix.

```text
rho = exp(c-o)     w = min(3, exp(o-u))     d = f-c
L = sum_active[ -w min(rho A, clamp(rho,0.8,1.2) A)
                + beta rho (expm1(d) - d) ] / T_update
```

The KL summand is omitted at β=0. Gradients flow through the unclipped rho in I2. Only the policy term receives w. T_update includes all bG responses, including returned length-capped tokens and tokens with zero advantage, excluding padding and prompts. Each microbatch contributes its sum divided by this **whole-update** count, multiplied by a to cancel [Trainer's division](https://github.com/huggingface/transformers/blob/v4.52.4/src/transformers/trainer.py#L3783-L3791) ([TRL scaling flag](https://github.com/huggingface/trl/blob/v0.18.1/trl/trainer/grpo_trainer.py#L684-L687), `train.py:106–112`). No per-response, microbatch or whole-wave averaging. The four unequal-length trace cases all used 31 tokens and had maximum gradient error ≤3.36×10⁻⁸ against direct evaluation (`docs/trace-dapo.jsonl:1–4`, `tests/test_train.py:332–385`).

Call this **custom DAPO-style token normalization with symmetric PPO clipping**. I2 is a tokenwise reverse-KL surrogate on stale vLLM samples. Even under ideal sampler agreement, rho reweights the conditional action, leaving the prefix distribution stale. T:86 incorrectly says the samples come from the current policy. Avoid claiming an unbiased current-trajectory KL or a built-in 0.18.1 correction.

### C2 · The common gain grid is selected from the outcomes and failures can silently disappear

T:88–92,101,148, Q:9–11, A:23–33. “Over the complete I1 runs” allows conditioning on survivors. If k=8 collapses, its bad trajectory can vanish and the common maximum can rise. Even with complete runs, one noisy maximum changes every pair's five targets. Adding D3 seeds can change existing contrasts. Shared selection induces dependence across seeds and exposes the H2 training grid to held-out k gains. An ordinary paired t interval does not account for it.

**Fix before I1.** Prefer a fixed primary grid chosen independently of I1, e.g. 0.6, 1.2, 1.8, 2.4, 3.0 pp if supported by P1. Freeze the required runs and include step zero. Retain chronological first upward crossings, common interpolation weights, last-crossing sensitivity and no extrapolation. Require every designated run to complete without collapse and reach all levels. Otherwise mark that matched analysis unavailable, tabulate failures, gains and times by arm, and report available step-144 comparisons with denominators. A reduced design must be declared before outcomes. If retaining the v2.1 minimum-of-maxima rule, require all planned runs and G* ≥3, label intervals and CV descriptive on the realized grid, and show fixed-grid sensitivity. Toy:88–96 gives the stricter failure precedent. Matching measures retention at comparable **observed** progress, potentially after different step counts.

## HIGH

### HIGH-1 · D2 reverses the draft's sign and its decision rule misses improvements

T:39,50–52,88–90,135,148,188, A:23–25,39–41, Toy:78–86. Define D_s = retention(8,s) − retention(1,s) = L̄(1,s) − L̄(8,s) in percentage points. Positive favors k=8. Negate and reverse the draft loss-CI endpoints when converting. Keep L̄ as the H2 response. Apply the same convention in tables, plots and abstract.

A [paired t interval](https://www.itl.nist.gov/div898/handbook/prc/section3/prc311.htm) is defensible as model-based estimation for independent, approximately normal paired differences at fixed targets, conditional on one S1 and fixed benchmarks. With 3–5 pairs those assumptions are hard to check. Show each D_s, mean, SD and 95% interval with n−1 df. At n=3 its half-width is 2.484 s_D. Even a zero estimate needs s_D <1.21 pp for this interval to fit inside ±3 pp. A seed percentile bootstrap has only 10 unordered resample compositions at n=3. Even an exact two-sided sign-flip test has minimum p=2/2ⁿ ≥0.0625 through n=5.

**Fix.** Justify ±3 pp as a practical tolerance before data. A 95% CI strictly inside (−3,3) is a conservative bounded-effect rule. Conventional [5% TOST](https://pmc.ncbi.nlm.nih.gov/articles/PMC5502906/) uses a 90% CI inside those limits. Choose one in advance. Report direction separately. A point estimate beyond 3 with a CI excluding zero does not establish magnitude beyond 3. Require the whole interval beyond the relevant margin for that claim. Intervals crossing a margin leave practical size unresolved. Failure to reject zero, or no loss at k=1, establishes no bound.

### HIGH-2 · D3 inherits an optimistic power calculation and leaves the variance undefined

A:15–16,27–29, W:58–66, T:90,99. W uses a large-sample independent-arm approximation. The paired SD satisfies σ_D² = σ₈² + σ₁² − 2rσ₈σ₁. A k=1 SD alone cannot supply it. For fixed targets and normal pairs I recalculated two-sided α=.05 power using [noncentral t](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.nct.html) with df=n−1, noncentrality 2√n/σ_D and both tails beyond ±t(.975,df).

| Endpoint pairs | Power for 2 pp, σ_D=1 | σ_D=1.5 | 80% detectable effect in units of σ_D |
|---:|---:|---:|---:|
| 3 | 47.1% | 26.8% | 3.264 |
| 4 | 75.5% | 44.9% | 2.128 |
| 5 | 90.9% | 61.4% | 1.682 |

Thus 2 pp needs 5 or 7 pairs in these two scenarios. If 1 and 1.5 are **per-arm** SDs with zero correlation, it needs 7 or 11 pairs. At five pairs 80% power requires σ_D ≤1.19 pp. These are detection calculations against zero, separate from power to establish equivalence.

**Fix.** Prefer five pairs if budget permits and freeze n before I1. Two independent P1 pairs give only one variance df, with normal-theory 95% limits for σ_D of 0.446 to 31.91 times the observed SD (χ² quantiles). P1 also stops at 48 versus 144 updates. Use it for feasibility and paired sensitivity scenarios. A predeclared plug-in rule could select the smallest n in 3–5 reaching 80% for 2 pp at the chosen planning SD, defaulting to five when none qualifies or the pilot cannot match. If D3 stays adaptive, specify the minimum n, variance floor, unavailable-grid fallback and budget cap before P1, exclude pilots and disclose when the cap misses target power. No outcome-driven extension.

### HIGH-3 · The log₂(k) trend lacks a paired estimator and a cut rule

A:23–29, W:64, T:90–92. For the three seeds common to all four arms, let R_k be matched retention for one seed. Compute its OLS slope with intercept, **(−3R₁ − R₂ + R₄ + 3R₈)/10** pp per doubling. Report all three slopes and their mean with a two-sided 95% t interval (df=2, SE = sample SD of slopes/√3) as exploratory. σ/√15 assumes independent equal-variance errors or a specified residual model. It ignores general within-seed covariance. A linear contrast does not test monotonicity. Endpoint-only extra seeds belong in D2. If k=2 is cut, omit the four-arm trend or predeclare a separate reduced design. Keep D2 primary.

### HIGH-4 · The introduction turns empirical comparisons into guarantees

T:39,44–48,52,56–60,184–190, A:12–15,25,35–45, W:34–56. [AReaL Table 2](https://arxiv.org/html/2505.24298) shows AIME24 falling from 42.0 to 35.7 at maximum staleness 8 without decoupling, and 41.0 with it. [RL's Razor Table 2](https://arxiv.org/html/2509.04259) sweeps GRPO iterations {1,2} and includes SFT. It gives no isolated disjoint-refresh effect on a prior RL skill. [Collapse scaling](https://arxiv.org/pdf/2607.01083#page=1) reports an approximate constant-LR stability boundary in its experiments. It cannot calibrate our warmed-up LoRA run.

**Replace the gap claim.** “In the studies reviewed, we found no controlled sweep of disjoint rollout refresh intervals measuring retention of an earlier RL-trained skill at matched new-task gain.” Separate streaming lag from batch refresh. Remove “no loss”, “only cost throughput”, and any implication that this endpoint contrast bounds every intermediate k or identifies an async safety mechanism. Treat 0–2 pp, <1% clipping and clipping as the cause of the toy reversal as hypotheses. The Cascade “rarely degrade” attribution is supported by its [abstract](https://arxiv.org/abs/2512.13607).

### HIGH-5 · D3/D4 change the H2 dataset and what its validation can support

T:81–92,101,135,150–157,188, Q:13,24, A:27–33. Endpoint expansion yields up to 16 I1 rows. Pooling them weights endpoints more. A cut to three k values changes both folds and extrapolation. Leaving out k still shares seeds and S1 across folds.

**Fix.** Keep the complete balanced 3×4 core for H2 and D4, using the fixed grid in C2. Omit the original four-fold verdict if cut. Use intercept models, training-only means and fits, pooled out-of-fold RMSE, and improvement 100(1 − RMSE_aug/RMSE_KL). Specify inconclusive for non-identifiable fits, constant response or undefined ratios. Keep the three T:92 criteria descriptive. Show fold errors, slope sign, test points outside training KL range and unavoidable log-k extrapolation at endpoints. Where arms lack KL overlap, withhold any “one curve at fixed KL” interpretation. Compare IF-only vs math-only KL on identical rows and folds as secondary. Replace “explain” with “predict”. The 10% cutoff cannot establish absence of a k effect or mediation.

### HIGH-6 · The shared reference must be the reloaded merge

T:65,79,88,99. `merge.py:24–78,89–90` checks the source, safely merges and unloads in BF16, then bounds fused-to-reload and repeat error at 0.001. Premerge-to-reload drift is measured only. In a **v1 diagnostic**, maximum log-probability drift was 0.37310 despite zero reload error (`docs/g0/README.md:31–33`). `train.py:540–564,681–698,719–732` installs a fresh all-linear rank-64, α=128, dropout-zero adapter on the supplied model. Only S1 explicitly requires the pinned source there. A missing S2 model argument can fall back to Qwen. The probe would then compare against that supplied or default model.

**Fix.** Define π₁ by the reloaded model ID. Use it for the ≥5 pp S1 gate, step-zero scores, every S2 start, reference and KL bank. Verify IDs across runs and record merge drift. The eight examples, repeat floor ≤0.001 and max(0.001,3×floor) tolerance are correct (`train_ops.py:105–134`). Describe a sampled check at initialization and first logged positive-LR, nonzero-gradient step, plus frozen parameter version and trainability checks (`train.py:116–125,426–437`). These checks establish neither exact premerge equivalence nor continuous integrity.

## MEDIUM

### M1 · The refresh mapping is correct, with narrower parity and matching claims

T:39,52,67,73–77,99,160, Q:12. `train.py:23–25,31–55,106–149,238–249,274–287,361–384,589–597,609–618` and the [TRL loader](https://github.com/huggingface/trl/blob/v0.18.1/trl/trainer/grpo_trainer.py#L722-L750) give G=8, a=bG/m, steps_per_generation=ka and num_iterations=1. The **custom sampler and buffer** keep groups together per update, even if split across microbatches. Each wave yields kbG responses used once, with lags 0…k−1, mean (k−1)/2. R uses a and 8, one batch repeated. My recount of `docs/trace-k1.jsonl:1–16`, `docs/trace-k8.jsonl:1–16`, `docs/trace-repeat.jsonl:1–16` found 16/2/2 waves and 256/256/32 unique exposures for 256 uses each. Primary group records matched. This is a CPU test (`docs/g0/README.md:21–29`).

**Fix.** Say “refresh interval k” and “matched prompt order, response counts and update budgets within seed across primary arms.” Responses, tokens, compute, elapsed time and effective gradients can differ. Exclude R from fresh-sample matching. At k=1 the current/old ratio is nominally one before updates, independent of sampler correction. This matches Cascade's update frequency only. Document the actual m, b and common epoch truncation.

### M2 · Distinguish the custom sampler correction from release defaults

T:73–75, Q:12, A:47–48, W:77–81. `train.py:151–189,195–236,311–333,635–650` disables TRL vLLM and explicitly uses colocated V0, level-1 sleep and sampled log probabilities. The trainer recomputes old probabilities even at k=1. `train_ops.py:10–12,91–101` truncates **per token** at 3. W's stock-TRL no-correction observation does not describe this subclass.

**Fix.** Keep C=3 as a project choice. [v0.24.0](https://huggingface.co/docs/trl/v0.24.0/en/grpo_trainer#trl.GRPOConfig) and [v0.25.1](https://github.com/huggingface/trl/blob/v0.25.1/trl/trainer/grpo_config.py#L651-L657) default to 2.0. [v0.26.0](https://github.com/huggingface/trl/blob/v0.26.0/trl/trainer/grpo_config.py#L741-L759) and [v0.27.2](https://github.com/huggingface/trl/blob/v0.27.2/trl/trainer/grpo_config.py#L792-L810) default to 3.0 with **sequence_mask**, which discards high-ratio sequences. [Main docs](https://huggingface.co/docs/trl/main/en/grpo_trainer#trl.GRPOConfig) deprecate the cap field in favor of `vllm_importance_sampling_clip_max=3.0`. Matching the number alone does not reproduce those defaults.

### M3 · Data counts check out, but filter context and reward provenance matter

T:73,97–99, Q:17,23, A:50–51. `data.py:37–38,126–160`, `docs/data.md:12–37,70–74` and `docs/g0/README.md:37` support 14,514 IF, 6,947 math candidates, exclusions 0/77 against 541/300/500, 256 KL and 200 validation per domain, and 50 positive plus 9 negative fixtures per verifier. `rewards.py:22–35,78–84` and `if_adapter.py:55–87` use an adapted IFEvalG constraint checker and Math-Verify on the final box. Group sample SD plus 10⁻⁴ is correct (`train.py:259–272,294–300,624`). [Cascade §4.1.2 Eq. 1](https://arxiv.org/html/2512.13607#S4.SS1.SSS2) also divides by group SD, without specifying our stabilizer or SD convention.

**Fix.** Name the original `Qwen/Qwen3-1.7B` snapshot, distinct from π₁ and the separately named Base variant (`qwen3.json:1–3`). Verify the filter manifest because `filter_math.py:17–18,85–115,190–226` takes a supplied path. Keep 1–3 passes in four T=1 draws. Filtering uses full prompts up to 1,680 tokens in a 4,096 context (`docs/data.md:46–61`), training takes the last 1,024 (`train.py:246–249,577–578`). Report truncation counts. D9's `frac_reward_zero_std` reflects the evolving rollout policy. Restrict a π₁ proxy to generation step zero, label its small sample and avoid counting repeated exposures. Fixtures do not validate rollout accuracy.

### M4 · B0's 92.1 and sampling parameters are published

T:101–103,111–123, Q:18,21. [Nemotron-Cascade Tables 2, 4, 5 and 6](https://arxiv.org/html/2512.13607#S4.T6) give unified 8B non-thinking strict-prompt IFEval avg@8 **70.8 → 50.1 → 90.4 → 92.1**. Math-RL is Table 6, +1.7 pp. [Appendix B](https://arxiv.org/html/2512.13607#A2) specifies T=0.6, top-p=0.95 and maximum response length 32K. Local production uses native stage templates (SFT renders differently), 32,768 **minus input length**, top-k off, EOS 151645 and seeds 1101–1108 (`b0_assets.py:16–18,96–112`, `b0_production.py:25–47`, `docs/b0-production.md:20–27`).

**Fix.** Remove the TODO and “local choice” for T and top-p. State approximate replication, use the mean of eight strict outcomes per key, keep greedy diagnostic separate, and avoid assigning discrepancies to decoding without an ablation. Compare within B0 only.

### M5 · Define which checkpoints, prompts and benchmarks enter each result

T:81–90,101,135,165–169, Q:13,18, A:31–33. Greedy non-thinking up to 2,048 new tokens and official strict IFEval are supported (`eval_backend.py:19–27,52–58,98–104`, `evaluate.py:48–77,111–132`). The default equal-weight panel includes MATH-500 alongside IFEval, IFBench, GSM8K and 300 MMLU-Redux items. Drops are fractions (`evaluate.py:145–159`, `docs/eval.md:28–38`). A fractional crossing has no checkpoint or decoded response.

**Fix.** Multiply by 100 for pp. Distinguish the all-five panel from a non-target retention summary. Score both bracket endpoints and interpolate each benchmark before taking the worst, or label a prespecified real checkpoint such as t₊ at G* for panels and examples. Show prompt transitions at real checkpoints. For the conditional bootstrap draw one vector of 541 IDs per replicate shared across all seeds, arms, π₁ and times. Hold math crossings fixed, state what uncertainty is excluded, and keep seed inference separate. A binomial prompt SE is not repeated greedy decoding noise (W:59).

The forward KL formula checks out (`kl.py:35–81,96–129,148–158`, `eval_kl.py:11–17,48–72`). Use one cached bank of four T=1 responses per 256 prompts **per domain**, FP32 full-vocabulary log-softmax, summed over returned positions including EOS divided by active tokens. Exact conditional vocabulary sums still average sampled prefixes. D4 requires scoring both domains every 16 updates. The example in `docs/eval.md:45–53` restricts recurring scores to math. Budget for IF scoring and use the per-token field.

### M6 · Throughput, clip fraction and collapse need operational definitions

T:39,73,77,101,169, A:43–48. `train.py:208–236,361–370,392–425,438–464` times generate() separately from wake, synchronization and sleep. Generated counts and seconds appear once per wave. `train_ops.py:91–95` counts advantage-sensitive active clipping (low ratio with negative A or high ratio with positive A). Toy:138–142 counts all ratios outside the window. Logged IS mean and capped fraction do not supply arbitrary quantiles.

**Fix.** Drop the abstract speedup per D8. Give Σfresh tokens/Σgeneration seconds separately from end-to-end tokens/s, wall time and A100-hours. State timing boundaries and report actual per-arm costs. Use token-weighted active clip and IS cap fractions by lag. Avoid projecting the toy's 0.95% onto I1. Calculate collapse downstream from per-update raw reward_sum/reward_count including R reuses. Start with the first full eight-update mean and count 20 consecutive means strictly below half the previous positive peak, resetting on recovery (Toy:93–96). Report failures separately.

### M7 · Freeze the launch protocol before calling it pre-registered

T:52,75–77,99–103,135,148,188,195, Q:5–9,29, A:19–41,47–51. `docs/plan/PLAN.md:22–39,48–55,61–64` still targets 150 steps, saves every 10, evaluates every 20, has a 50-step pilot and greedy B0, and allows switching tasks. At k=8 those training and save counts fail `train.py:594–597`. `train.py:195–206,516–521,567–587,609–645` supports non-thinking, T=1, p=1, top-k off, repetition penalty 1, LR 10⁻⁵ with 10-step linear warmup then constant and saves every 8. Stage labels do not set the full experiment matrix. `docs/train.md:32–40` illustrates S1 and I2. `docs/g0/README.md:7–9` and `docs/b0-production.md:3` do not establish completed production results.

**Fix.** Adopt D1 and cite a dated frozen protocol with deviations. Specify S1 96/seed 100/k=1, P1 48/seeds 101–102/endpoints, I1 144/paired seeds per HIGH-2 above, I2 144/k=8/β=.05 and optional R 144/8 reuses with two pairs each unless cut. Mark b, memory headroom, S1 gate, P1 stability, runs, author checks and reproduction as planned until verified. Keep the fixed LR and no automatic switch for a null result. Update the 89–112 h estimate for up to four extra endpoint runs (+33% I1 runs), dual-domain KL and panel brackets after timing. The ledger balance alone cannot validate cost or deadline (`docs/plan/LEDGER.md:70–74`).

### M8 · Correct the closest-work notes before citing them

T:46,58,75,160, Q:10,20, A:11–15,43–45, W:6,13,27,71.

- **Mu-GRPO.** I read the [full 19-page paper](https://arxiv.org/pdf/2605.17570), including §§2–5, Tables 1–4 and Appendices B–E. **No earlier-stage or unrelated-skill retention measurement.** The stages refresh behavior within a task. DeepScaleR training is evaluated on AMC23/24, AIME24/25 and MATH500. CodeContests → LiveCodeBench is a separate Qwen2.5-Coder run. The fixed-update sweep uses μ=512/1024/2048/4096. The main μ=1024 method uses [0,5] clipping plus a default full-response veto on triggered negative examples. Table 1 gives 1.53× mean total speedup and comparable or better average accuracy on four of five models. Figure 1's 2.2× is one example. Table 9 tests μ=4. **Fix** by using this as refresh-interval precedent, labeling R a separate repetition control, and retaining symmetric ε=.2 as a fixed-recipe comparison. No demonstrated need for relaxed clipping at k=8 follows.
- **ScaleRL.** [§3.1 and Figure 4, pp. 5–6](https://arxiv.org/pdf/2510.13786v1#page=6) use PPO-off-policy k=1,8 only (48 prompts/update ×16 responses, generation batch 48 × k prompts). Figure 4a labels fitted (A,B) as (.520,2.15), (.520,2.68) and PipelineRL-8 (.520,4.55). **Figure 4b also includes 12**, omitted in W. PipelineRL maximum lags 4,8,12 give A=.520,.520,.490 respectively. §3.1 chooses 8 and Appendix A.11 describes 4 and 8 as comparable. **Fix** by saying the fitted math asymptotes were similar for PPO-1, PPO-8 and PipelineRL-8, with a steeper PipelineRL curve. No PPO k=2 or 4 evidence, universal optimum, equivalence test or retention estimate.

## LOW

### L1 · Replace the stale toy placeholder

T:171–179, Q:30, A:9–11. Toy:3–30,34–58,78–86,98–113 documents a committed 11,142-parameter GRU suffix-to-copy study. **Fix** by reporting +0.63 pp matched retention for k=8 vs 1 (48 pairs, percentile bootstrap 95% CI +0.47 to +0.80), prior-task KL R²=.360, and the failed .60 criterion. Both arms lost about 28 pp at step 144. The penalty +1.03 and repetition −1.58 pp contrasts are fixed-step relative to k=8. Keep them separate from matching and avoid transferring the direction or mechanism to Qwen.

### L2 · Make the report reproducible from its front matter

T:29–33,128,153,195, Q:28. **Fix** by filling names, actual contributions and repository link, citing immutable protocol, stack and analysis revisions for plots, and checking the eight-page limit after replacing placeholders. Keep tool and external-code disclosure. Confirm author verification only after it occurs.
