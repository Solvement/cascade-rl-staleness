# Independent Review: Project3 Protocol Amendment v2.2 Draft (`plan-v2.2-amendment.md`)

**Reviewer:** Antigravity (Gemini 4 Hydrogen, XHigh)  
**Date:** 2026-12-12  
**Reviewed artifact:** `research notes (not in repo)` (drafted 2026-12-12)  
**Evidence checked:** `toy-model` (`f6e87cb:docs/toy/README.md`, `docs/toy/summary.json`, `toy/train.py`, `toy/analyze.py`), `report-draft` (`fae46c0:report/OPEN_QUESTIONS.md`, `report/main.tex`, `report/references.bib`), `research notes (not in repo)`, `main` (`f5f43d8:docs/plan/PLAN.md`), `review-plan-rl` (`docs/plan/PLAN-v2.1.md`, `docs/reviews/plan-v2.1-review.md`, `docs/reviews/offline-verification.md`, `docs/reviews/plan-v2.1-74989-review.md`), and `cascade-analysis` (`4f16661:docs/plan/launch-contract.md`, `d4b6be0:analysis/metrics.py`, `analysis/prediction.py`, `analysis/report.py`, `analysis/records.py`).  
**Scope:** Protocol, statistical, budget, and schedule audit only (no edits to `e0-rl-stack`, HPC, or Slurm).

---

## 1. Overall Verdict

**CONDITIONAL ACCEPT / REVISE BEFORE FREEZE** (**4 ACCEPT, 6 MODIFY, 0 REJECT**).

The scientific pivot in v2.2 is well-grounded in both the 48-seed CPU toy reversal (`k=8` retained `+0.63 pp` more than `k=1`, 95% CI `[+0.47, +0.80]`) and the precision literature read (`staleness-closest-work.md` predicting a `0–2` IFEval-point effect at matched gain). Shifting `H1` to a two-sided estimate (`D2`), elevating endpoints (`D3`), adding IF-prompt forward KL (`D4`), dropping the time-prohibitive RM-RL pivot on zero forgetting (`D6`), and tightening systems wording (`D8`) are all directionally right.

However, **six decisions need targeted modifications before freezing v2.2**, primarily to resolve:
1. A fatal `P1 -> I1` collapse contradiction in `D5` against `launch-contract.md`.
2. Small-$n$ power, equivalence-band, trend-model, and `cascade-analysis` code-parity bugs in `D2`/`D3`.
3. Wall-clock deadline and engineering-bandwidth threats from `G0` still being open on 2026-12-12 (10 days before the 2026-12-22 report deadline) alongside uncosted `D4` eval overhead, `B0 avg@8` VRAM/runtime (`74989`), and `D10` toy work competing with HPC engineering.

---

## 2. Decision-by-Decision Verdicts (`D1`–`D10`)

| Decision | Verdict | Summary Rationale |
|---|---|---|
| **D1** Source of truth | **MODIFY** | Consolidate `v2 + v2.1 + launch-contract + v2.2` into one canonical spec before `P1`, freeze `D4` eval schema early, and require `cascade-analysis` parity. |
| **D2** Two-sided `H1` + `log2(k)` trend | **MODIFY** | Fix `metrics.py:paired_t` `bounded_small` vs `reversal` priority bug, specify seed-fixed-effects trend for unbalanced arms, and bar small-$n$ seed bootstrap. |
| **D3** Variance-adaptive `n` (`P1 -> I1`) | **MODIFY** | Fix the normal-approx / unpaired-$\sqrt{2}$ MDE error, drop `df=1` P1-variance sizing, update `cascade-analysis` for `16` runs, and cut extra seeds before `k=2`. |
| **D4** Dual KL predictors (`math` + `IF`) | **MODIFY** | Gate full-cadence IF-prompt KL on `G0` per-eval timing and pre-register the exact head-to-head winner / extrapolation rule. |
| **D5** Fixed Stage-2 LR (`1e-5`) | **MODIFY** | Keep LR identical across $k$, **but** let `P1` `k=8` collapse trigger a shared-LR reduction before `I1` instead of launching `I1` into a known collapse. |
| **D6** Keep stage pair on zero forgetting | **ACCEPT** | Rightly protects the 12/22 deadline and matches Cascade 8B (`90.4 -> 92.1`); avoid pre-claiming a "tight" CI before observing $s_{\text{diff}}$. |
| **D7** Symmetric clip `eps=0.2` + Mu-GRPO read | **ACCEPT** | Keeps standard `PPO-off-policy-k` parity; add separate upper/lower clip logging and verify Mu-GRPO's relation to `R` during the full read. |
| **D8** TRL wording & drop abstract throughput | **ACCEPT** | Accurately scopes 1-GPU systems claims; remove the abstract throughput `\todo` in `report/main.tex` and document `C=3` provenance (`OPEN_QUESTIONS.md` #4). |
| **D9** Keep base-model MATH `(0,1)` filter | **ACCEPT** | Decouples `G0` filtering from `S1` at zero extra cost while logging `pi_1` zero-variance-group fraction from `active_groups`. |
| **D10** Toy mechanism ablations (`CPU, Codex`) | **MODIFY** | Gate strictly behind `G0`/`S1`/`P1` and `I1` submission so Codex isn't diverted from HPC; fix `k=32` (`144 % 32 != 0`) and `LR/k` under-training. |

### Detailed Reasons and Exact Changes

#### D1 — Source of truth: **MODIFY**
- **Reasons:**
  1. `docs/plan/PLAN.md` on `main` (`f5f43d8`) is still v2 and contradicts `PLAN-v2.1.md` + `launch-contract.md` + `v2.2` on `N` (`150` vs `144`), checkpoint/eval cadence (`10/20` vs `8/16`), collapse definition, `G1` advance rule, `H1` direction, `D3` sample size, and `D4` KL prompts (`OPEN_QUESTIONS.md` #1; `plan-v2.1-74989-review.md` §1.4). Committing four overlapping documents side-by-side (`v2` + `v2.1` + `launch-contract` + `v2.2`) invites repeat implementation drift.
  2. Timing *"before S1"* should not stall `G0`/`S1` unblocking if `S1` hyperparameters (`k=1, 96 steps, save_steps=8`) are already invariant under `v2.2`, whereas **D4** (`IF` KL at every 16-step eval) and **D2/D3** directly alter `e0` eval logging and `cascade-analysis` (`cascade-v2.1-1` schema).
- **Exact change:**
  - Consolidate `PLAN.md` (v2), `PLAN-v2.1.md`, `launch-contract.md`, and accepted `v2.2` decisions into a single canonical `docs/plan/PLAN.md` (v2.2) (or `docs/plan/PLAN-v2.2.md` with an explicit `SUPERSEDED` header on `PLAN.md`) and commit to `main` **before `P1` launch** (with `D4`'s eval-logging spec frozen before `P1`/`I1` evals).
  - Add an explicit **protocol-code parity gate**: update `cascade-analysis` (`analysis/records.py`, `analysis/metrics.py`, `analysis/report.py`, `analysis/prediction.py`) to match `D2`/`D3`/`D4` before running `I1` analysis or `G3`.

#### D2 — Two-sided `H1` + `log2(k)` trend: **MODIFY**
- **Reasons:**
  1. **Existing bug in `cascade-analysis` (`d4b6be0:analysis/metrics.py:60-78`):** `paired_t()` evaluates `elif lo >= -3 and hi <= 3: decision = "bounded_small"` (L69) *before* `elif hi < 0: decision = "reversal"` (L71). Under a two-sided `H1`, a statistically significant reversal inside `[-3, 0)` (e.g., `95% CI = [-2.5, -0.5]`) gets misclassified as `"bounded_small"` and masks the sign; similarly `[0.5, 2.5]` hides `lo > 0`.
  2. **Unspecified `log2(k)` trend test:** D2 adds a secondary trend over `log2(k)` across all four arms without defining the estimator or degrees of freedom—critical if `D3` runs an unbalanced `(5, 3, 3, 5)` grid (`16` runs) where seeds `4` and `5` lack `k=2,4` (`3`-seed within-seed slope drops seeds `4–5`, while naive pooled OLS `df=14` ignores seed pairing).
  3. **Small-$n$ inference rule:** Must explicitly preserve paired $t$ ($df=n-1$) over seed bootstrap (see §3).
- **Exact change:**
  - Separate **statistical direction** (two-sided 95% paired-$t$ CI and exact $p$-value for $\bar{\Delta} \neq 0$) from **practical equivalence** (`CI_95 ⊆ [-3, +3]`): update `paired_t()` in `analysis/metrics.py` so `hi < 0` reports `"reversal"` (and annotate whether `lo >= -3`, i.e., bounded magnitude $< 3$ pts) and `lo > 0` distinguishes `"material_increase"` ($\bar{\Delta} \ge 3$) from `"small_increase"` ($\bar{\Delta} < 3$, `hi <= 3` vs `hi > 3`).
  - Pre-register the secondary `log2(k)` trend test as **seed-fixed-effects OLS**: $\bar{L}_{k,s} = \alpha_s + \beta \log_2(k) + \varepsilon_{k,s}$ (incorporates all 4 `k` values on seeds `1..3` and the `k \in \{1,8\}` contrast on seeds `4..5` without pseudoreplicating across seeds), alongside the 3-seed balanced within-seed slope ($df=2$) and a check for non-linearity (`k=4` vs `k=8` plateau as seen in the toy `0 -> +0.34 -> +0.60 -> +0.63`).
  - Explicitly state that seed-level CIs use paired $t$ ($df=n-1$), never seed bootstrap, and that the 541-prompt bootstrap remains strictly conditional prompt uncertainty.

#### D3 — Seeds by measured variance: **MODIFY**
- **Reasons:**
  1. **Power calculation error in `staleness-closest-work.md:61-64`:** The note uses `MDE ≈ 2.8 · σ · √(2/n)`, which (a) uses asymptotic normal $z$-quantiles ($1.96 + 0.84 = 2.80$) instead of small-$n$ noncentral $t$, and (b) applies an unpaired $\sqrt{2}$ factor even when $\sigma$ is used for paired differences. Exact noncentral-$t$ 80% power MDE is larger than `2.3–3.4` at $n=3$ (see §3).
  2. **`P1` ($n=2$, $df=1$) is too noisy and early to size `n`:** With 2 seeds (`101, 102`), $\hat{s}_{\text{diff}}$ follows $\sigma_{\text{diff}}\sqrt{\chi^2_1}$ (median $0.674\,\sigma_{\text{diff}}$, 25th percentile $0.319\,\sigma_{\text{diff}}$!). Worse, `P1` stops at step `48`, whereas matched-gain variance peaks late near saturation (`docs/toy/README.md:40`). A lucky small $df=1$ draw at step 48 would under-size `I1` to `n=3`, where even at true $\Delta=0$ and $s_{\text{diff}}=1.5$, equivalence power (`CI_95 ⊆ [-3, 3]`) is only **32.4%**!
  3. **Unbalanced `(5, 3, 3, 5)` side effects on `cascade-analysis` and $G^\star$:** `d4b6be0:analysis/prediction.py:87` hardcodes `len(rows) != 12` (`{(k,s)}` for 3 seeds). Adding 4 runs (`~18–30 A100-h` with evals) also expands the `PLAN-v2.1` §4 shared-gain bottleneck $G^\star = \min_{\text{all } I1} \max_t g_r(t)$ and failure surface (`16` runs instead of `12`, where any single collapse makes full matching unavailable).
  4. **Cut order:** Cutting `k=2` *before* cutting extra endpoint seeds (`5 -> 4 -> 3`) leaves only 3 `k` levels for `H2` leave-one-$k$-out CV (where holding out `k=1` or `k=8` extrapolates on 2 remaining `k` values, leaving `k=4` as the sole interior fold) and forces `I2` down to 1 seed first.
- **Exact change:**
  - Replace `df=1` P1-based sample sizing with a **G0-capacity rule**: default `k=1` and `k=8` to **$n=5$ seeds** (or **$n=4$** if `G0` sec/step at `b_S2` + Slurm slot concurrency threatens the 12/18 `I1` finish window); use `P1` only as a stability/variance alarm (if `P1` $\hat{s}_{\text{diff}} > 2.5$ pts, hold at the `n=5` cap or pause to inspect prompt/decoding noise—never shrink below `n=4` based on a small `df=1` `P1` SD).
  - Correct the power formulas in `staleness-closest-work.md` / the plan using exact noncentral-$t$ (`3.26·s_diff` at $n=3$, `2.13·s_diff` at $n=4$, `1.68·s_diff` at $n=5$; see §3).
  - Generalize `cascade-analysis` (`records.py`, `report.py`, `prediction.py`) to accept `n=(5,3,3,5)` (up to `16` runs) and report sensitivity of $G^\star$ and `H1` on the balanced `3×4=12` subset (`seeds 1–3`) vs the full `16`-run set.
  - Revise cut order to: **`R` -> extra endpoint seeds (`5 -> 4`) -> `I2` to 1 seed -> extra endpoint seeds (`4 -> 3`) -> `k=2`** (preserving the 4-level `H2` grid unless wall time is severely constrained).

#### D4 — Dual KL predictors (`math` + `IF` at every 16-step eval): **MODIFY**
- **Reasons:**
  1. Scientifically strong: directly resolves `OPEN_QUESTIONS.md` #5 (RL's Razor new-task KL vs RL Forgets! prior-task KL) and aligns with `toy-model` (which used prior-task A prompts and got $R^2=0.360$).
  2. **Uncosted runtime risk:** Adding `256 × 4 = 1,024` IF sequences with chunked full-vocab softmax (`|V| ≈ 151,936`) to every 16-update eval increases KL evaluations from ~2 endpoints/run to 9/run (`~144–162` total `KL_IF` passes across `P1/I1/I2`), yet `G0` has not timed a single chunked KL pass or verified IF response lengths.
  3. **Incomplete pre-registration (`OPEN_QUESTIONS.md` #13):** Does not specify what happens if both predictors fail `R^2 >= 0.60` / fail to beat the training-fold mean, or if `k` arms occupy non-overlapping KL ranges so leave-one-$k$-out extrapolates.
- **Exact change:**
  - Keep both Math-prompt (primary `H2`) and IF-prompt (secondary) forward KL at every 16-update eval **subject to a `G0` timing gate**: measure `IF`-KL bank build + 1 checkpoint `KL_IF` pass at `G0`/`S1`; if full-cadence `KL_IF` exceeds `~8 A100-h` across `I1` (or breaches the 12/18 wall-clock budget), restrict `KL_IF` to steps `{0, 48, 96, 144}` plus matched-gain checkpoints (preserving full `16`-step cadence on primary `KL_math`).
  - Pre-register the exact head-to-head rule: run `analysis/prediction.py`'s full `h2()` suite (`in-sample R^2`, `leave-one-k-out RMSE`, `leave-one-run-out RMSE`, `relative_reduction` from `log2(k)`, and `outside_kl` extrapolation counts) identically on `x = KL_math` and `x = KL_if`; declare a predictor superior only if it achieves strictly lower `leave-one-k-out RMSE` **and** beats the training-fold mean baseline (if neither beats the mean or meets `R^2 >= 0.60`, report both as predictive failures rather than picking a winner over noise). Flag disjoint KL ranges (`outside_kl > 0` across entire arms).

#### D5 — Stage-2 LR fixed at `1e-5`: **MODIFY**
- **Reasons:**
  1. **Direct contradiction with `launch-contract.md` §2 (`G0 and pilot`):** `launch-contract.md` requires *"all four runs complete without collapse"* at `P1` step 48 to advance to `I1` (*"Otherwise pause for diagnosis"*), and `PLAN-v2.1` §4 makes the full matched-gain analysis (`H1`/`H2`) **unavailable** if any arm collapses!
  2. `D5` states *"The P1 k=8 arm is the stability gate. If k=8 collapses, record it as a result under the v2.1 collapse rule; do not tune LR per arm."* While tuning LR **differently per $k$** would confound staleness with $\eta$, **failing to adjust the single shared LR across ALL arms if `P1 k=8` collapses** would waste `~50–75 A100-h` running `I1` into a known collapse and forfeit `H1`/`H2`! Moreover, `2607.01083` (`collapse time ∝ η⁻¹`) implies a `k=8` run stable at step 48 can still collapse before step 144.
- **Exact change:**
  - Keep Stage-2 LR **strictly identical across all $k$** (never tune LR per arm), **but** distinguish **`P1` gating** from **`I1` execution**:
    - At `P1` (step 48), if `k=8` collapses (or either arm achieves `< +3` MATH-500 gain), **pause before `I1`** per `launch-contract.md`, adjust the **single shared Stage-2 LR** for *all* arms (e.g., `5e-6` on `k=8` collapse; `2e-5` only if both arms stall below `+3` gain with healthy entropy/ratios), and re-run `P1`.
    - Once the shared Stage-2 LR passes `P1` and `I1` launches, freeze it across all `I1`/`I2` runs; any collapse inside `I1` is recorded as an empirical finding under the `v2.1` trailing-8 peak rule (and reported via fixed-step / `incomplete` views, noting `S·η` coupling from `2607.01083`).

#### D6 — No-forgetting outcome (keep stage pair, drop RM-RL pivot): **ACCEPT**
- **Reasons:** Aligns with `launch-contract.md` (`IF loss is descriptive only`), reflects `Nemotron-Cascade 8B` (`IFEval 90.4 -> 92.1` after Math-RL) and `Retaining by Doing` (`0.6%` drop at `1.5B` GRPO), and protects the 12/22 deadline from an unbuilt `Skywork-0.6B`/`ultrafeedback` engineering branch that would burn 3–4 days. Whether `k=8` shows increased forgetting, a reversal, or a bounded null, the `1.7B` cascade answers the research question.
- **Reporting note (non-blocking):** Do not pre-label the outcome a *"tight"* or *"CI-bounded"* effect in advance; report the actual 95% paired-$t$ CI (at $n=3\text{–}5$, large $s_{\text{diff}}$ can still yield `"uncertain"` rather than fitting inside `[-3, +3]`). Reserve `RM-RL` strictly as an unused contingency (only reachable if `P1` fails Stage-2 math learning itself).

#### D7 — Clipping (`eps=0.2` symmetric + full read of Mu-GRPO): **ACCEPT**
- **Reasons:** Keeps standard `PPO-off-policy-k` parity (`k=1` has $\rho\equiv 1$, and modifying $\epsilon_{\text{high}}$ only at `k>1` would confound staleness with clipping asymmetry; symmetric `eps=0.2` is also the mechanism hypothesis under `D10` and `M2PO` shows `<1%` clipped tokens at `1.7B`). Requiring a full read of `Mu-GRPO` (`2605.17570`) closes `OPEN_QUESTIONS.md` #2(a).
- **Execution notes (non-blocking):** Log upper (`> 1.2`) and lower (`< 0.8`) clip fractions separately per arm alongside IS-weight tails; during the full read of `2605.17570`, explicitly resolve `OPEN_QUESTIONS.md` #2(b) (whether Mu-GRPO uses disjoint staleness stages vs sample repetition, so `report/main.tex` does not misattribute `R` to Mu-GRPO).

#### D8 — Wording (TRL buffer mapping + drop throughput from abstract): **ACCEPT**
- **Reasons:** Directly resolves `OPEN_QUESTIONS.md` #4 and #8 truthfully (`TRL 0.18.1` is subclassed for colocated vLLM sleep mode and custom truncated IS `C=3`, and single-GPU `PPO-off-policy-k` does not overlap generation and training).
- **Execution notes (non-blocking):** Remove `\todo{Throughput gain of k=8 over k=1...}` from `report/main.tex` line 39; check/verify whether `C=3` matches a published TRL/TIS default or document it as a pinned project choice (`OPEN_QUESTIONS.md` #4); keep `scale_rewards=True` (group-std normalization) briefly justified in `Method` (`OPEN_QUESTIONS.md` #12).

#### D9 — Math filter (keep base-model filter + log `pi_1` zero-variance fraction): **ACCEPT**
- **Reasons:** Resolves `OPEN_QUESTIONS.md` #6 without re-running a 27,788-generation filter on `pi_1` or coupling `G0` data prep to `S1`, and computing the zero-variance-group fraction under `pi_1` from existing `active_groups` logs is genuinely zero-cost. Still requires passing `G0`'s `>= 3,000` eligible prompt gate.

#### D10 — Toy mechanism ablations (`CPU, Codex`): **MODIFY**
- **Reasons:**
  1. **Critical-path engineering risk:** On 2026-12-12, `G0` has not passed (`51` failed Burst provisioning attempts; `S1`, `P1`, `I1`, `I2`, `B0 avg@8` unstarted). Tasking **Codex** (the engineering lead for Burst/Slurm/`E0`) with four new CPU toy ablation suites before `G0`–`I1` are running threatens the 12/22 deadline. Also, `report/main.tex` §5.6 allocates only `~1/3` page + 1 small figure to the toy within an 8-page limit.
  2. **Code incompatibility on `k=32`:** `f6e87cb:toy/train.py:14,116` fixes `STEPS = 144` and asserts `steps % k == 0`. Since `144 % 32 = 16 != 0`, `k=32` will raise `AssertionError` unless `STEPS` is changed (e.g., `160`).
  3. **Confound in `(b)` LR scaled `1/k`:** Scaling Adam LR by `1/k` at fixed `144` updates cuts cumulative optimization by `8×` for `k=8`, likely preventing Task B from reaching the matched-gain grid (confounding under-training with clipping).
- **Exact change:**
  - **Defer D10 strictly behind `G0`/`S1`/`P1` passing and `I1` launch on Burst** (or assign exclusively to a non-HPC worker after `G0` so Codex stays 100% focused on GPU execution).
  - **Split into two tiers:**
    - *Tier 1 (fast mechanism test, ~3 min CPU):* `(a)` clipping off (`clamp` disabled) and `(c)` `k=16` (`144 % 16 == 0`; run `k=32` only if `STEPS` is bumped to `160` in a separate sweep).
    - *Tier 2 (post-`I1`, only if schedule permits):* `(d)` second `S1` seed / second task pair, and `(b)` LR scaled `1/k` evaluated at matched Task-B gain (verifying `max_gain >= 3 pp` before comparing retention). Keep total report coverage near the existing `~1/3–1/2` page allocation.

---

## 3. Statistical Audit of `D2` and `D3`

### 3.1 Small-$n$ Paired $t$ vs. Bootstrap (and Sign-Flip Permutation)
- **Do NOT use seed-level percentile bootstrap for $n \in \{3, 4, 5\}$.** Verified empirical 95% coverage of the percentile bootstrap for $\mathcal{N}(0,1)$ means (5,000 Monte Carlo trials × 1,000 resamples each):
  - $n=3$: **74.4%** coverage (vs **94.9%** for paired $t$, $df=2$, $t_{0.975,2} = 4.303$).
  - $n=4$: **80.9%** coverage (vs **95.4%** for paired $t$, $df=3$, $t_{0.975,3} = 3.182$).
  - $n=5$: **84.0%** coverage (vs **95.5%** for paired $t$, $df=4$, $t_{0.975,4} = 2.776$).
- Similarly, an exact paired sign-flip randomization test has minimum two-sided $p = 2/2^n = 0.25$ at $n=3$ and $0.0625$ at $n=5$, so it cannot even reach $\alpha = 0.05$ unless $n \ge 6$.
- **Verdict:** **Retain the two-sided paired $t$-interval ($df=n-1$)** as the sole seed-level frequentist CI, and **retain the synchronous 541-prompt bootstrap** strictly as *within-seed conditional prompt uncertainty* (conditioned on the realized training trajectories and single merged `S1`).

### 3.2 Power Analysis (`staleness-closest-work.md` vs. Exact Noncentral $t$)
`staleness-closest-work.md:61-63` approximates `MDE ≈ 2.8 · σ · √(2/n)`, which understates small-$n$ MDE because it uses normal $z$-scores ($2.80$) instead of noncentral-$t$ (`ncp`) and includes an unpaired $\sqrt{2}$ factor. Exact two-sided $\alpha=0.05$, 80%-power MDEs (computed via `scipy.stats.nct`) are:

| $n$ pairs | $df$ | $t_{0.975, df}$ | Noncentrality $\delta_{0.80}$ | Exact MDE / $s_{\text{diff}}$ (paired SD) | Exact MDE / $\sigma_{\text{arm}}$ (if $\rho_{\text{pair}}=0$) | Max $s_{\text{diff}}$ to detect `2.0` pts |
|---:|---:|---:|---:|---:|---:|---:|
| 2 (`P1`) | 1 | 12.706 | 10.356 | $7.323\,s_{\text{diff}}$ | $10.356\,\sigma_{\text{arm}}$ | `0.27` pts |
| **3** | **2** | **4.303** | **5.653** | **$3.264\,s_{\text{diff}}$** | **$4.616\,\sigma_{\text{arm}}$** | **`0.61` pts** |
| **4** | **3** | **3.182** | **4.256** | **$2.128\,s_{\text{diff}}$** | **$3.009\,\sigma_{\text{arm}}$** | **`0.94` pts** |
| **5** | **4** | **2.776** | **3.761** | **$1.682\,s_{\text{diff}}$** | **$2.379\,\sigma_{\text{arm}}$** | **`1.19` pts** |
| 6 | 5 | 2.571 | 3.514 | $1.435\,s_{\text{diff}}$ | $2.029\,\sigma_{\text{arm}}$ | `1.39` pts |
| 9 | 8 | 2.306 | 3.201 | $1.067\,s_{\text{diff}}$ | $1.509\,\sigma_{\text{arm}}$ | `1.87` pts |

**Implications for D3:**
- Even if pairing eliminates half the variance so $s_{\text{diff}} = 1.0\text{–}1.5$ pts, **$n=3$ detects only `3.26–4.90` pts** (and if $\rho_{\text{pair}}=0$ with $\sigma_{\text{arm}} = 1.0\text{–}1.5$, $n=3$ detects `4.62–6.92` pts—nearly double the `2.3–3.4` estimate in `plan-v2.2-amendment.md` line 16!).
- At the **`n=5` cap**, `2.0` pts is detectable at 80% power only if $s_{\text{diff}} \le 1.19$ pts (`3.57` pts if $\rho_{\text{pair}}=0, \sigma_{\text{arm}}=1.5$).
- **Why `P1` ($n=2$, $df=1$) cannot choose $n$:** $\hat{s}_{\text{diff}} / \sigma_{\text{diff}} \sim \sqrt{\chi^2_1}$ has median `0.674`, 25th percentile `0.319`, and 90th percentile `1.645`. A quarter of the time, `P1` underestimates true $\sigma_{\text{diff}}$ by $> 3\times$ (even before accounting for step-48 vs step-144 variance growth). Fix $n=5$ (or $4$) directly from `G0` capacity rather than gating $n$ on `df=1`.

### 3.3 Equivalence Band (`CI_95 ⊆ [-3, +3]`)
- Requiring the **95%** CI to sit inside $[-3, +3]$ tests equivalence at **$\alpha = 0.025$ per tail** (stricter than standard 90%-CI / $\alpha=0.05$ TOST).
- Under a true zero effect ($\Delta = 0$), expected 95% CI half-widths and exact probability $P(\text{CI}_{95} \subseteq [-3, +3])$ (500,000 Monte Carlo draws) are:

| $n$ pairs ($df$) | $s_{\text{diff}} = 1.0$: Expected half-width / Power | $s_{\text{diff}} = 1.5$: Expected half-width / Power | $s_{\text{diff}} = 2.0$: Expected half-width / Power |
|---|---:|---:|---:|
| 3 (`df=2`) | `2.48` pts / **64.2%** | `3.73` pts / **32.4%** | `4.97` pts / **17.2%** |
| 4 (`df=3`) | `1.59` pts / **93.9%** | `2.39` pts / **60.4%** | `3.18` pts / **32.1%** |
| **5 (`df=4`)** | **`1.24` pts / 99.5%** | **`1.86` pts / 82.8%** | **`2.48` pts / 50.8%** |

This quantitatively validates D3's shift toward `n=5` on the endpoints (`k=1, 8`): moving from `n=3` to `n=5` raises true-null equivalence power from **32.4% to 82.8%** at $s_{\text{diff}} = 1.5$ pts (and from **64.2% to 99.5%** at $s_{\text{diff}} = 1.0$ pt), whereas `n=3` routinely fails the `[-3, +3]` band on pure `df=2` width (`4.303 / √3 = 2.484` per unit SD). Also note the priority bug in `d4b6be0:analysis/metrics.py` (§2 D2) so reversals inside `[-3, 0)` are not masked.

### 3.4 Trend Test (`log2(k)`) & Unbalanced Design (`n = (5, 3, 3, 5)`)
- With `x = log2(k) ∈ {0, 1, 2, 3}` (`centered ∈ {-1.5, -0.5, +0.5, +1.5}`):
  - **Balanced `3×4=12` design:** $\sum x_c^2 = 15.0$, $\text{SE}(\hat{\beta}) = \sigma / \sqrt{15} = 0.258\,\sigma$. Notice `staleness-closest-work.md:64` computes `0.7–1.1` pts/doubling using `2.8 / √15`, which assumes `df=10` pooled OLS (`ncp = 3.11`, MDE over `k=1..8` = $3 \times 3.11 \times \sigma/\sqrt{15} = 2.41\,\sigma$). If instead analyzed as **3 within-seed slopes ($df=2$)**, exact 80%-power MDE over `k=1..8` rises to **$4.38\,\sigma_{\text{within-seed}}$** (even *worse* than the 2-arm endpoint contrast because within-seed slope `df=2` has `ncp=5.653`!).
  - **Unbalanced `(5, 3, 3, 5)` design (`16` runs) with seed-fixed-effects OLS** ($\bar{L}_{k,s} = \alpha_s + \beta\log_2 k + \varepsilon_{k,s}$): seeds `1–3` contribute $3 \times 5.0 = 15.0$ and seeds `4–5` (`k=1,8` only) contribute $2 \times 4.5 = 9.0$, giving $\sum (x_{k,s}-\bar{x}_s)^2 = 24.0$ with residual $df = 16 - 5 - 1 = 10$ (assuming homoskedastic i.i.d. within-seed errors and linearity in $\log_2 k$). That cuts $\text{SE}(\hat{\beta})$ by $\sqrt{15/24} = 0.79\times$. Report this alongside the balanced `12`-run check and explicitly test linearity (`k=4` vs `k=8`) since the toy plateaued between `k=4` and `k=8`.

---

## 4. Budget and Deadline Risk Assessment

### 4.1 Compute Budget Reconciliation (`~286 A100-h` remaining)
Using `PLAN-v2.1` §5 (`89–112 A100-h` without `R`), `offline-verification.md` (`74165` `b=8` timing = `68.58 s/step`), `plan-v2.1-74989-review.md` (`17,158 GPU-min = 285h 58m` remaining as of 12/12 07:04 UTC; `74989` 32-prompt `B0` timing = `544.78 s`, `37,108 MiB`), and `v2.2` additions:

| Item | Est. A100-h | Notes / Source |
|---|---:|---|
| `G0` + `MATH` filter overrun | `5–10` | `PLAN-v2.1` (`3–5`) + full `6,947 × 4` filter overrun (`~2–5`) |
| `B0` (`greedy` + `avg@8`, `17,312` completions) | `5–15` | **High uncertainty:** `74989` 32-prompt pass took `544.78 s` at `37,108 MiB` (>90% VRAM); 4 checkpoints × 541 × 8 may exceed `3–6 h` |
| `S1` (`k=1`, `96` steps) | `2–8` | `68.58 s/step` at `b=8` -> `~1.83 h` (`b=8`), `~3.65 h` (`b=16`), `~7.3 h` (`b=32`) |
| `P1` (`4` runs × `48` steps) | `6` | Re-run if `D5` lowers shared LR adds `~6 h` |
| `I1` base (`12` runs × `144` steps) | `33–66` | At `b=8` (`~2.74 h/run`): `~33 h`; at `b=16` (`~5.5 h/run`): `~66 h` (`PLAN-v2.1` provisional: `45–55`); **`b=32` (`~11 h/run`) would cost `~132 h`** |
| **D3 add-on** (`+4` endpoint runs at `n=5`) | **`+11–22`** | `4 × (2.74–5.5 h)` training (`+6.7–8.3 h` evals included in `E` row below) |
| `I2` (`2` runs × `144` steps) | `6–11` | `beta=0.05` + `ReferenceProbe` overhead |
| `E` (`12` runs baseline) + **D3** (`+4` runs) + **D4** (`IF` KL × 9 ckpts) | `31–45` | `20–25 h` base + `~7–8 h` for 4 `D3` runs + `~4–12 h` est. for `D4` `KL_IF` (`TBD at G0`) |
| `G3` clean rerun + `10–20 h` Burst provisioning reserve | `14–26` | `plan-v2.1-74989-review.md` sets `20 A100-h` global failed-provisioning breaker |
| **Projected total (without `R`, `b_S2 in {8, 16}`)** | **`~113–209`** | Fits inside `~286 A100-h` **only if `b_S2 <= 16`**. `b_S2 = 32` (`~11 h/run`) pushes total near/over `~286 h` |

**Budget verdict:** Account hours (`~286 A100-h`) are **feasible** at `b_S2 in {8, 16}` without `R`, **but fragile** if `b_S2 = 32`, if `B0 avg@8` scales linearly from `74989`'s `544.78 s`, or if `D4`'s `KL_IF` pass is slow.

### 4.2 Deadline Risks (`2026-12-12 15:20` -> `2026-12-22 23:59`, 10.3 days left)
1. **Critical-path slippage with `G0` still open:** `G0`, `S1`, `P1`, `I1` (`12–16` runs), `I2`, `B0 avg@8`, and `G3` are all unrun on 12/12, leaving ~7 days to complete GPU campaigns if analysis + `G3` + 8-page report occupy 12/19–12/22. Every serial gate (`G0 -> S1 -> merge -> P1 -> I1`) is exposed to Burst node-provisioning failures (`51` prior attempts, `5,312 s` provisioning loss) and single-job `6 h` queue caps.
2. **Slurm slot concurrency bottleneck:** Completing `~77–120` GPU-hours of `I1 + I2 + E` inside `~72–96` wall-clock hours (`12/15–12/19`) requires sustaining **`>= 2` concurrent A100 jobs** after accounting for queue/requeue losses. Increasing `I1` from `12` to `16` runs (`D3`) plus `D4` eval overhead directly lengthens the critical path if concurrency is `1–2` slots.
3. **Engineering bandwidth diversion (`D10` + `D4` + `cascade-analysis` sync):** Diverting Codex to `D10` CPU toy ablations before `G0`/`S1`/`P1` pass risks delaying the entire GPU pipeline.

---

## 5. Actionable Pre-Freeze Checklist

1. **Freeze `b_S2 in {8, 16}` (avoid `32` unless sec/step is far below `68.58 s` scaled)** and time **one `KL_IF` pass** + verify **`B0 avg@8` VRAM/runtime (`37,108 MiB`, `544.78 s`)** during `G0`/`S1` before committing `D3` `n=5` and full-cadence `D4`.
2. **Apply `D1`–`D5` and `D10` modifications** into one consolidated `docs/plan/PLAN.md` (v2.2) before `P1`, and update `cascade-analysis` (`paired_t`, `h2` `16`-run support, `log2(k)` fixed-effects trend, `KL_if`) before `I1` finishes.
3. **Keep `D10` out of the critical path** until `I1` jobs are queued on Burst, and complete the full read of `Mu-GRPO` (`2605.17570`) in parallel without touching GPU resources.
