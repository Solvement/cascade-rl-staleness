# Independent Review: Project3 Protocol Amendment v2.1 (`PLAN-v2.1.md`)

**Reviewer:** Antigravity (Gemini 4 Hydrogen, XHigh)  
**Date:** 2026-12-11  
**Reviewed artifact:** `docs/plan/PLAN-v2.1.md` (verbatim copy of `PLAN-v2.1.md`, SHA-256 `DD1FB9A5CF9A9B864B1767EAE3B3502B97F7CC46BE7FAA1BB709202543338637`), overriding `main` `f5f43d8` (`docs/plan/PLAN.md` v2) following `8e74703` and `c24f522`.  
**Scope:** Protocol audit only (no code edits, compute jobs, or pushes).

---

## 1. Concise Phase Verdicts

| Scope | Verdict | Gate / Freeze Timing |
|---|---|---|
| **Offline synthetic analysis** (`§4`: matched gain, `H1`, `H2`, `I2`) | **GO** | **No missing details block synthetic tests.** All remaining freezes below apply **before live launches**, not before offline synthetic testing. |
| **`B0`** (8B unified non-thinking baseline) | **GO** *(with pre-launch config & budget check)* | Freeze exact `Nemotron-Cascade-8B/evaluation/` template/max-tokens/stop rules and cost the 17,312-completion `avg@8` run against `sacct` **before launching the full `avg@8` sweep**. |
| **`S1` / `P1`** (Stage-1 IF-RL, merge, 48-step pilot `G1`) | **GO for `G0` -> freeze 2 items before `S1`/`P1` launch** | Freeze `S1` hyperparameters (`b_S1`, `N_S1`, LR, max length) and clarify `G1`'s small-forgetting advance criterion **before launching `S1`/`P1`**; verify `G0` group-ID intactness and runtime checks first. |
| **`I1` / `I2` / `R`** (144-step sweeps) | **GO** *(conditional on `G0` + `G1`, freeze 3 launch items)* | Re-state the deterministic collapse criterion, freeze `I2`'s `use_bias_correction_kl` implementation choice, and include excluded `B0 avg@8` + filter + `G3` rerun hours in the `sacct` check **before launching `I1`/`I2`/`R`**. |

Overall, `PLAN-v2.1.md` resolves every major mathematical and statistical flaw from `c24f522`: `48`/`144`-step alignment to `k=8`, clean separation of `P1` seeds (`101, 102`) from `I1` (`1, 2, 3`), intact `R` budget/coverage semantics (`18` batches × `8` iterations = `144` steps), `S1` merge + post-update `disable_adapter()` checks, `G0` `dapo` invariance & wave-trace verification, `H1` synchronous prompt-ID bootstrap + `df=2` reporting, and `H2` `R^2 >= 0.60` + leave-one-$k$-out RMSE contract.

---

## 2. Material Residual Issues by Scope

### 2.1 Offline Synthetic Analysis (`§4`) — **GO (No Protocol Blockers)**
- **Ready to implement and test immediately.** Upward-crossing interpolation over `[0, g_shared_max]` (`>= 3` pts, `20%–100%`), `H1` paired `df=2` interval + synchronous `541`-prompt bootstrap, and `H2` 12-run OLS (`x` vs `x + log2(k)` vs training-fold mean) with pooled leave-one-$k$-out RMSE and `KL=0` edge handling are completely specified.
- **Minor synthetic-harness precision (non-blocking, keep consistent with training logs):**
  - `§4` Line 35 defines `H2` predictor `x` as forward KL *"averaged over active tokens"* (`mean_kl_per_token`), whereas `v2` (`f5f43d8` Line 42) wrote *"summed over tokens"*. Since the `1,024` cached `S1` responses are identical across runs, both differ by one constant scalar (same OLS $R^2$ and RMSE); simply log both in the KL evaluator so `x` matches Line 35 directly.
  - Line 33's conditional prompt bootstrap resamples the `541` IFEval prompt IDs while holding the `MATH-500` crossing weights fixed—explicitly annotate that conditioning in the synthetic test docstring (no change needed to pass synthetic tests).

### 2.2 `B0` (8B Baseline) — **GO (Two Launch-Time Items)**
- **Freeze before full `17,312`-completion launch (not a protocol blocker for synthetic tests):**
  1. **Author IF evaluation config (`Line 23`):** `PLAN-v2.1` rightly upgrades `B0` primary to `avg@8` across all 4 unified 8B checkpoints (`70.8 / 50.1 / 90.4 / 92.1`). Before running `17,312` completions, check `nvidia/Nemotron-Cascade-8B/evaluation/` (chat template, system prompt, `max_tokens`, stop rules, and whether NVIDIA's IF numbers used greedy or `T=0.6, top_p=0.95`) so `B0` does not spend 3–6 A100-h under the wrong template.
  2. **Budget omission (`Line 41`):** `§5` lists `B0 greedy 2–3` in the `97–122` (`89–112`) total and explicitly excludes *"B0 sampling beyond greedy"*. Ensure the `17,312`-completion timing estimate is explicitly added against remaining `sacct` hours before committing `B0` + `I1` + `R`.
- **Runtime measurement:** Actual 8B tokens/s, KV-cache concurrency on 40 GB A100, and truncation rate on the `B0` timing subset.

### 2.3 `S1` / `P1` (`G1`) — **Freeze 2 Launch Specs + Verify `G0` Code/Runtime Before Launch**
- **Missing launch details (must freeze before launching `S1`/`P1`, NOT before synthetic tests):**
  1. **Unpinned `S1` training hyperparameters (`Lines 9, 25`):** Line 25 requires *"Predeclare a single S1 endpoint before training"*, but `PLAN-v2.1` (and `v2`) omits `S1`'s batch size `b_S1`, optimizer update count `N_S1`, LR/warmup, and `max_completion_length` (`2,048` vs shorter for IF). Freeze these before starting `S1`.
  2. **`G1` small-forgetting advance criterion (`Lines 25, 27`):** Line 25 defines a *"useful pilot signal"* as `>= +3` MATH-500 **and** `>= 3` IFEval loss in the same arm, and requires *"both arms to have positive mean math gain to advance directly"*, while Line 27 states *"If math learns but forgetting is small, retain the original math question"*. Explicitly unify this decision rule before `P1` runs: e.g., **advance directly to `I1` whenever both arms achieve `>= +3` MATH-500 gain (and no collapse), even if IFEval loss at step 48 is `< 3` pts** (testing `H0` vs `H1` at `144` steps), and reserve diagnosis/fallback triggers for `< +3` math gain or collapse.
- **Code/protocol check at `G0` (before `S1`/`P1`):**
  - **Group-ID preservation (`Line 7` vs TRL `GRPOTrainer`):** Line 7 requires *"Keep group IDs intact"* and *"process k disjoint sets of b groups, one update each"*. Stock TRL `GRPOTrainer._prepare_inputs` runs `shuffle_sequence_dict(generation_batch)` across *individual completions* of the entire `k`-wave (`8kb` rows) before `split_tensor_dict`. During `G0`'s two-wave trace (`Line 17`), confirm whether the installed trainer preserves group IDs inside each mini-batch of `b` groups (or adjust the split/shuffle to permute prompt groups, not rows within groups).
- **Runtime measurements (`G0`/`S1`/`P1`):**
  - `sacct` remaining hours & Burst concurrent single-GPU job slots; `MATH` `(0,1)` filter yield (`>= 3,000` prompts after reserving `200 + 256` holdouts); `dapo` step-0 invariance across `k=1` vs `k=8`, `scale_rewards="group"`, IS ratios at lag `0`/`7`, and 40 GB `sleep/wake` peak VRAM across `8kb`-completion waves; `S1` `>= +5` strict IFEval gain over base; and `P1` step-48 math/IF deltas (plus `Skywork-0.6B` fit check *only if* `P1` fails math learning).

### 2.4 `I1` / `I2` / `R` — **Conditional GO (Freeze 3 Launch Details Before Sweeps)**
- **Missing launch details (freeze before `I1`/`I2`/`R` launches, NOT before synthetic tests):**
  1. **Quantitative collapse definition (`Line 31`):** `PLAN-v2.1` invokes *"failed or collapsed arm"* in `§4`, but drops `v2`'s numeric definition (`reward < 50% of peak for 20 steps`, `f5f43d8` Line 45). Freeze the exact deterministic rule (e.g., job crash/NaN, or rolling training reward `< 50%` of run peak for `20` consecutive updates, or run max MATH-500 gain `<= 0`) before `I1` starts.
  2. **`I2` bias-correction choice (`Line 37`):** Freeze whether installed TRL runs `use_bias_correction_kl=True` natively or uses a tested equivalent (`Line 17`/`37`) before `I2` launches, and record in the analysis plan that `I2` (`2` seeds `1, 2`) is reported as paired seed differences rather than a `df=2` $t$-test.
  3. **Budget accounting (`Line 41`):** `§5` (`97–122h` with `R` / `89–112h` without `R`) explicitly excludes **`B0 avg@8` (`~3–6h`)**, **any `4-sample MATH filter` cost above `G0 3–5h` (`~2–4h`)**, **provisioning/retry overhead**, and **`G3` clean-checkout rerun (`~4h`)**—roughly **`10–15` excluded A100-h**. Re-total at `G0` against `sacct` before committing `R` (keep `R` cut-first if remaining balance minus reserve is below `~125h`).

---

## 3. Protocol Blockers vs. Runtime Measurements Summary

- **Protocol blockers before offline synthetic tests:** **None.**
- **Protocol blockers to freeze before live launches (`B0` / `S1` / `P1` / `I1`–`I2`–`R`):**
  1. `B0` IF template/decoding verification (`Nemotron-Cascade-8B/evaluation/`) and `avg@8` budget inclusion (`before B0 avg@8`).
  2. `S1` fixed endpoint hyperparameters (`b_S1`, `N_S1`, LR, length) and unified `G1` advance rule (`math >= +3` advances even if step-48 forgetting `< 3`) (`before S1/P1`).
  3. `G0` verification that mini-batch splitting keeps prompt-group IDs intact (`Line 7` vs TRL `shuffle_sequence_dict`) (`before P1`).
  4. Deterministic collapse definition (`Line 31`), `I2` `use_bias_correction_kl` implementation choice (`Line 37`), and full `sacct` budget reconciliation including `B0 avg@8` + filter + `G3` (`before I1/I2/R`).
- **Pure runtime measurements (settled empirically at `G0`/`B0`/`G1`, not plan flaws):**
  - Remaining `cs_gy_6923-2026fa` Slurm hours and concurrent job limit; `b` and `N=144` sec/step; 40 GB `sleep/wake` peak VRAM on `k=8` waves; `dapo` step-0 invariance & lag `0`/`7` IS ratios; `MATH` `(0,1)` filter count (`>= 3,000`); `S1` `>= +5` IFEval lift; `P1` 48-step math/IF shifts; and `B0` 8B throughput/truncations.
