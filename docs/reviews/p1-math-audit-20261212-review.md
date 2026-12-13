# Independent Research Review: `p1-math-audit-20261212.md`

**Reviewed artifact:** `research notes (not in repo)` (SHA-256 verified: `f7296b53cc2a92a9849b134ecc494b4c57ee31b8160a32840b9275a91785810d`).  
**Reference baseline:** `main@9c8c4f2:docs/plan/PLAN.md` (merged `v2.2`), `launch-contract.md`, prior G0/S1/v2.2 reviews (`docs/reviews/plan-v2.1-review.md`, `plan-v2.1-74989-review.md`, `plan-v2.2-review.md`, `balanced-68bf0b7-review.md`), `e0-rl-stack@acc6fc6` frozen verifier source (`cascade/if_adapter.py`, `cascade/rewards.py`, `cascade/evaluate.py`), and item-6 `e297` balanced authorization (`k=1/2/4/8 x 5`, `H2` 20 rows, `I2`/`R` x 2).  
**Scope:** Local frozen materials only; no access to other workspaces, raw outputs, unblinded data, HPC/OOD, or running jobs; no guard re-audit, no live launch authorization, no push.

---

## 1. Verdict

**APPROVE WITH 3 PROTOCOL CLARIFICATIONS (Ready to freeze as pre-P1 math audit procedure; execution awaits real `pi_1` + `k=8` 2-wave MATH runs).**

The draft correctly isolates the sampling universe, enforces SHA-256 deterministic group-level blinding, forbids score-based cherry-picking, separates mathematical correctness from formatting/indeterminate cases, preserves original `S1` rules, and cleanly distinguishes pre-`P1` gates from `P1`-dependent `I1` freezes.

---

## 2. Specific Rulings

### 2.1 Sampling Universe: `k=8` Two-Wave Training vs. Base-Model `MATH` Filter
- **Ruling:** The primary `50`-sample `G0` math reward audit **must** draw from the **actual first two generated waves (`16` optimizer updates) of `k=8` math training at the candidate Stage-2 batch size `b_S2`** — **never** from the `6,947 x 4` base-model filter, evaluation panels, old diagnostics, or resumed duplicate rows.
- **Why (aligned with `PLAN v2.2 §5.2` & `launch-contract.md`):**
  1. `G0` explicitly pairs two separate obligations: certifying filter yield (`>= 3,000` eligible prompts after holdout reservation and deduplication) and auditing **live training reward quality** (`50` rollout samples per verifier plus invalid/incorrect response audit) under real `2048`-token Stage-2 length, `MATH_filtered` prompts, and `k=8` rollout groups.
  2. Mixing `6,947 x 4` filter samples with `k=8` rollout samples would conflate unfiltered base completions with filtered RL training groups and conceal late-wave truncation or `DAPO` group-reward anomalies. If a separate audit of `filter_math.py` is ever desired, it must be logged separately as a filter-only audit and never substituted for the training `G0` gate.
- **Clarification 1 (add before running):** Specify that the audited `k=8` two-wave diagnostic uses the intended Stage-2 template and `MATH_filtered` stream on reloaded `pi_1` (or if an unmerged pre-`pi_1` capacity run is audited first, confirm reward behavior again once `pi_1` launches), and require complete `16`-step wave coverage (`8` responses/group, no torn updates; if fewer than `50` complete groups exist due to an abort, audit all available unique groups and record the deficit).

### 2.2 Blinding, Indeterminate Cases, and Model vs. Human Labeling
- **Approved blinding & lockbox workflow:** Deterministic selection via ascending `SHA-256("math-audit-20261212/{group_id}/{exposure_id}")` (one per group, then first `50` unique groups) avoids post-hoc selection bias. Keeping training `reward`, parser outputs (`last_boxed` / `verify`), `run_id`, `step`, `group_id`, and `exposure_id` hidden until the audit verdicts + blind-bundle digest are sealed prevents hindsight leakage.
- **Handling `indeterminate` and format sensitivity (`acc6fc6:cascade/rewards.py` context):**
  - Frozen `acc6fc6:cascade/rewards.py:52-77` extracts only the final `\boxed{...}` / `\fbox{...}` and returns `[]` (`0.0`) whenever `\boxed{}` is absent, input exceeds `512` chars (`_MAX_MATH_CHARS`), or `math_verify` hits `_MATH_TIMEOUT = 5`.
  - Therefore the draft rightly distinguishes **mathematical correctness**, **indeterminate / suspect reference**, **truncation**, and **prescribed `\boxed{}` format noncompliance** without collapsing `indeterminate` into `incorrect` or silently dropping samples.
  - At unblinding, report **all `50` audited items** alongside dual metrics: (a) full-`50` disposition breakdown (`decidable` vs `indeterminate` by cause + deterministic replay check), and (b) agreement and `2x2` confusion matrix on the `decidable` subset, explicitly separating expected negative rewards (model omitted `\boxed{}` or truncated at `2048`) from systemic verifier bugs.
- **Clarification 2 (labeling & escalation threshold):**
  - In all logs, G0 notes, and any paper text, designate this check explicitly as an **independent model/LLM blinded audit** — **never** refer to model auditing as human annotation (`PLAN.md` §5.2's "hand-checked" wording must reflect actual human verification if reported as human).
  - Pre-register an escalation stop rule: if systemic verifier bugs or pervasive unparseable/indeterminate cases exceed a pre-set threshold (e.g., `>= 5/50` systemic misgrades or `score_math` parser anomalies altering group signal), escalate to the research lead to block `P1` rather than merely listing a limitation.

### 2.3 Impact of the `S1` Postscript Rule Discrepancy (`verify_postscript`)
- **What frozen materials show:** `p1-math-audit-20261212.md` reports on `S1`'s first `8` steps (`64` groups, `512` responses): `49/50` agreement on blinded `IF` audit, exact `512/512` deterministic replay under the original training rule, and a post-hoc sensitivity test where replacing only the postscript rule flips `15/16` responses in `2` groups from `0` to `1` and shifts active (non-zero-variance) groups from `20` to `19`. Freezing `acc6fc6:cascade/if_adapter.py:96-98` confirms `verify_postscript` matches `(?:^|\n)[ \t]*{marker}[ \t]*\S[^\n]*$` (single-line tail without trailing newline), whereas formal evaluation in `acc6fc6:cascade/evaluate.py` calls the independent `cascade/ifevalg` `IFEvalG` strict scorer directly.
- **Impact on `S1` acceptance and downstream experiments:**
  1. **Keeping the original `S1` rule is valid and preferable:** `S1` serves solely to produce one shared, merged, reloaded policy `pi_1` (`PLAN v2.2` P7). Because every downstream arm (`k=1/2/4/8`, `I2`, `R`) starts from that identical `pi_1`, the postscript nuance during `S1` does not bias Stage-2 comparisons across `k`. Moreover, `2` of `64` groups (reducing active groups only from `20` to `19`, slightly increasing within-group variance) is minor and the training run replayed `512/512` identically under frozen code. Switching rules mid-run breaks job consistency, while restarting `S1` burns scarce budget and wall clock toward `12/22`.
  2. **Gate independence:** `S1`'s `+5` strict `IFEval` acceptance gate runs via `cascade.evaluate` (`IFEvalG`), which does **not** use `if_adapter.verify_postscript`.
  3. **Known vs. pending impact:** This discrepancy does **not** certify `S1` completion (nor `checkpoint-8` resume, `+5` gate, or `merge` drift); report the `49/50` replay + `15/16` (`20 -> 19` active groups) sensitivity transparently as a documented limitation while keeping the original `S1` configuration.

### 2.4 Pre-`P1` Runtime Gates vs. Post-`P1` `I1` Freezes (No Circular Pre-Conditions)

| Stage Gate | Concrete Requirements | Can Wait Until After `P1`? |
| --- | --- | --- |
| **Pre-`P1` (`G0` + `S1`)** | 1. Finish `S1` (`96` steps), prove real **`checkpoint-8` resume equivalence** (no lost/duplicated steps, intact sampler/RNG state), merge & reload `pi_1`, verify `merge.json` drift (`<= 0.001`), pass **`IFEval >= +5` strict** over Qwen3-1.7B, and pass live `ReferenceProbe` on `pi_1`.<br>2. Finish full `6,947 x 4` `MATH` filter, report processed vs eligible (`>= 3,000`) vs holdout dedup overlaps.<br>3. Run `k=8` math 2 waves (`16` updates) at candidate `b_S2 in {8, 16}`: prove 40 GB `sleep/wake` VRAM `>= 10%` headroom (`<= 36,864 MiB`), group integrity (`8`/group), `DAPO` step-0 invariance, lag `0..7` ratios, freeze `b_S2`, and complete the **sealed-then-unblinded 50-sample math audit**.<br>4. Build shared `v3` dual-domain KL bank on reloaded `pi_1`, verify step-0 `KL=0`, time single `KL_if` + `B0 avg@8` VRAM/runtime, predeclare `if_cadence` (`full` vs `sparse`), sync balanced `e0-rl-stack` protocol (`design="balanced", cut_level=0, i1_seeds=[1..5], if_cadence, frozen_at_ns`), and reconcile `sacct` budget for the `e297` (`20 I1 + 2 I2 + 2 R`) schedule. | **NO — mandatory before `P1` launch.** |
| **Post-`P1` (`G1` -> `I1` Freeze)** | 1. Verify `P1` 4 runs (`k in {1,8} x seeds {101,102}`, step `48`) complete without collapse and reach mean math gain `>= +3` (else apply shared-LR rule `5e-6`/`2e-5` and rerun `P1`).<br>2. Freeze final **`shared_lr`** across all Stage-2 arms.<br>3. Compute **`G_P1 = floor_0.1(min(mean_gain_48))`** and five `grid_pp` targets (`20%..100%`).<br>4. Confirm `budget_ok=true`, record `frozen_at_ns`, lock `stage2_protocol` (`protocol_id`), and freeze the `I1`/`I2`/`R` matrix (`P1` never resizes `n`). | **YES — outputs of `P1`; must NOT be demanded before `P1` starts.** |

- **Clarification 3 (explicit check for `e297` capacity reconciliation):** Before launching `I1`, reconcile Burst GPU-hours and wall-clock concurrency specifically for the `e297` balanced matrix (`20 I1 + 2 I2 + 2 R` = `24` 144-step runs, `+4` `I1` runs + `2` `R` runs compared to `PLAN.md` v2.2's `16`-run budget table).

---

## 3. Known Facts vs. Unverified Pending Evidence

- **Observed / Known from frozen local artifacts:**
  - `S1` formal job completed steps `1–8` (`64` groups, `512` responses) and saved `checkpoint-8`; reported first-8-step memory peaks: `17012 MiB` (1s GPU poll), `17.56 GiB` (allocator peak), `18.22 GiB` (reserved peak).
  - First-8-step `50`-sample blinded `IF` model audit matched training rewards on `49/50`; `512/512` replayed cleanly under the original rule; swapping only `verify_postscript` shifted `15/16` completions across `2` groups (`0 -> 1`) and `20 -> 19` active groups.
  - Frozen `acc6fc6` separates training `if_adapter.py` from `evaluate.py` (`IFEvalG` formal eval) and enforces `\boxed{}` / `512`-char / `5s` bounds in `rewards.py:score_math`.
- **Unverified / Pending live evidence (do NOT extrapolate from S1 steps 1–8):**
  - `S1` full `96` updates, real `checkpoint-8` resume parity, merged/reloaded `pi_1` drift & `>= +5` `IFEval` lift, and live `ReferenceProbe`.
  - Real `MATH` `6,947 x 4` eligible yield (`>= 3,000`) and overlaps.
  - Real `k=8` 2-wave (`16`-step) math VRAM/speed/DAPO trace at `b_S2`, plus real `50`-sample math model-audit results.
  - Real `pi_1` `v3` dual KL bank, single-pass `KL_if` timing, `B0 avg@8` VRAM/timing, and `e297` `sacct` schedule closure.
