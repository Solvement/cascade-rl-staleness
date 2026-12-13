# Independent Design Candidate Review: Fixed `1,922` Math Pool & `b_S2 = 8` (`e345`)

**Scope:** Read-only Google review of an alternative design candidate after the frozen base-model `MATH` filter missed `>= 3,000` (`1,214 / 552 / 566 / 804 / 3,811` across `0–4/4` on `6,947` deduplicated training prompts -> **`1,922`** eligible in `(0, 1)`; `val 200` and `KL 256` non-overlapping). No owner decision is made; no tolerance relaxation or re-filtering; no raw responses, HPC, or running jobs touched; local commit only on `review-plan-rl`.  
**Frozen baselines checked:** `main@9c8c4f2:docs/plan/PLAN.md` (`PLAN v2.2`), `f5f43d8`, `launch-contract.md`, `docs/reviews/plan-v1-review.md`, `plan-v2-review.md`, `balanced-68bf0b7-review.md`, `p1-math-audit-20261212-review.md`, `s1-ckpt8-resume-gate-review.md`, and `e0-rl-stack@acc6fc6` (`cascade/filter_math.py`, `hpc/verify_filter.py`, `cascade/data.py`, `cascade/train.py`, `hpc/submit.sh`).

---

## 1. Original Purpose of the `>= 3,000` Gate & Failure Diagnosis

1. **Why `>= 3,000` existed (`plan-v1-review.md` L63, `plan-v2-review.md` L58–59 & L84, `PLAN v2.2` L82 & L190):**
   - **Preventing multi-epoch repetition under larger provisional batches:** `PLAN v2` (`f5f43d8`) and `v2.2` initially allowed `b_S2 in {8, 16, 32}` (and up to `160` steps). At `b = 16` (`144` steps = `2,304` prompts) or `b = 32` (`4,608–5,120` prompts), a pool below `3,000` forces intra-run epoch wrapping and repeated prompt exposure across `I1`.
   - **Protecting GRPO active-group gradient density:** Restricting `4`-sample base pass rates to `{1, 2, 3}/4` eliminates all-0 (`1,214`) and all-4 (`3,811`) prompts whose within-group `std = 0` yields zero GRPO gradient (`active_groups`).
2. **Outcome under the frozen protocol:**
   - **Original `G0` filter gate FAILED (`1,922 < 3,000`):** `acc6fc6:hpc/verify_filter.py:249` explicitly blocks Stage-2 (`kept_rows < 3000`), and `PLAN v2.2` L194 prohibits launching until capacity, yield, and budget reconcile.
   - **Cause & integrity rule:** Not a decontamination issue (`200` val / `256` KL disjoint from `6,947`), but high base mastery (**`3,811 / 6,947 = 54.86%` already solved `4/4`**). Neither relaxing the filter rule post-hoc (`0/4` or `4/4` admission) nor re-running the filter to mask the failure is permitted; adopting `1,922` requires an explicit pre-math-training protocol revision recording the missed `3,000` gate (`M7`, `PLAN.md` L181).

---

## 2. Verification of the Candidate Design (`1,922` + `b_S2 = 8` + Balanced `5/5/5/5` + `R` + `I2`)

### 2.1 Pool Sufficiency, Sampling Order, `P1`/Diagnostic Overlaps & `R` Separation
- **Without-replacement guarantee at `b_S2 = 8`:** Each `144`-step Stage-2 run consumes **`144 x 8 = 1,152`** prompts (**`59.94%`** of `1,922`). In `acc6fc6:cascade/train.py:34–59, 141–143`, `epoch_block = prompts_per_update * max(STALENESS) = 8 x 8 = 64` gives `complete_prompts = (1922 // 64) x 64 = 1,920 >= 1,152`. Every `I1` arm (`k in {1, 2, 4, 8}`) and `I2` consumes the **exact first `18` of `30` disjoint 64-prompt blocks (`1,152` unique prompts)** under a common per-seed `torch.randperm(1922)`, strictly within epoch 0 with zero intra-run prompt repetition (`reuse = 1`). By contrast, `b_S2 = 16` (`2,304 > 1,922`) or `32` (`4,608`) would wrap across epochs.
- **`P1`, diagnostics, and cross-seed `I1` overlaps:**
  - Across different seeds (`P1` seeds `101–102` using `48 x 8 = 384` prompts; `I1` seeds `1–5` using `1,152` prompts each; `G0` `k=8` 16-step diagnostic using `128` prompts), separate random permutations over the same `1,922` pool naturally overlap in prompt IDs (~`230` expected prompts between an `I1` seed and a `P1` seed, ~`690` between two `I1` seeds).
  - Because `P1` only selects shared `LR` and `G_P1`, all `k in {1, 2, 4, 8}` within a seed compare **identical** `1,152`-prompt streams, and held-out progress/forgetting/KL are measured exclusively on disjoint `MATH-500` (`500`), `IFEval` (`541`), `val` (`200`), and `KL` (`256`) banks, cross-seed prompt overlap on the training split does not leak test targets. Still, `P1` trajectories must never be reused as `I1` runs, and if the owner strictly wanted `P1` (`2 x 384`) disjoint from `I1`, remaining `1,154` (`1,152` floored by `64`) would leave only a `2`-prompt buffer—not recommended unless explicitly demanded.
- **Distinguishing intentional repetition in `R`:** `R` (`k=8, --repeat, seeds 1–2, 144` updates) draws only `18` fresh `b=8` batches = **`144` unique prompts (`7.49%` of `1,922`)** and intentionally repeats each batch `8` times (`reuse = 1..8`, `1,152` completions), cleanly preserving `R`'s joint repetition + `1/8`-coverage contrast against `I1` (`1,152` prompts, `reuse = 1`) without confounding `I1` via pool exhaustion.

### 2.2 Zero-Variance-Group Risk & Inference Boundary
- **Heightened post-`S1` zero-variance-group risk at `b_S2 = 8`:**
  - The `1,922` pool was selected by frozen base `Qwen3-1.7B` (`D9`), containing `552` (`28.7%`) `1/4`, `566` (`29.4%`) `2/4`, and `804` (`41.8%`) `3/4` prompts. After `S1` IF-RL (strengthening `\boxed{}` formatting & instruction following), reloaded `pi_1` may saturate many `3/4` prompts to `8/8` (or lose some `1/4` to `0/8`).
  - With `b_S2 = 8` (only `8` prompt groups per optimizer step), elevated `frac_reward_zero_std` reduces effective `active_groups` below `8`, raising step-to-step gradient variance and risking slow early math gain (`< +3 pp` at `P1` step `48`). **No re-filtering is allowed**, so `G0` `k=8` (`16` steps) and `P1` (`48` steps) must empirically check `pi_1` `active_groups` / `frac_reward_zero_std` (`D9`).
- **Scientific inference scope:** Findings from the candidate design remain strictly conditional on (i) the base-model `(0, 1)` filtered `1,922`-prompt math sub-distribution (not raw `hendrycks_math`, where `54.86%` are base-saturated), (ii) single reloaded `pi_1` and fixed `b_S2 = 8`, and (iii) transparent disclosure in the report (`M7`) that `>= 3,000` failed and the study pivoted pre-Stage-2 to fixed `1,922` + `b_S2 = 8`.

### 2.3 Hard Code & Contract Conflicts Found Locally
1. **`acc6fc6:hpc/verify_filter.py:249` (Hard blocker):** Rejects any run whenever `kept_rows < 3000`. Must be replaced by an explicit revised check (recording `kept_rows = 1922 < 3000`, tying the `1,922`-prompt `summary.json` / `output_sha256`, enforcing `steps * batch <= 1920 <= kept_rows`, and hard-locking `batch == 8` so `b >= 16` cannot slip in and wrap epochs).
2. **`acc6fc6` vs `68bf0b7` balanced matrix sync (Ongoing blocker from prior review):** `acc6fc6:cascade/protocol.py` still enforces `5/3/3/5` (`design()`), `submit.sh:34` rejects `k in {2,4}` with `seeds 4–5`, and `b_S2` (`{8, 16}`) is not yet frozen to `{8}`. `cascade-analysis@68bf0b7` requires no structural change for `batch=8` balanced runs once `stage2_protocol` (`design="balanced", cut_level=0, i1_seeds=[1..5], i1_counts=[5,5,5,5], i2_count=2, r_count=2, if_cadence, frozen_at_ns`) is emitted.
3. **Budget & open `G0` blockers:** Fixing `b_S2 = 8` favors the `12/18` deadline and `~286 A100-h` cap (`~66–72` training GPU-h for `24` 144-step runs at `68.58 s/step` plus evals/KL), **but** `S1` completion/merge/`+5` gate, `checkpoint-8` resume/exit fix (`ce0b45d`), `k=8` 40 GB VRAM/50-sample math audit (`68da668`), `v3` KL bank, and `B0 avg@8` remain unverified live prerequisites.

---

## 3. Side-by-Side Comparison: Fixed `1,922` (`b_S2 = 8`) vs. Keeping `>= 3,000` via Pool Expansion

| Criterion | Candidate: Fixed `1,922` Pool + `b_S2 = 8` | Alternative: Keep `>= 3,000` & Expand Pool (`>= +1,078` kept rows) |
| --- | --- | --- |
| **Data hygiene & leak risk** | Clean: uses already decontaminated `6,947` (`val 200`, `KL 256`, `IFEval/IFBench/MATH-500` disjoint). Zero external mix. | Must source external math prompts (competition sets risk heavy `0/4` at 1.7B non-thinking per `plan-v1-review.md` L63; admitting `0/4` or `4/4` dilutes GRPO gradients), re-run full dedup, and re-audit `score_math`. |
| **Timeline & compute (`12/22` due)** | High fit: zero filter delay; `b=8` fits `24` balanced runs within `286 A100-h` and `12/18` window if concurrency `>= 2`. | High schedule risk: filtering `~4,000–6,000` extra prompts `x 4` at `27.7%` yield plus new dedup/audits stalls `P1`/`I1` and consumes GPU budget. |
| **Intra-run repetition / `R` validity** | Zero intra-run repeat (`1,152 <= 1,920`); `R` (`144` prompts, `reuse=1..8`) stays strictly separated. | Keeps room for `b=16` (`2,304 <= 3,000`) if `b=8` stalls, at `2x` training GPU cost (`~5.5 h/run` vs `~2.74 h/run`). |
| **Key fragility** | No fallback to `b >= 16` without intra-run wrapping; vulnerable if post-`S1` `pi_1` saturates `3/4` (`41.8%`) leaving thin `active_groups` at `b=8`. | Schedule slippage risking inability to finish `24` balanced runs + `I2`/`R`/`B0`/`G3` by `12/22`; cross-dataset difficulty/template shift. |

---

## 4. Minimal Verification Conditions if the Owner Approves Candidate (`1,922` + `b_S2 = 8`)

1. **Written spec revision & code alignment (`P1` prerequisite):** Record the missed `>= 3,000` gate (`1214/552/566/804/3811`, `1922`) honestly in `PLAN.md` (`M7`), freeze `batch = 8` (removing `16`/`32`), update `hpc/verify_filter.py` to enforce the pinned `1,922` manifest + `steps * batch <= complete_prompts` + explicit revised flag (not silent `>= 1922`), and sync `acc6fc6` balanced `stage2_protocol` (`design="balanced", i1_seeds=[1..5], ...`) + `submit.sh`.
2. **Pre-`P1` empirical checks on `b_S2 = 8`:** Complete `S1` `96` steps + `ce0b45d` clean resume/exit fix + merged `pi_1` (`merge.json` drift `<= 0.001`, `IFEval >= +5`, `ReferenceProbe`); run `G0` `k=8` `16`-step (`128`-prompt) math run on `1,922` at `b_S2 = 8` confirming `<= 36,864 MiB` (`>= 10%` VRAM headroom), `complete_prompts = 1920`, `DAPO`/group/lag `0..7` integrity, empirical `pi_1` `active_groups` (`frac_reward_zero_std`), and sealed-then-unblinded `50`-sample math audit (`68da668`), plus `v3` dual KL bank & balanced `24`-run `sacct` closure.
3. **`P1` falsification check (`G1` at step `48`):** Launch `P1` (`b_S2 = 8, k in {1,8}, seeds 101–102`) directly testing whether `1,922` + `b=8` achieves `>= +3 pp` MATH-500 gain without `k=8` collapse before freezing `shared_lr`, `G_P1`, and launching `I1`.
