# Independent Pre-P1 Gate Review: `checkpoint-8` Resume Divergence & Exit Failure

**Scope:** Read-only Google research audit on `review-plan-rl` assessing how the observed independent `checkpoint-8` resume test affects pre-`P1` gating. No engineering troubleshooting, no log/response inspection, no HPC/job actions, no tolerance relaxation, and no push.  
**Frozen baselines checked:** `main@9c8c4f2:docs/plan/PLAN.md` (`PLAN v2.2`), `launch-contract.md`, `68da668:docs/reviews/p1-math-audit-20261212-review.md`, `docs/reviews/plan-v2.1-74989-review.md`, and `e0-rl-stack@acc6fc6` (`cascade/train.py`, `cascade/provenance.py`, `tests/test_train.py`).

---

## 1. Gate Verdict

- **Overall pre-`P1` resume & exit readiness:** **FAIL / HOLD (blocks claiming `G0` resume pass and blocks `P1` launch authorization).**
- **Running formal `S1` (`96` steps, uninterrupted):** **DO NOT INTERRUPT / KEEP RUNNING; final acceptance remains contingent on completing all `96` steps cleanly (`complete`), passing `merge.json` drift checks, `ReferenceProbe`, and `+5` strict `IFEval`, plus all other pre-`P1` `G0` gates (`68da668`).**
- **Mandatory integrity rules:**
  1. Do **not** reclassify the `FAILED` post-save CUDA-free crash as passed just because `checkpoint-8` / step-16 artifacts exist.
  2. Do **not** relax tolerances post-hoc to excuse the step-9 `5.22e-8` `grad_norm` delta, step `10–16` `240/512` text divergences, `21/512` reward divergences, or step-16 model/optimizer mismatch before measuring continuous-run repeatability.
  3. The uninterrupted formal `S1` is unaffected by this isolated test; however, the study cannot treat `checkpoint-8` recovery (or Stage-2 wave-boundary resume under bounded requeue) as validated until an independent control passes.

---

## 2. Verbatim Origins of Existing Hard Requirements

1. **`PLAN v2.2` (`9c8c4f2:docs/plan/PLAN.md`):**
   - **L192 (`§5.2 Gates -> G0`):** *"two complete waves traced on realized traces: group integrity, sample identities, restart with no duplicate or lost updates;"*
   - **L80 (`§2.2 Decisions -> Updates`):** *"Checkpoint every 8 updates at complete wave boundaries, no partial waves."*
   - **L191 / L193 (`§5.2 Gates -> G0`):** Uses explicit prior repeatability floors (*"within the measured repeatability floor"* for DAPO; *"max(0.001, 3x the largest repeat difference on the identical frozen path)"* for `S1` reference) rather than post-hoc threshold relaxation.
2. **`launch-contract.md`:**
   - **L21 (`Failure and analysis`):** *"A crash without recovery, nonfinite training state or missing required data is a separate failure. Deduplicate exact resumed steps and reject conflicting duplicates."*
   - **L13 (`G0 and pilot`):** Requires verified realized traces, DAPO invariance, reference checks, and reconciled capacity/data/budget before advancing.
3. **Prior Google reviews (`plan-v2.1-74989-review.md` & `68da668:p1-math-audit-20261212-review.md`):**
   - **`plan-v2.1-74989-review.md` L39, L63:** Allowed continuing `S1` from step 8 only on condition of proving `checkpoint-8` resume parity with an uninterrupted run on step counts, `EpochRepeatSampler` data position, `rewind_jsonl`, and RNG, without waiving pre-`P1` `k=8` `G0` and `MATH` checks.
   - **`68da668` L47 (`Pre-P1` gate table) & L57/L61:** *"Finish `S1` (`96` steps), prove real **`checkpoint-8` resume equivalence** (no lost/duplicated steps, intact sampler/RNG state)"*; explicitly notes saving `checkpoint-8` does not verify recovery.
4. **Frozen codebase (`e0-rl-stack@acc6fc6`):**
   - **`tests/test_train.py` L508–536 (`test_if8_exact_checkpoint_extension_and_seed_drift`):** Frozen CPU oracle explicitly requires exact bit-for-bit equality across `checkpoint-8` resume vs. uninterrupted `full.train()` (`reward_samples.jsonl` exact equality, per-microbatch `trace` equality, `torch.testing.assert_close(..., rtol=0, atol=0)` on weights).
   - **`cascade/train.py` L194–196, L207, L487–511, L700, L736 & `cascade/provenance.py:execution`:** Explicitly saves `optimizer.pt`, `scheduler.pt`, `rng_state.pth`, `trainer_state.json`, `adapter_model.safetensors`, `cascade_rollout.pt`, `checkpoint.json`; derives per-request seed `(seed * 1_000_003 + global_step * update_width + index) % 2^63`; and records uncaught exceptions on exit as `"crashed"` in `execution.json` / `events.jsonl`.
   - **Contract boundary note:** `acc6fc6` contains **no** measured GPU-to-GPU continuous repeatability baseline (`repeatability floor`) for `16`-step RL trajectories.

---

## 3. Evidence Boundaries: Strict Reproducibility vs. State Restoration vs. Exit Failure

| Dimension | Established by Observed Facts | Still Unproven / Missing Evidence Boundary |
| --- | --- | --- |
| **1. Strict bitwise / trajectory reproducibility** | **Falsified in this run:** Step 9 already shows `~5.22e-8` `grad_norm` delta despite identical 64-response text hashes & rewards; step 10 triggers the earliest text divergence; steps `9–16` (`512` responses) have `240` differing texts, `21` differing rewards, and unequal step-16 model/optimizer states. (`0` same-text different-reward cases proves only deterministic `score_if` scoring, not training/rollout equivalence.) | Whether uninterrupted continuous GPU reruns are deterministic (`delta == 0`) or already exhibit `~1e-8–1e-7` step drift amplified by autoregressive sampling. Also `request_seed` was inferred from source rather than proved via emitted runtime logs. |
| **2. State restoration & step accounting** | Supports clean discrete stream boundaries: step 9 matches 64 IDs/prompts/rewards; `9–16` totals `512` completions with no lost/duplicate steps; `scheduler`, 4 RNG states, and `cascade_rollout.pt` match at the inspected boundary. | **Missing pre-step-9 post-resume memory/state snapshot:** Because step 16 model/optimizer states reflect 8 diverged updates after step 9, current evidence cannot tell whether loaded `model` / `optimizer` / GPU buffers already differed by `~5.22e-8` *before* step 9 executed, or drifted *inside* GPU kernels during step 9. |
| **3. Post-save CUDA memory free crash (`FAILED`)** | **Confirmed independent operational/contract blocker:** Process exited `FAILED` when freeing CUDA memory *after* saving. | Even if step-16 checkpoints exist on disk, `execution.json` / `events.jsonl` status is `"crashed"` (`launch-contract.md` L21 separate failure), which disqualifies a run as `complete` in `cascade-analysis` and invalidates downstream `I1`/`I2`/`R` runs if it recurs. |
| **4. Uninterrupted formal `S1` (`96` steps)** | **Isolated & uninterrupted:** Not touched by the failed resume probe. | Completing formal `S1` without crashing fixes only `pi_1` creation; it does **not** prove bounded-requeue `--resume` safety for `P1`/`I1`/`I2`/`R`. |

---

## 4. Continuous-Run Variance vs. Resume Bug & Escalation Triggers

### 4.1 Separating a True Resume Defect from Continuous-Run Nondeterminism
Without modifying the experimental setup, compare **three** runs under identical frozen code/config: two independent uninterrupted runs (`Full-1`, `Full-2`) plus one `checkpoint-8` resume (`Resume-8`):
1. **Zero-update post-load check (before step 9 runs):** Compare the loaded `model`, `optimizer.pt`, `scheduler.pt`, `cascade_rollout.pt`, and RNG states in `Resume-8` immediately before step 9 forward/backward against the pre-save / step-8 snapshot of `Full-1`. Any discrepancy in serialized state tensors is an unambiguous **resume defect**, independent of GPU kernel randomness.
2. **Fixed-input step-9 gradient check:** Feed identical step-9 prompt+response token IDs into both `Full-1`/`Full-2` and `Resume-8` for one update step. If `Full-1` vs `Full-2` yields `grad_norm` delta `== 0` (or `<< 5.22e-8`) while `Resume-8` yields `~5.22e-8`, the divergence is a **resume state defect**, not continuous-run noise.
3. **Trajectory repeatability envelope (only if `Full-1` vs `Full-2` itself diverges):** Only when `Full-1` vs `Full-2` empirically diverges can one check whether `Resume-8`'s first-divergence step, rate of text/reward divergence over `9–16`, and step-16 weights fall cleanly inside the `Full-1` vs `Full-2` continuous-run envelope.

### 4.2 Changes Requiring an Explicit Research-Lead Design Decision (Cannot Be Self-Approved by Engineering)
1. **Altering precision, backend determinism, or rollout semantics** (e.g., global `use_deterministic_algorithms`, changing `sleep_level`, dtype, FlashAttention/CUDA kernel policy, or `_request_seed`) that could shift throughput, VRAM (`10%` `G0` headroom), or policy behavior.
2. **Replacing strict bitwise resume equivalence with a bounded repeatability rule in `PLAN §5.2`**: allowed **only** after demonstrating `Full-1` vs `Full-2` nondeterminism empirically and getting an explicit pre-registered protocol update *before* acceptance testing—never post-hoc on already seen deltas.
3. **Disabling `--resume` across Stage 2 (`P1/I1/I2/R`):** Eliminating mid-run recovery requires re-evaluating Burst 4h/6h limits, forced-requeue risk, remaining `sacct` hours, and the `12/22` deadline.
4. **Resuming the formal `S1` job under unvalidated recovery**, or mutating its configs/exit accounting mid-run.
5. **Weakening `cascade/provenance.py` / `e0.py` / `launch-contract.md` failure accounting** to accept post-save CUDA teardown `FAILED` runs as `"complete"`.

---

## 5. Minimal Independent Control & Explicit Pass/Fail Criteria for Any Fix

Run exclusively in isolated test directories (zero contact with the running formal `S1`):
- **Run matrix:** `Full-1` (`steps 1..16`, `--save-steps 8`), `Full-2` (uninterrupted identical twin `steps 1..16`), and `Resume-8` (from `checkpoint-8` across `steps 9..16`). *(Note: since `k=1` leaves `cascade_rollout.pt["buffer"] = None` at step 8, a `k=8` Stage-2 mid-wave/buffer resume check remains separately required if Stage-2 plans to resume across active `k=8` rollout buffers.)*

**Pass requires ALL four criteria; any single miss is `FAIL`:**
1. **Clean exit (`rc=0`):** `Full-1`, `Full-2`, step-8 save/exit, and `Resume-8` exit cleanly with `execution.json` status `"complete"` and zero CUDA teardown errors.
2. **Pre-step-9 state & seed proof:** `Resume-8` pre-step-9 loaded weights/optimizer/scheduler/RNG/`cascade_rollout.pt` match step-8 snapshot exactly, runtime-logged `request_seed`s match `Full-1` across steps `9–16`, and step counts (`16` total, `64`/step) have zero gaps/duplicates.
3. **Reproducibility check (pre-declared rule, no post-hoc shifting):**
   - Under deterministic twin runs (`Full-1 == Full-2`): `Resume-8` matches `Full-1` identically on `grad_norm`, `512/512` texts/rewards across `9–16`, and step-16 model/optimizer states.
   - Only if `Full-1 != Full-2` is first documented and the research lead approves a `repeatability floor` amendment prior to fix acceptance: fixed-input step-9 `Δgrad_resume <= Δgrad_continuous_max` and `9–16` divergence stays within the continuous-run envelope.
4. **Artifact isolation:** Neither test outputs nor fixed code are retroactively spliced onto the currently running formal `S1` trace without formal provenance reconciliation.
