# Independent Google Audit: `S1` Job `76343` Failure (`e362`) & Replacement Rules

**Scope:** Read-only audit of the `76343` `S1` failure (`step 96` saved, post-save `raw_delete SIGABRT`, app `"complete"` vs. OOD `FAILED`) and predeclared `e362` replacement protocol against `main@f47c233` (`PLAN v2.3`), `launch-contract.md`, `ce0b45d`, `e0-rl-stack@4a35b35`, and `cascade-analysis@944b655`. Zero repo edits outside `docs/reviews/`, no HPC access, no live log/response inspection, no push.

---

## 1. Verdict

**APPROVE PROTOCOL PRINCIPLES (`e362`) / CODE ISOLATION FIX REQUIRED BEFORE ANY `76343` DIAGNOSTIC MERGE.**

The pre-outcome `e362` rules in `4a35b35:docs/g0/production.md` soundly prohibit promoting `76343`, bar score-based selection, require starting a clean `seed=100` replacement after verifying teardown + resume isolation, and mandate strict freeze on the first valid completion. However, **inspecting the actual publisher/consumer code (`4a35b35` & `944b655`) shows there is currently NO technical barrier preventing a diagnostic merged `76343` checkpoint from entering `--formal` evaluations, `v3` KL banks, Stage-2 protocols, or `EXPERIMENT` E0 reports if its directory/`model_id` is passed.**

---

## 2. Existing Frozen Rules Verified (`现有规则`)

1. **`76343` stays permanently disqualified as formal `π₁`:** Under `launch-contract.md` L21 (*"A crash without recovery ... is a separate failure"*) and `4a35b35:docs/g0/production.md` (`e362`), `76343`'s OOD `FAILED` (`SIGABRT` on shutdown) bars promotion regardless of whether step `96` saved or app logs wrote `"complete"`. After full artifact audit, `76343`'s step-96 checkpoint may undergo a strictly isolated diagnostic merge/reload solely for failure diagnostics; high or low scores cannot trigger promotion, reuse, or config changes.
2. **Predeclared first-fully-valid replacement rule (`e362`):** Once isolated processes prove clean teardown under identical algorithm/precision (`v0_cleanup`) and `sacct`/queue/balance checks clear, rerun from pinned base `Qwen3-1.7B` (`SOURCE_ID = 8922df...b85`) with identical `S1` settings (`seed=100, k=1, b=8, 8/group, r=64, 2048 tokens, lr=1e-5, warmup=10, 96 steps, save-steps=8`). Keep strictly the **first** run achieving complete 96 steps **plus** clean process exit (`rc=0`) and Slurm `COMPLETED` (no re-rolling an already valid run to shop for a better `IFEval` score; if a valid `S1` fails `+5`, pause for diagnosis rather than repeating `seed=100`).
3. **Separate step-8 strict resume gate & immediate hold on twin drift (`ce0b45d` + `e362`):** Because `S1` is replaced from step 0 as an uninterrupted 96-step target, `S1` completion alone still does not certify `--resume`. Step-8 resume equivalence (`ce0b45d` 3-run control: `Full-1`, uninterrupted twin `Full-2`, `Resume-8`) stays a separate `P1` prerequisite. **If `Full-1` vs. `Full-2` twins drift (`!= 0`), STOP immediately (`HOLD`)**: do not invent or relax tolerances post-hoc; escalate to the research lead for an explicit protocol amendment before re-testing. `P1` remains paused throughout.

---

## 3. Actual Code & Spec Problems Found (`需修的实际问题`)

1. **Concrete path allowing `76343` diagnostic artifacts to enter formal eval, Stage-2 protocol, and downstream analysis (`4a35b35` + `944b655`):**
   - **Publisher (`4a35b35:cascade/merge.py` & `hpc/merge.sbatch`):** `merge()` checks only `adapter_config.json`, `source_id`, and 8-example BF16 reload drift (`<= 0.001`), emitting a normal `merge.json` with **zero** checks on `S1` `execution.json`, Slurm `COMPLETED` state, or `"diagnostic_only"` marking. Thus a diagnostic merge of `76343` produces an artifact **structurally indistinguishable** from a formal `π₁` directory.
   - **Consumers (`4a35b35:cascade/provenance.py:require_stage1`, `evaluate.py`, `kl.py`, `protocol.py`, `hpc/submit.sh` & `944b655:analysis/e0.py`, `formal.py`):**
     - `require_stage1()` verifies only `merge.json` (`source_id`, `model_id`, drift `<= 0.001`), never inspecting `S1` run status or Slurm exit;
     - `evaluate.py --formal`, `kl.py --formal` (`sample`/`score`), `protocol.py:freeze_balanced`/`validate_stage2`, and `hpc/submit.sh` all rely on `require_stage1()` / `merge.json`—meaning passing `76343`'s diagnostic merged directory/`model_id` would succeed and emit `"formal": true` step-0 evals, `v3` KL banks, Stage-2 `protocol.json`, and downstream runs;
     - `944b655:analysis/e0.py` (`convert`) and `formal.py:check_merge` read `spec["merge"]` and `spec["s1"]` (`eval`/`kl` dirs only) without inspecting `S1`'s `execution.json` or Slurm exit state, so `cascade-e0-1` -> `EXPERIMENT` conversion would accept a campaign rooted in that diagnostic `model_id`.
   - **Minimal required fix before any `76343` diagnostic merge:** Require diagnostic merges (e.g., `cascade.merge --diagnostic-only` or explicit marker `"diagnostic_only": true` / `"eligible_for_stage2": false` in diagnostic `merge.json`, AND/OR require formal `require_stage1` / `e0.check_merge` to reject any `merge.json` lacking verified `S1` `execution.json == "complete"` + Slurm `COMPLETED` provenance). Keep formal `π₁` and `76343` diagnostic artifacts in disjoint directories with mismatched eligibility markers so consumer code fails closed.
2. **`execution.json == "complete"` vs. Slurm `FAILED` blind spot (`4a35b35:cascade/train.py:736-779` & `provenance.py`):**
   - Because `cascade/provenance.py:execution` writes `"complete"` upon exiting the `with execution(...)` block inside `main()`, any C++/CUDA allocator destructor crash during **Python interpreter shutdown** (`raw_delete SIGABRT` after `main()` returns, as in `76343`) leaves `execution.json` claiming `"complete"` even though the OS process and Slurm job are `FAILED`.
   - **Minimal required fix:** Any valid-run acceptance check (`S1` and `I1/I2/R`) must require **both** `execution.json == "complete"` **and** verified `sacct` `COMPLETED` (`ExitCode 0:0`), never treating `execution.json` alone as exit proof.
3. **`main@f47c233` (`PLAN v2.3`) not yet synced with `e362`:**
   - `f47c233` already incorporates `e352` (`1,922` pool) and balanced `4x5`, **but omits `76343` failure logging and the `e362` replacement rule** (which currently live only on `e0-rl-stack@4a35b35:docs/g0/production.md`). Record `76343` (`FAILED`) and `e362` (plus the no-resampling rule on a valid `S1 < +5` outcome) in `main:docs/plan/PLAN.md` (`M7` / `D1`).

---

## 4. Minimum Re-Verification Evidence & Handling of New First-8 Steps vs. Prior Blind Audit

- **Why old `76343` artifacts cannot carry over:** A replacement `S1` starts fresh from pinned Qwen3-1.7B in a fixed teardown environment, producing a different weight trajectory and new `π₁`.
- **Handling of old `76343` first-8-step logs & blind `IF` audit (`49/50` agreement, `512/512` replay, `15/16` / `20->19` postscript sensitivity):** Archive strictly under `76343` failed-run records (`diagnostic/historical`); never drop, overwrite, or substitute them as evidence for the new `S1`.
- **Minimum evidence required on/around the replacement `S1`:**
  1. **New `S1` first-8-step + full-96-step integrity:** Record its own step `1–8` and `1–96` timing, 1s GPU & PyTorch memory peaks, 64-group/step stream integrity, and zero missing/duplicate steps; run deterministic `score_if` replay (`512/512`) and an **independent blinded model audit of `50` unique groups on the new run's first `8` steps** (kept separate from `76343`'s `49/50` record).
  2. **Clean process & Slurm completion:** Both `execution.json` (`"complete"`) and `sacct` (`COMPLETED`, exit `0:0`, zero CUDA/allocator `SIGABRT` in logs).
  3. **New formal `π₁` merge, `+5` gate & downstream banks:** Independent `cascade.merge` on step-96 (`source_id = 8922df...b85`, `merged_to_reload_max_abs <= 0.001`, `repeat_max_abs <= 0.001`), fresh official `IFEvalG` strict eval showing `>= +5 pp` over Qwen3-1.7B, live `ReferenceProbe` pass on the new `π₁`, and a freshly sampled `v3` dual KL bank bound to the new `π₁` `model_id` (plus `e352` `k=8` `b=8` two-wave `G0` + `50`-sample math audit + `B0 avg@8` before `P1`).

---

## 5. Offline-Verifiable vs. Live-Only Evidence Boundaries

| Category | Items |
| --- | --- |
| **Established / Verifiable offline (`4a35b35`, `944b655`, `f47c233`)** | Code paths showing `cascade.merge`, `require_stage1`, `evaluate --formal`, `kl --formal`, `validate_stage2`, and `e0.convert` currently lack `diagnostic_only` or `S1` Slurm/execution gating; `execution.json == "complete"` blind spot on interpreter-shutdown `SIGABRT`; `PLAN v2.3` missing `e362`. |
| **Requires live Burst / A100 evidence (`只能现场验证`)** | Isolated `v0_cleanup` zero-`SIGABRT` & `sacct COMPLETED` proof; isolated 3-run `checkpoint-8` resume & twin (`Full-1` vs `Full-2`) drift check; full `96`-step completion + clean exit of replacement `S1`; new `π₁` `merge.json` drift, `>= +5` strict `IFEval`, `ReferenceProbe`, and `v3` dual KL bank; `e352` `b=8` `k=8` two-wave `G0` (`VRAM`, `active_groups` under new `π₁`, 50-sample math audit) and `B0 avg@8`. |
