# Independent Audit of `cascade-analysis@68bf0b7` (Balanced `e297` Design & `acc6fc6` Sync)

**Target:** `cascade-analysis@68bf0b7e1ab301af3144de25b916d4bf57f9ac42` (vs. `3649e0e`, `e0-rl-stack@acc6fc6d702719d8fafcd4ddbb3434fe33654200`, `main@9c8c4f2`, `PLAN v2.2` / cross-review decisions `P1-P7`, and item-6 `e297` balanced decision).  
**Review scope:** CPU/git-object audit only; zero modifications to `cascade-analysis` or `e0-rl-stack`, zero HPC/GPU/network/Slurm calls, non-blocking to active `S1` and `B0` work.

## 1. Stage Verdicts

- **Offline balanced analysis (`cascade-analysis@68bf0b7`):** **APPROVE WITH MINOR CHANGES (offline/synthetic ready; 3 deterministic contract/edge-case hardenings recommended before `EXPERIMENT` freeze).**  
  The `cascade-balanced-1` / `cascade-report-balanced-1` pipeline enforces all 24 predeclared runs (`20` `I1` across `k in {1,2,4,8} x seeds 1..5`, `2` `I2` at `k=8`, `2` `R` at `k=8`), blocks complete-case substitution, matches `H1` sign/t-CI/`(-3,+3)` and `G_P1` rules, isolates training folds in 20-row dual-domain `H2` `leave_k_out`, and cleanly separates `SYNTHETIC` from `EXPERIMENT` envelopes.
- **Engineering handoff (`msg_953da93a0328`: `i1_seeds_per_k=5`, `cut_level=0`, unmarked fallback) & `e0-rl-stack@acc6fc6` alignment:** **REVISE / SYNC REQUIRED BEFORE P1/I1 PROTOCOL FREEZE (does not block currently running `S1` or `B0`).**  
  Passing only `i1_seeds_per_k=5` and `cut_level=0` with unmarked fallback to `5/3/3/5` does **not** satisfy `68bf0b7`, creates a dual-meaning ambiguity on `cut_level=0`, and still hits `5/3/3/5` blockers in `acc6fc6`. No live `EXPERIMENT` production artifacts exist yet; format/contract readiness and live GPU/S1/P1 evidence are strictly separated below.

## 2. Deterministic Audit Findings (Static + Executed)

### A. Blocking / High-Priority Format & Logic Gaps

1. **Engineering handoff `i1_seeds_per_k=5, cut_level=0` fails `68bf0b7` validation and leaves silent contradiction / fallback holes** (`acc6fc6:cascade/protocol.py:43-72`, `acc6fc6:hpc/submit.sh:34`, `68bf0b7:analysis/design.py:139-174`, `analysis/input.schema.json`).
   - **What fails:** `68bf0b7:validate_protocol` (`design.py:161-174`) and `input.schema.json` **reject** a `stage2_protocol` containing only `i1_seeds_per_k=5, cut_level=0` because they require `"design": "balanced"`, `"cut_level": 0`, `"i1_seeds": [1, 2, 3, 4, 5]`, and `"if_cadence": "full" | "sparse"`. Executed locally: both `Draft202012Validator.is_valid` returned `False` and `records.read()` raised `ValueError: expected balanced producer freeze without cuts`.
   - **Contradiction risk:** `68bf0b7` does not validate `i1_seeds_per_k`; in local execution, adding `"i1_seeds_per_k": 3` onto a valid `balanced` `stage2_protocol` (`i1_seeds=[1,2,3,4,5]`) passed both JSON Schema (`True`) and `read()`.
   - **Optional freeze fields in `stage2_protocol`:** `design.py:169` uses `p.get(field, plan[field]) == plan[field]` for `("i1_counts", "i2_count", "r_count", "frozen_at_ns")` (and `synthetic_protocol` omits all four). Thus `protocol_id` (`sha256` of `stage2_protocol`) does not cryptographically commit `frozen_at_ns` or the exact counts if omitted from the producer protocol JSON.
   - **Can old `5/3/3/5` records enter `balanced`?**
     - On `68bf0b7`: an old `5/3/3/5` `protocol.json` (lacking `design="balanced"`, `i1_seeds=[1..5]`, `if_cadence`) cannot pass `validate_protocol`, and runs carrying an old `protocol_id` fail `run["protocol_id"] == doc["protocol_id"]`.
     - **Gap on `e0-rl-stack` & `e0.py:457`:** `acc6fc6:cascade/train.py:715` already stamps `"protocol": "2.2"` on **all** Stage-2 runs regardless of `5/3/3/5` vs `5/5/5/5`. Meanwhile `68bf0b7:analysis/e0.py:457` checks `config["protocol"] == ("2.2" if is_balanced(plan) else "2.1")`, which **rejects** `acc6fc6` `run.json` on archived `standard` (`5/3/3/5`) conversions (executed locally: `ValueError: ('I1', 1, 1): incompatible training configuration`) while giving `run.json["protocol"]` zero discriminating power between old `5/3/3/5` and new `5/5/5/5` on the same `pi_1`. Furthermore, letting unmarked `cut_level=0` configs silently fall back to `5/3/3/5` risks launching `5/3/3/5` under `cut_level=0` if a tag is omitted.
   - **Minimal fix:** Require `protocol.json` for balanced runs to freeze and hash **all** explicit keys (`"design": "balanced"`, `"cut_level": 0`, `"i1_seeds": [1,2,3,4,5]`, `"i1_counts": [5,5,5,5]`, `"i2_count": 2`, `"r_count": 2`, `"if_cadence": "full"|"sparse"`, `"frozen_at_ns"`), fail closed in `e0-rl-stack` whenever `cut_level=0` lacks explicit `"design"` (never silently downgrade to `5/3/3/5` when balanced is intended, or require explicit `"design": "standard"` for legacy `5/3/3/5`), and validate `i1_seeds_per_k == 5` if emitted at all.

2. **`H2_comparison` (`compare_domains`) can crown a winner that itself failed `R^2 >= 0.60`** (`68bf0b7:analysis/prediction.py:163-198`).
   - Line 189 checks `if not any(r["checks"]["r2_at_least_0.60"] for r in (primary, secondary))`, not whether the **winning** domain passed `R^2 >= 0.60`.
   - **Executed counterexample:** Construct 20 balanced rows where `math` reaches `R^2 = 0.8380 >= 0.60` globally (high-leverage `k=8` jump) yet **loses** to the training-fold mean in `leave_k_out` (`rmse_kl = 15.9748 > rmse_mean = 12.2066`), while `if` has `R^2 = 0.5704 < 0.60` (`r2_at_least_0.60=False`) yet beats the training-fold mean (`rmse_if = 10.7658`). `compare_domains(h_m, h_i)` returned `decision="lower_rmse", winner="if"` even though `h_i["status"] == "not_supported"` and failed the `R^2` threshold.
   - **Minimal fix:** Replace or gate line 194 with `if not best["checks"]["beats_training_mean"] or not best["checks"]["r2_at_least_0.60"]:` (recording `both_failed` if the lower-RMSE domain lacks `R^2 >= 0.60`).

### B. Verified Design Properties & Non-Blocking Observations

3. **Missing rows, seed mismatches, and control separation (Pass):**
   - `design.schedule(plan)` always materializes all 24 keys (`I1` 20, `I2` 2, `R` 2); missing cells remain in `missing_arms` / `completion.missing`, block `matched` (`status="unavailable"`), and force `H1="unavailable"`, `H2="inconclusive"`, `H2_if="unavailable"`. Partial `R` failure (`R-k8-s2` crashed at step 48) preserves partial `R.fixed` rows without invalidating `I1`/`H1`/`H2`. Missing `R`/`I2` controls leave `H1`/`H2` intact.
   - `read()` rejects swapped `run["id"]`, duplicate `(stage,k,seed)`, out-of-range seeds, `run["protocol_id"]` mismatch, `reference_model_id != s1_gate_model_id`, and `repeat != (stage == "R")`. `e0.metrics()` rejects conflicting `seed`/`k`/`stage`/`repeat`/`reuse` vs `run.json`.

4. **`H1` sign, `(-3,+3)` interval, trend & power (Pass):**
   - `D_s = R8 - R1 = L1 - L8`, positive favors `k=8` (`report.py`, `metrics.py`). Paired `t` (`df=4` for 5 balanced pairs) and strict open interval `lo > -3 and hi < 3` matched independent manual SciPy checks (`mean=-4.2`, `CI=[-5.2389, -3.1611]`; exact `-3.0` / `+3.0` sets `bounded_small=False`). `seed_power(5)` at `delta=2.0` outputs `90.9%` (`sigma_d=1.0`) and `61.4%` (`sigma_d=1.5`), matching `PLAN §4.5`.
   - Balanced `trend()` runs per-seed OLS contrast across all 5 shared seeds (`df=4`, mean equals `-fixed_effects.slope` identically) rather than truncating to seeds `1-3` (`df=2` in P5). Note `bootstrap` resamples 541 IF prompt IDs independently per seed pair (`PCG64(20261211)`) conditional on realized MATH weights, clearly labeled `conditioning: "fixed_math_weights_within_seed"`.

5. **`H2` strict leave-one-`k`-out & dual-domain boundaries (Pass with observation #2 above):**
   - `prediction.cv(rows, "k")` trains `mean`, `kl`, and `kl_plus_log2k` strictly on the 15 training rows (`~held`), standardizes from training rows only, evaluates on the 5 held-out rows (`len(train & test) == 0`), flags `outside_kl`, `disjoint_kl`, `whole_groups_outside_kl`, `withhold_common_curve`, and `extrapolate_log2k`. Poisoning held-out `k=8` targets by `+5000` kept all fold predictions identical. Both domains share identical `rows`, `train`/`test` splits, and fold training means (`compare_domains` raises `ValueError` on mismatch).

6. **Preregistered `G_P1` grid, collapse handling, and sparse IF caveat (Pass; 1 minor sparse note):**
   - Exhaustive check across `tenths = 30..1000` (`3.0..100.0`) gave **0** discrepancies between `design.levels_from_p1` and `acc6fc6:cascade/protocol.py:p1_gate`. Collapse (`20` consecutive 8-step windows `< peak/2`), recovery reset while keeping original `peak`, and `all_zero_rewards` blocking all matched hand traces.
   - Minor non-blocking note on `if_cadence == "sparse"`: `records.read_run` enforces `kl_if` on `first` chronological crossings only; on a non-monotonic trajectory whose `last` crossing bracket includes a non-anchor omitted step (`128`), `matched.last[run]["mean_kl_if"]` silently becomes `None` (`H2`/`H2_if` only use `first`, so predictions are unaffected).

7. **`SYNTHETIC` vs `EXPERIMENT` boundary (Pass):**
   - `formal.SOURCE_ID` (`8922df67227a992c8624e60442f0b455a7a7e5804de384861f931e0d77025b85`) and `HOLDOUTS` (`math`: `b4ea1efe...fbe099c`, `if`: `3c936528...ca6c5`) match `acc6fc6:cascade/qwen3.json` and `acc6fc6:hpc/data.sha256` bit-for-bit. `__main__.py` separates `--synthetic-input` vs `--experiment-input`; formal `read()` / `convert()` enforces `formal=true`, step-level `eval_evidence` & `kl_evidence`, `execution.json`/`events.jsonl`, `training_audit`, and `merge.json` drift limits (`<= 0.001`).

## 3. Sync Contract for `e0-rl-stack` (`acc6fc6` -> `68bf0b7`)

| Item | `acc6fc6` State | Required `e0-rl-stack` Sync for Balanced `e297` |
| --- | --- | --- |
| Pinned IDs | `SOURCE_ID` = `8922df...b85`; `HOLDOUTS` in `hpc/data.sha256` | Already exact match to `68bf0b7:formal.py`. |
| `stage2_protocol` & `protocol_id` | Only 7 keys (`cut_level`, `stage1_id`, `batch`, `shared_lr`, `budget_ok`, `grid_pp`, `p1`); `design()` gives `5/3/3/5`; `cut_level=0` sets `R=2, I2=2` | Add `"design": "balanced"`, `"cut_level": 0`, `"i1_seeds": [1,2,3,4,5]`, `"i1_counts": [5,5,5,5]`, `"i2_count": 2`, `"r_count": 2`, `"if_cadence": "full" \| "sparse"`, `"frozen_at_ns": <int>` inside hashed `protocol.json`. Fail closed if `design` missing or conflicts with `cut_level != 0` / `i1_seeds_per_k`. |
| Scheduler / `submit.sh` | `hpc/submit.sh:34` rejects `k in {2,4}` with `seed in {4,5}` | Admit `I1` `k in {1,2,4,8} x seed in {1..5}` under balanced `protocol.json`; keep `R` at `k=8, seed in {1,2}, --repeat` and `I2` at `k=8, seed in {1,2}, beta=0.05`. |
| `run.json["protocol"]` | Writes `"2.2"` for **all** `cascade/train.py` runs | `e0.py:457` expects `"2.2"` for balanced (compatible), `"2.1"` for legacy `standard` (incompatible if exporting old `acc6fc6` `5/3/3/5`). Keep balanced isolation strictly bound by `protocol_id` + `started_ns > frozen_at_ns`. |
| `G_P1` decimal storage | `Decimal.quantize(ROUND_FLOOR)` | Store exact decimal means in `p1_step48_means_pp` (no float rounding drift vs `(s101+s102)/2`). |
| Minimal CPU verification | `tests/test_protocol.py` covers `5/3/3/5` only | Add CPU unit + `e0.convert -> read -> analyze` roundtrip tests covering `(I1, k=2/4, seed=4/5)`, `(R, k=8, seed=1/2)`, rejection of unmarked `cut_level=0` / `(i1_seeds_per_k=5, cut_level=0)` alone, and crashed `I1` preservation. |

## 4. Expected Missing Live Evidence (Not Defects; Non-Blocking for Running S1/B0)

All items below are expected absent during active `S1`/`B0` and are reserved for post-`S1`/post-`P1` real execution:
- Real `pi_1` merged reload (`merge.json` with `model_id`, `premerge_to_reload_*`, `merged_to_reload_max_abs <= 0.001`, `repeat_max_abs <= 0.001`).
- Real v3 dual-domain KL bank (`responses.jsonl`, `reference.json` with `token_sha256`, `responses_sha256`) and `S1` step-0 formal `eval`/`kl` summaries + `if_cadence` timing gate result.
- Real P1 4 runs (`k in {1,8} x seed in {101,102}`, step 48 -> frozen `G_P1`, `shared_lr`, `batch`, `frozen_at_ns`, signed `protocol.json`).
- Real 24 balanced Stage-2 `EXPERIMENT` runs (`20` `I1`, `2` `I2`, `2` `R`) with `execution.json`, `events.jsonl`, `metrics.jsonl` (`reuse`, `policy_lag`, `generation_policy_step`, M6 side counts), checkpoints, and `summary.json`/`traces.jsonl`.

## 5. Executed Local Checks Summary (`audit-68bf0b7` isolated CPU extraction)

Executed in an isolated scratch extraction of `68bf0b7` on Python `3.14.3` (`numpy 2.3.4`, `scipy 1.17.0`, `jsonschema 4.26.0`, `matplotlib 3.10.7`), zero repo mutations:
1. `python -m unittest discover -s analysis -t . -v`: **72 tests ran, 0 failures, 0 skipped.**
2. `python -m analysis.verify_e0` (against local `12e5987` git blobs): **exit 0** (`formal_relabel_rejected: true`, `G_P1: 6.4`, `clip_upper_count: 136`, `reward_count: 1024`).
3. Independent CPU verification & counterexamples (`independent_audit.py`): verified `SOURCE_ID` exact match to `acc6fc6:cascade/qwen3.json`; `tenths 30..1000` (`0` P1 grid mismatches); manual balanced 5-pair `paired_t`, `(-3,+3)` strict bounds, `seed_power(5)` (`90.9%`/`61.4%`), and 5-seed `trend == -fixed_effects.slope`; disjoint-KL extrapolation & held-out target poisoning invariance; executed `compare_domains` `winner="if"` counterexample with `R^2_if=0.5704 < 0.60`; collapse/recovery (`step 54`) & sparse non-monotonic `last` crossing (`kl_if=None`); rejection of `{i1_seeds_per_k: 5, cut_level: 0}` without `design`/`i1_seeds`/`if_cadence`, silent acceptance of contradictory `i1_seeds_per_k=3`, clean `convert -> analyze` of crashed formal `balanced` run (`missing_arms=23`), `acc6fc6` `protocol="2.2"` rejection on archived `standard` plan, `bootstrap` CI determinism, partial `R` crash preservation, and swapped-ID/duplicate-seed rejection.
