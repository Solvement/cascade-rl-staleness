# Independent Offline Verification: Snapshots `4373683` (`E0`) and `4f16661` (`analysis`)

**Reviewer:** Antigravity (Gemini 4 Hydrogen, XHigh)  
**Date:** 2026-12-11  
**Verified git objects:** `4373683` (`E0`), `4f16661` (`analysis` + `docs/plan/launch-contract.md`), against `d197fb2:docs/plan/PLAN-v2.1.md`.  
**Method:** Read-only extraction via `git archive` / `git show` into scratch; CPU unit tests, `jsonschema` validation, trace arithmetic verification, end-to-end synthetic schema bridge, and an independent Python/NumPy numeric oracle (no live worker working copies touched; no GPU runs).

---

## 1. Summary Verdict

| Area | Status | Concrete Blockers / Minimal Fixes | Checks Reserved for GPU |
|---|---|---|---|
| **Group-preserving disjoint updates (`4373683`)** | **PASS** *(CPU traces)* | None on sampler/grouping/resume logic. | Live `vLLM 0.8.5` (`VLLM_USE_V1=0`), `sleep(1)`/`wake_up`, `_move_model_to_vllm`, 40 GB VRAM at `b in {8,16,32}`. |
| **Old vs reference logprobs (`4373683`)** | **PASS with 1 `S1` fix** | `hpc/submit.sh:20` omits `--model` on `S1` under `HF_HUB_OFFLINE=1` (`hpc/container.sh:23`), while `cascade/merge.py:23,28,77-79` hardcodes `source="Qwen/Qwen3-1.7B"` with no `--source` flag. Add `--source` to `merge.py` and resolve local `$HF_HOME` snapshot for `S1`. | Post-update `ReferenceProbe` and `k=1` vLLM-vs-trainer logprob noise floor on `Qwen3-1.7B`. |
| **DAPO normalization (`4373683`)** | **PASS** | Verified exact `1e-8` gradient match against direct reference on unequal lengths (`docs/trace-dapo.jsonl`). | None (math verified on real PyTorch model). |
| **Data splits & reward (`4373683`)** | **PASS** *(minor eval note)* | Non-blocking: `cascade/evaluate.py:47-68` does not strip `</think>` on `ifeval`/`ifbench`/`gsm8k`/`mmlu_redux` (unlike `cascade/rewards.py:22-28`). | 4-sample `MATH` filter yield (`>= 3,000` eligible rows) and live rollout grading audit. |
| **Paired `H1`/`H2` analysis (`4f16661`)** | **PASS** | `35/35` unit tests, `jsonschema`, and independent numeric oracle pass (`1e-11`–`1e-12`). Unbuilt E0 manifest builder, full 4-stage `B0` runner, and `R`/`P1` comparison helpers are remaining stages, not errors. | Run against real exported `E0` campaign artifacts. |
| **Proposed `S1` & `B0` launch settings** | **PASS with 2 `S1` checks** | At `74165-v1-R.jsonl`'s `68.58 s/step` (`b=8`), `96`-step `S1` exceeds `hpc/gpu.sbatch:10`'s `04:00:00` limit at `b=32` (~7.3h) and is tight at `b=16` (~3.65h); pass `WALLTIME=08:00:00` or `--resume` if `b >= 16`, plus the `S1` `--model`/`--source` fix. | `G0` timing for `b in {8,16,32}` and `B0` 32-prompt `IFRL` timing (`cascade/b0.py`). |

---

## 2. Verification by Priority Area

### 2.1 Group-Preserving Disjoint Updates (`4373683`)
- **Verified code (`cascade/train.py:31-48, 132-149, 238-291, 474-490`):** `CascadeTrainer` overrides TRL `0.18.1`'s per-response `shuffle_sequence_dict` via `EpochRepeatSampler` (`epoch_block = prompts_per_update * max(STALENESS) = 8b`) and custom `_prepare_inputs` / `_score_rollout` (`L243`: asserts `prompt_keys[start:start+8] == [prompt_keys[start]] * 8` for every group). `_request_seed` (`L190`) seeds requests by `seed * 1_000_003 + exposure_id`, keeping prompt and request seeds identical across `k`.
- **Verified CPU traces (`docs/trace-k1.jsonl`, `docs/trace-k8.jsonl`, `docs/trace-repeat.jsonl`):** Independent Python inspection across all 16 optimizer steps (32 prompt groups, 256 exposures) confirms:
  - `k=1` and `k=8` consume **identical ordered `(prompt_id, group_id, exposure_ids)` streams**; all 8 completions of every prompt stay contiguous inside one optimizer step and never split across microbatches/updates.
  - `k=1` logs `policy_lag = 0, reuse = 1`; `k=8` logs `policy_lag = 0..7` twice (`reuse = 1`); `R` (`--repeat`) reuses exact `32` `exposure_id`s 8× per wave (`reuse = 1..8`).
  - `tests/test_train.py:242-265` verifies exact mid-wave checkpoint resume (`step 11`) restores identical weights, `metrics.jsonl`, and `reward_samples.jsonl` (truncating torn JSONL rows via `rewind_jsonl`).
- **Reserved for GPU:** `tests/test_train.py` mocks `vLLM` on CPU; live `VLLM_USE_V1=0`, `sleep(level=1)`/`wake_up`, `_move_model_to_vllm` (`L170`), and peak 40 GB VRAM at `b in {8, 16, 32}` require `G0` GPU evidence (`docs/plan/LEDGER.md` confirms live jobs `74437`/`74441` had not completed timing/training yet).

### 2.2 Old vs. Reference Logprobs & `S1 -> Merge` (`4373683`)
- **Verified separation (`cascade/train.py:194-330`, `cascade/train_ops.py:89-134`):**
  - `_sample_rollout` samples at `T=1.0, top_p=1.0, top_k=-1, repetition_penalty=1.0` and retains vLLM `sampling` logprobs; `_score_rollout` computes PyTorch `old` logprobs (and `disable_adapter()` `reference` logprobs when `beta > 0`).
  - `token_objective` (`train_ops.py:89`) isolates engine IS (`min(3.0, exp(old - sampling))`), clipped PPO ratio (`exp(current - old)` in `[0.8, 1.2]`), and bias-corrected reverse KL (`(exp(ref - current) - 1 - (ref - current)) * ratio`).
  - Independent recalculation over every microbatch of `trace-k1.jsonl`, `trace-k8.jsonl`, and `trace-repeat.jsonl` reproduces `engine_is`, `policy_ratio`, `dapo_loss`, `kl_sum`, and `kl = kl_sum / active_tokens` within float32 tolerance (`1e-4`–`1e-5`). Note: HF `constant_with_warmup` (`warmup_steps=10`) applies `lr=0.0` at `step 1`, so `policy_ratio == 1.0` at `step 1` and `step 2` (`lag=1`) and diverges from `1.0` starting at `step >= 3` (`lag >= 2` in wave 1, `lag >= 1` in wave 2).
  - `docs/g0/merge.json` (`job 74403`, 8 fixed examples, 48 tokens) confirms `merged_to_reload_max_abs = 0.0`, `repeat_max_abs = 0.0`, and `premerge_to_reload_max_abs = 0.3731` (expected BF16 merge shift, justifying scoring the standalone reloaded `S1`). `ReferenceProbe` (`train_ops.py:105`, `train.py:429-437`) guards non-LoRA tensor `_version` and checks `disable_adapter()` post-update once `lr > 0` and `grad_norm > 0`.
- **Confirmed `S1 -> merge` blocker & minimal fix:** `hpc/submit.sh:20` runs `S1` without `--model`, so `cascade/train.py:677` passes `"Qwen/Qwen3-1.7B"` into `vLLM` while `hpc/container.sh:23` exports `HF_HUB_OFFLINE=1` (notice `hpc/filter.sh:4-5` resolved the local `$HF_HOME` snapshot path explicitly instead of a repo ID). If `S1` passes `--model <local_snapshot>`, `cascade/merge.py:23,28,77-79` crashes because `source="Qwen/Qwen3-1.7B"` is hardcoded with no `--source` CLI option. **Minimal fix:** add `--source` (defaulting to `MODEL`) to `cascade/merge.py` and pass the local `$HF_HOME` snapshot path to both `S1` and `hpc/merge.sbatch`.

### 2.3 DAPO Normalization (`4373683`)
- **Verified (`cascade/train.py:404`, `docs/trace-dapo.jsonl`):** `_compute_loss` returns `numerator.sum() / inputs["dapo_tokens"] * self.accumulation`, cancelling `Transformers 4.52.4`'s microbatch division by `accumulation` while normalizing strictly by the active completion tokens in that single optimizer update (`31` tokens on update 1 of unequal lengths `[1,2,3,...]`).
- `docs/trace-dapo.jsonl` matches `direct_loss = -0.0050496268` vs `trainer_loss = -0.0050496594` with `max_abs_gradient_error_vs_direct = 3.35e-8` and `max_abs_gradient_error_vs_k1 = 0.0` across `k=1`, `k=1` repeat, and two altered-tail `k=8` waves.

### 2.4 Data Splits & Reward (`4373683`)
- **Verified splits & decontamination (`cascade/data.py:37,126-152,201`, `docs/g0/dedup_report.json`, `docs/g0/split_ids.json.gz`):**
  - Deduplication runs against pinned `IFEval` (`541`), `IFBench` (`300`), and `MATH-500` (`500`) *before* deterministic SHA-256 sorting into `256` KL holdouts, `200` validation prompts, and train (`IF`: `14,514` train / `256` holdout / `200` val, `0` exclusions; `MATH`: `6,947` train / `256` holdout / `200` val, `77` near-match exclusions vs `MATH-500`).
  - Independent inspection of `split_ids.json.gz` and `dedup_report.json` confirms exact counts, unique normalized IDs per file, and `0` intersections across all `15` split pairs.
- **Verified reward & eval notes (`cascade/rewards.py:22-85`, `cascade/if_adapter.py`, `docs/audit/*`, `cascade/evaluate.py:47-68`):**
  - `docs/audit/` contains `100` positive (`50` IF across 24 constraints, `50` Math across 7 subjects) and `18` negative control examples (`9` each), passing `32/32` in `docs/g0/74436-cpu-tests.txt`.
  - **Minor non-blocking discrepancy (`cascade/evaluate.py:47-68` vs `cascade/rewards.py:22-28`):** `rewards.py` and `b0.response_for_checker` strip any `</think>` prefix, whereas `evaluate.score_response` strips `</think>` only on `math500` (via `score_math`), not on `ifeval`, `ifbench`, `gsm8k`, or `mmlu_redux` (`MMLU_CHOICE.fullmatch(response.strip())`). Harmless while `enable_thinking=False` puts `<think>\n\n</think>\n\n` in the prompt; monitor post-RL completions at `G0`/`S1`.
- **Reserved for GPU:** `cascade/filter_math.py` + `hpc/verify_filter.py` (`>= 3,000` `(0,1)` prompts) and live `Qwen3-1.7B` rollout reward quality.

### 2.5 Paired `H1`/`H2` Analysis & Cross-Snapshot Bridge (`4f16661` & `4373683`)
- **Independent Python checks on `4f16661` (`analysis/`):**
  - `python -m unittest discover -s analysis -t . -v`: **`35/35` OK** (Python `3.14.3`).
  - `jsonschema` Draft 2020-12 validation of `synthetic.fixture("kl")` and `fixture("k")` against `analysis/input.schema.json`: **PASS**.
  - **Independent numeric oracle (12 `I1` + 2 `I2` hand-constructed runs with a non-monotone gain dip at step 48):** `r_mod.analyze()` exactly matched independent NumPy calculations (`H1` first-crossing diff = `5.8780`, last-crossing diff = `6.4325`, `df=2` paired $t$, synchronous 541-prompt bootstrap, `collapse_step` exact `Fraction` trailing-8 peak rule, `H2` in-sample $R^2 = 0.999831$, pooled leave-one-$k$-out `RMSE_kl = 0.068000`, all within `1e-11`–`1e-12`).
- **Cross-snapshot schema verification (`4373683` -> `4f16661`):**
  - `analysis.e0.diagnostic()` and `analysis.e0.metrics(..., k=...)` pass cleanly on `4373683`'s `docs/trace-k1.jsonl`, `docs/trace-k8.jsonl`, and `docs/trace-repeat.jsonl` (`stage` and `model_id` are absent only because `test_train.py` omitted `--stage` and `--model`).
  - A full synthetic `cascade-e0-1` directory populated using `4373683`'s exact `train.py` (`run.json` + float `reward_sum` + `kl_sum=None` at `beta=0`), `evaluate.py` (`summary.json` + `traces.jsonl`), and `kl.py` (`summary.json` + `reference.json`) schemas converted cleanly via `analysis.e0.convert()` to `cascade-v2.1-1` and ran end-to-end through `analysis.report.analyze()` (`H1=material_increase`, `H2_R2=1.0000`).
- **Remaining unimplemented stages between snapshots (NOT bugs):**
  1. **E0 manifest exporter:** `4373683` produces per-run artifacts; an external builder must assemble `cascade-e0-1` JSON with `adapter_root` matching `Path(checkpoint).resolve().parent` POSIX string (`evaluate.py:129` and `kl.py:131` call `.resolve()`, so avoid unnormalized `/scratch` symlink paths) and set accurate terminal `"status"` (`train.py:423` aborts via `FloatingPointError` without writing a `finite=False` row).
  2. **`P1` / `R` analysis helpers:** `4f16661` implements the `I1`/`I2` contract (`GRID`); `P1` 48-step gate checks and `R` vs `I1` endpoint comparison remain to be added cleanly when those runs occur.
  3. **Full 4-stage `B0` runner:** `4373683:cascade/b0.py` implements only the 32-prompt `IFRL` timing pass (`timing_only=True`), while `4f16661:analysis/b0.py` consumes the full 4-stage × 541-prompt × 8-seed `cascade-b0-1` campaign (`timing_only=False`).

---

## 3. Proposed `S1` and `B0` Launch Settings (`4f16661:docs/plan/launch-contract.md` vs. `4373683`)

- **`S1` (`launch-contract.md` §2 vs. `hpc/submit.sh:20`, `cascade/train.py:605-628`, `hpc/gpu.sbatch:10`):**
  - `k=1, steps=96, seed=100, r=64, alpha=128, 8 completions/prompt, length=2048, lr=1e-5, warmup_steps=10 constant_with_warmup, save_steps=8` all match `hpc/submit.sh` and `cascade/train.py` (with `lr=0.0` on update 1 and 9 nonzero warmup updates `2..10`).
  - **Two launch checks before running `S1`:** (1) Based on `4373683:docs/g0/74165-v1-R.jsonl` (`68.58 s` at `b=8`, 920 avg tokens), `96` steps takes ~1.83h at `b=8`, **~3.65h at `b=16`** (tight against `hpc/gpu.sbatch:10`'s `04:00:00` limit), and **~7.3h at `b=32`** (will hit timeout unless `WALLTIME=08:00:00` or `--resume` is set); (2) apply the `S1` offline snapshot + `cascade/merge.py --source` fix in §2.2.
- **`B0` (`launch-contract.md` §1 vs. `cascade/b0.py:73-230`, `docs/b0.md`):**
  - `cascade/b0.py` strictly pins `276a779fe0c1fe2d63a68fd573fec7b4b0a1907e`, SHA-256-verified raw `IFEval` prompts (`541`), native template (`enable_thinking=False`, system prefix + `/no_think`), `T=0.6, top_p=0.95, top_k=-1`, native EOS `151645`, `32,768` context, seeds `1101..1108`, deterministic 32-prompt timing selection, and `MARKERS`/`</think>` stripping.
  - **Operational requirements for full `B0`:** Keep the 32-prompt timing output strictly isolated (generate all `541 × 8 × 4` cells fresh with `timing_only=False` for `analysis/b0.py`), pre-stage all four 8B checkpoints on CPU/scratch, and monitor Slurm jobs with `hpc/guard.sh` given Burst forced-requeue accounting (`docs/plan/LEDGER.md`: `17,163` GPU-min = `286.05 h` left as of `01:47:53 UTC` Dec 12).
