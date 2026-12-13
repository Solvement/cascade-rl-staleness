# Offline E0 conversion, B0 summary and I1/I2/R analysis

**SYNTHETIC recovery and local diagnostic validation only.** The e352 amendment in `f47c233:docs/plan/PLAN.md` fixes the training pool and batch within the balanced design. It retains the P1 gain grid, matching rules and decision thresholds. The archived v2.1 and v2.2 paths retain their original row sets. All seed inference conditions on one reloaded merged S1. H2 checks prediction and cannot establish mediation.

## Run locally

From the repository root, use Python 3.10+ with NumPy 1.22+ and SciPy on CPU. Verification used Python 3.14.3, NumPy 2.3.4 and SciPy 1.17.0. Reuse these versions and BLAS for numerical reproducibility. No network, model, training code or test runner package is needed.

```powershell
python -m unittest discover -s analysis -t . -v
python -m analysis.verify_e0
python -m analysis.verify_balanced
python -m analysis.verify_pool
python -m analysis --pool-audit analysis/examples/SYNTHETIC-e352-prefix.json
python -m analysis --demo e352 --output "$env:TEMP/SYNTHETIC-e352-report.json"
python -m analysis --emit-fixture e352 --output "$env:TEMP/SYNTHETIC-e352-input.json"
python -m analysis --emit-fixture balanced --output "$env:TEMP/SYNTHETIC-balanced-input.json"
python -m analysis --synthetic-input "$env:TEMP/SYNTHETIC-balanced-input.json" --output "$env:TEMP/SYNTHETIC-balanced-report.json"
python -m analysis.figure --report "$env:TEMP/SYNTHETIC-balanced-report.json" --output "$env:TEMP/SYNTHETIC-balanced.png"
python -m analysis.figure --demo balanced-incomplete --output "$env:TEMP/SYNTHETIC-balanced-incomplete.png"
python -m analysis --demo v22 --output "$env:TEMP/SYNTHETIC-v22-report.json"
python -m analysis --emit-fixture v22 --output "$env:TEMP/SYNTHETIC-v22-input.json"
python -m analysis --demo kl --output "$env:TEMP/SYNTHETIC-kl-report.json"
python -m analysis --emit-fixture k --output "$env:TEMP/SYNTHETIC-k-input.json"
python -m analysis --synthetic-input "$env:TEMP/SYNTHETIC-k-input.json" --output "$env:TEMP/SYNTHETIC-k-report.json"
```

Choose a new path each time. Without `--output` the CLI writes one JSON document to stdout. Every fixture and report starts with `kind`. Reserve `--experiment-input` exclusively for an E0 export labeled `EXPERIMENT` in a separate results directory. The CLI rejects a mismatched label and never overwrites an existing file. Exit 2 means invalid envelope, ambiguous run identity, duplicate JSON keys, I/O or argument error. Exit 0 means the report was produced. Inspect the status fields even on success.

## e352 pool and consumption evidence

The decision `pool-decision-e352.md` has SHA-256 `8fc0755cef345505a9dd74a55469a5e2e05c62f649661f59e015913450acfd66`. See review `7cc7e56` and plan v2.3. The producer summary reports 27,788 draws on 6,947 training questions. The counts with 0 through 4 successes are 1,214, 552, 566, 804 and 3,811. Keeping 1–3 successes gives **1,922 eligible rows**. The original 3,000 minimum **failed**. The amendment keeps that pool intact and fixes eight prompts per update, each with eight responses. There is no additional margin test. Deduplication and isolation from validation, KL and test data still require the producer's evidence.

Include this exact object as `math_pool` in the protocol **before** hashing and in each training `run.json`. It also belongs in the pool evidence file. The validator compares all five fields to fixed values even if someone computes a new protocol ID. A run's `data_sha256` must equal `pool_sha256`. Any repeated names and aliases including `output_sha256`, `decisions_sha256` and `batch` must agree.

```json
{
  "revision": "e352",
  "eligible_count": 1922,
  "batch_prompts": 8,
  "filter_sha256": "a59eb60951f9d9151c2437c99247e3d7b1d9162bfc1dc4a8e8ccea0852556e8a",
  "pool_sha256": "e607fd8dd450dd38d1a40609bee8603bc455e9e61010f616e2cc8bd92e906351"
}
```

The canonical JSON digest of this descriptor alone is `9d6409dfbd0ea77bc15a4ac7079a97fae4eed0f0c5c7b992dacd6a0282fdd334`. Keep that check separate from the two file digests and the full protocol ID.

### Minimal de-identified exchange

1. Add `"pool_history":"pool-observed.json"` to the balanced E0 manifest alongside `protocol` and `protocol_id`. Use the producer's `OBSERVED` JSON object for any completed experimental run. Its shape is `$defs.producerPool` in [input.schema.json](../analysis/input.schema.json). The root contains `kind`, `math_pool`, `complete_prompts=1920`, `runs` and `intersections`. For the latter, use completed P1 and I1 seed streams, with lexically sorted string keys such as `101/2`. Do not include questions, responses or personal identifiers.
2. Supply each cell once with `stage`, `k`, `seed`, `job`, `terminal`, `status`, `error`, `complete`, `steps`, `model_id`, `protocol_id` (optional for G0), `run_sha256` over the exact run file, `indices` in order of use, `fresh` in order of first sampling, `order_sha256` and `counts`. Hash the compact JSON array of consumed integer indices, including repeated R batches, using the serialization below. Each of `counts.initial`, `counts.updated` and `counts.consumed` records integer `zero` and `groups`. Include a complete k 8 G0, all four P1 cells and precisely the submitted I1, I2 and R cells. G0 and P1 remain auxiliary traces.
3. Use `python -m analysis --pool-audit pool-observed.json` for a standalone audit. Only the full conversion joins this evidence to the runs. Use `python -m analysis --e0 manifest.json --output export.json` and then `python -m analysis --experiment-input export.json`. The join checks job, run hash, model, protocol, terminal evidence, steps, both orders and all group counts. The converter projects the eight ordered `groups[].prompt_id` values per update and checks group and exposure IDs. It retains the sidecar and projected observations in the export. Use `--archive` explicitly with either command to replay pre-e352 experimental inputs under their original schema. Never add new pool metadata to old runs.

The [SYNTHETIC prefix example](../analysis/examples/SYNTHETIC-e352-prefix.json) uses `$defs.poolExchange` for a small step-level diagnostic. The standalone checker reserves this shape for fixtures. Neither an `EXPECTED_ONLY` projection nor a `SYNTHETIC` freeze or history can serve as experimental evidence.

### Interpreting pool_audit

The CPU check shuffles **all 1,922** zero-based row IDs before dropping the two-row tail. Thirty complete 64-prompt blocks yield **1,920 usable rows**. Independent reconstruction uses MT19937 words and forward swaps for the producer's epoch-zero permutation. A projected sequence can reject a mismatched observation. It cannot fill an absent one.

| Stage | Cells | Fresh prompts per complete cell | Uses including reuse |
| --- | --- | ---: | ---: |
| G0 | seed 42, 16 updates | 128 | 128 |
| P1 | k 1 and 8, seeds 101 and 102, 48 updates | 384 | 384 |
| I1 | k 1, 2, 4 and 8, seeds 1–5, 144 updates | 1,152 | 1,152 |
| I2 | k 8, seeds 1 and 2, same I1 stream | 1,152 | 1,152 |
| R | k 8, seeds 1 and 2, 18 fresh batches each used eight times | 144 | 1,152 |

I1 requires the same ordered stream without replacement across the four arms of each seed. The report computes ten I1 seed intersections and ten P1/I1 overlaps from verified common prefixes. Each entry records both lengths if available. A failed run keeps its consumed prefix and reason. Missing streams yield `unknown` and null intersections. A partial prefix cannot yield a complete comparison. The reader rejects contradictory orders, duplicate cells, gaps and incomplete evidence for a claimed completion. A failed parent terminal overrides an apparent training completion.

For each step the zero-variance numerator is `prompt_groups - active_groups`. The initial phase counts newly sampled groups at `generation_policy_step=0`, the updated phase counts later new groups and the consumed phase includes every use. The initial denominator is 8 × k for a complete disjoint run and 8 for R. Absent counts stay unknown. In the full **SYNTHETIC** R fixture the first two fractions are 2/8 and 51/136. Their sum of counts gives 53/144 fresh groups and 424/1,152 including reuse. A failed partial cycle uses only observed repetitions.

### Independent exchange check

The tests and verification commands require the pinned Git objects locally. `python -m analysis.verify_pool` checks `19a5da4564693633051d0b87954aeb9e4be8e62d`, including the summary, both exchange files and the isolated producer freeze writer. The [saved EXPECTED_ONLY verification](../analysis/examples/EXPECTED-e352-verification.json) records the independently computed protocol ID `dc06cf29a5235037cc169c6f96ad190fad4beecf6cf41fd62a92b12a756770a4` for `SYNTHETIC-e352.json` and byte SHA-256 `1367fb75d3d2e6ad9c72411ad0eb90aa5b743ee1ef6af1b0d0811ed5e24e7ad4` for `EXPECTED-e352.json`. All 6,656 projected indices in eight streams, their digests and 28 projected intersections matched. A fresh SYNTHETIC write with the same P1 evidence passed the consumer with a new timestamp and ID. All 93 CPU tests passed, including negative joins, failed prefixes, both R denominators and unchanged H1/H2 on paired fixtures.

**File bytes not independently verified.** The two pinned values agree with the producer summary. This offline check did not open or hash `math_filtered.decisions.jsonl`, `math_filtered.jsonl`, `math_filtered.summary.json` or `math_train.jsonl`. Actual intersections and zero-variance fractions remain unknown pending de-identified run records and the producer's audit of response rewards. No model output or formal training result was collected here.

## Balanced design

Preview the [complete SYNTHETIC example](../analysis/examples/SYNTHETIC-balanced.png) and [failed or missing arms](../analysis/examples/SYNTHETIC-balanced-incomplete.png). The complete plot uses exactly the observations in `python -m analysis --demo balanced`. The partial example has 17 of 20 I1 runs complete. The two examples contain no training evidence.

The input schema is `cascade-balanced-e352-1` for the frozen pool and `cascade-balanced-1` for archived balanced runs. Both use `cascade-report-balanced-1` for output. The new report identifies `protocol="frozen_balanced_e352"` and adds `pool_audit`. Use `plan.design="balanced"`, `i1_counts=[5,5,5,5]`, `i1_seeds=[1,2,3,4,5]`, `r_count=2` and `i2_count=2`. This defines 24 distinct stage/k/seed cells. The reader constructs the expected set from the freeze, even with no observed rows. The schema allows incomplete exports so that reports can list missing arms. Neither a missing arm nor a failed match changes the frozen set.

| Stage | Declared cells | Use |
| --- | --- | --- |
| I1 | k 1, 2, 4 and 8 each with seeds 1–5 | Five paired endpoints for H1. Both H2 models and the slope sensitivity use all 20. |
| I2 | k 8, seeds 1–2, beta 0.05 | Same-seed paired changes against I1 k 8, descriptive only. |
| R | Producer k 8, seeds 1–2, beta 0, `repeat=true` | `R.fixed["1"]` and `R.fixed["8"]` give R minus I1 at the same steps. Reuse and fresh coverage change together. |

The balanced export needs `stage2_protocol` and its `protocol_id` on the root, plus the same ID, `reference_model_id` and boolean `repeat` on every submitted run. For E0 conversion supply the corresponding `protocol` file and `protocol_id` in the manifest. The converter expects training `run.json` protocol 2.2 and the existing `cascade-train-v2.1` update format. R rotates through reuse numbers 1–8, with the original generation step shared across each cycle. I1 and I2 require reuse 1. Their measurements cannot fill R cells or vice versa.

### Producer freeze after G1

The balanced `stage2_protocol` must contain every field in this table. The reader checks the matrix independently against the predeclared plan, including when the ID has been recomputed.

| Fields | Required evidence |
| --- | --- |
| `design`, `cut_level` | Exactly `"balanced"` and integer `0` |
| `i1_seeds`, `i1_seeds_per_k`, `i1_counts` | Exactly `[1,2,3,4,5]`, `5`, `[5,5,5,5]` in k order 1, 2, 4, 8 |
| `i2_count`, `r_count` | Both `2` |
| `if_cadence`, `frozen_at_ns` | `"full"` or `"sparse"` and the original positive Unix nanosecond timestamp, both identical to the plan |
| `stage1_id`, `batch`, `shared_lr`, `budget_ok` | Reloaded S1 ID, common batch and rate from the plan, and boolean true |
| `math_pool` for e352 | Exact five-field descriptor above, included in the canonical protocol ID |
| `p1`, `grid_pp` | Original four P1 records, k 1 and 8 crossed with seeds 101 and 102. Each has `k`, `seed`, `lr`, `step=48`, `complete=true`, `collapse=false` and `gain_pp`. The five levels must agree with the two means and the plan. |

Store integer fields as JSON integers. The runtime rejects booleans and values like `5.0` even when a schema validator treats an integral float as an integer. The protocol file contains no `protocol_id` field. Compute the external ID over the entire decoded object `p`, including any extra metadata such as `initial_p1` and the SYNTHETIC marker.

```python
protocol_id = hashlib.sha256(
    json.dumps(p, sort_keys=True, separators=(",", ":")).encode("utf-8")
).hexdigest()
```

Use the timestamp produced at the actual freeze. Do not infer one from file metadata or the first run. Conversion checks that it is no later than the current time and strictly precedes the earliest attempt of every submitted I1, I2 and R cell, including failed attempts before a resume. Retain the original protocol, its separately archived ID, P1 evidence and attempt history. Internal consistency cannot authenticate a rewritten archive. The tiny clocks in deterministic CLI fixtures are SYNTHETIC only.

An explicit protocol `kind` must match the envelope. Both `--e0` and `--experiment-input` reject a SYNTHETIC freeze in an EXPERIMENT envelope. Archived unmarked cut level 0 still means 5/3/3/5 with its archived plan. Neither the trainer version nor cut level 0 can upgrade that freeze. A partial five-seed marker is invalid in either design. Use the original revision to replay any earlier incomplete synthetic freeze without altering it.

### SYNTHETIC protocol regression

`python -m analysis.verify_balanced` reads pinned local Git objects from `8bb91201db28af5783eaafeb9a6e6caa647a71df` and runs the hash-checked Python freeze writer in an isolated temporary directory. The [saved SYNTHETIC verification](../analysis/examples/SYNTHETIC-protocol-verification.json) records the independent digest of `docs/g0/SYNTHETIC-protocol.json`, which matches the producer ID `29fb7c1bbe74f6acdb39619f01a76b5425f400e145f43d5bf5870b5a59a40d0c`. Its freeze time is `1797127924781568100`. The four P1 gains give arm means 6.4 and 7.1 pp and levels 1.28, 2.56, 3.84, 5.12 and 6.4 pp. Writing the same records again yielded a fresh time and ID. The checker retains the original P1 array and verifies the clock range of the new write.

Each freeze passed eight separate simulated crash cases through conversion, reading and reporting. They cover k 2 and 4 with seeds 4 and 5 plus R and I2 with seeds 1 and 2. Each case preserves one failed cell and 23 missing cells. Matched inference remains unavailable. Formal relabeling failed for both freezes.

At `944b655` the CPU suite passed 82 tests, including deletion and mutation of each required field, rehashed inconsistencies, the first-attempt check and the paired comparison below. All six cases from `8bb9120:tests/test_balanced_exchange.py` also passed in an isolated extraction with `CASCADE_ANALYSIS_ROOT` pointing at this checkout. The full 24-cell fixture passed the schema. Compared with `68bf0b7`, the archived `v22`, `dual` and `kl` demo reports were byte-identical. Only `protocol_id` changed in the balanced demo report.

**Evidence boundary.** `python -m analysis.verify_e0` retains its separate archived pin below. These CPU checks use synthetic Stage-2 records. Real analysis still requires the merged S1, dual-domain bank and scores, four P1 records, original freeze and the 20 I1, two I2 and two R run archives.

## Archived static report prototype

Preview the [complete SYNTHETIC report](../analysis/examples/SYNTHETIC-report.png) and the [incomplete SYNTHETIC report](../analysis/examples/SYNTHETIC-incomplete.png). Both are 1,680 × 1,080 PNGs rendered on CPU with Matplotlib 3.10.7, its Agg backend, DejaVu Sans and Pillow 12.0.0. Matplotlib is optional for the JSON analysis. Choose new paths for the following commands.

```powershell
python -m analysis.figure --demo complete --output "$env:TEMP/SYNTHETIC-report.png"
python -m analysis.figure --demo incomplete --output "$env:TEMP/SYNTHETIC-incomplete.png"
python -m analysis.figure --report "$env:TEMP/SYNTHETIC-kl-report.json" --output "$env:TEMP/SYNTHETIC-kl.png"
```

The first two commands use the v2.2 SYNTHETIC fixture with deterministic offsets to the math counts and KL sums so individual markers are easier to distinguish. The third renders a labeled JSON report from the analysis CLI. The renderer accepts `cascade-report-v2.2-1` and archived `cascade-report-v2.1-1`. It preserves the report's source label and uses no live diagnostics as filler.

Panel A pairs k 1 and 8 within seed at five shared first crossings. Panel B shows math KL and loss on the balanced core only. The table reports loss in percentage points, the retention change R8 − R1 and the paired interval over all planned endpoint seeds when defined. Unscheduled cells are distinct from missing records. The footer gives the signed IF minus math RMSE gap when available. If matching is unavailable, panel A switches to observations in step order with gaps for missing checkpoints. Panel B and the table switch to complete arms at step 144. The example omits k 1 seed 2, collapses k 2 seed 2 and stops k 8 seed 3 after step 64. All three are labeled. Unavailable comparisons show a dash, with no imputed zero or matched interval. The fallback scatter is descriptive only.

## E0 producer interface

Use [input.schema.json](../analysis/input.schema.json) (JSON Schema 2020-12) for the UTF-8 document shape. `--emit-fixture e352` produces a complete machine-readable example. The optional schema check uses a locally installed `jsonschema` package.

```powershell
python -c "import json,jsonschema; from analysis.synthetic import fixture; s=json.load(open('analysis/input.schema.json')); jsonschema.Draft202012Validator.check_schema(s); jsonschema.validate(fixture('e352'),s)"
```

The reader has its own checks, including those across records. It accepts partial failed runs to retain observations. Use integer JSON tokens for counts, steps, k, seed and binary scores. Extra metadata may accompany records. Include only stable fields on repeated records.

| Location | Producer contract |
| --- | --- |
| Root | `schema` = `cascade-balanced-e352-1` or archived `cascade-balanced-1` or `cascade-v2.2-1`, `plan`, `merge`, `kind`, immutable `s1_id` and `cache_id`, `s1` evaluation, `runs` array. Pin the reloaded reference and both domains of one S1 prefix cache including masks. |
| `s1` | One shared step-zero evaluation. Omit step or set it to 0. Use self `kl_sum` = 0 with the actual positive cached token count. |
| Each run | Repeat both IDs. One run per `(stage,k,seed)`. Supply `model_id`, `learning_rate`, `batch`, `started_ns` and `wall_seconds`. I1 uses the declared grid and `beta` 0. I2 uses k 8, seeds 1 and 2 or just 1 when cut, `beta` 0.05, `bias_corrected` true. Report terminal `status` as `complete`, `crashed`, `nonfinite` or `incomplete`. Concatenate recovered segments in the same run. |
| `updates[]` | Each optimizer `step` 1–144, boolean `finite` for training state, `responses` consumed, `reward_sum` of their raw binary math rewards before normalization. Include all responses, even inactive groups. |
| `evals[]` | Steps 16, 32, …, 144. Each evaluation including S1 supplies greedy `math_correct` out of 500, strict `if_correct` out of 541 and `if_pass`, a map of the same 541 stable prompt IDs to 0/1. The sum must agree with the count. |
| Forward KL | Supply `kl_sum` and `active_tokens` together on S1 and every I1 evaluation. Both are optional for I2 and R. Sum full-vocabulary KL(S1 ∥ current) over active tokens on identical cached S1-sampled math prefixes. The token count must match S1. Divide once before interpolation. Never substitute I2's current-task reverse-KL penalty. |

## Frozen design and identity

Declare `plan` in the manifest before I1. Archive it with the P1 decision and carry it unchanged into the export and report. Counts run in k order 1, 2, 4, 8. Seeds are the consecutive integers from 1 through each declared count. Missing observations cannot reduce a count. Duplicated or off-grid identities are rejected.

| Design | I1 counts | Pairs in I2 | Scope |
| --- | --- | --- | --- |
| `balanced` | [5,5,5,5] | 2 | New design, also two R cells |
| `standard` | [5,3,3,5] | 2 or explicitly 1 | Archived v2.2 default |
| Archived `capacity` | [4,3,3,4] | 2 or explicitly 1 | G0 timing or concurrency makes five pairs infeasible |
| Archived `final_cut` | [4,0,3,4] | 1 | No four-arm verdict or trend |
| Archived `cascade-v2.1-1` | [3,3,3,3] | 2 | Separate historical analysis with no plan block |

Freeze one shared stage-2 learning rate from 1e-5, 5e-6 or 2e-5. The e352 batch size is 8. Archived plans retain their declared 8 or 16. Verify each run against the freeze, including I2. The converter checks the first recorded attempt time against `frozen_at_ns` in Unix nanoseconds. Only the study archive can establish when a decision was actually taken.

Record `p1_step48_means_pp` over P1 seeds 101 and 102 for both endpoint arms after G1. Both must reach 3 pp. Round down the lower mean once to a tenth of a point and store five exact levels at 20%, 40%, 60%, 80% and 100% in `gain_levels_pp`. An input whose levels differ is invalid. P1 completion, collapse and timing decisions still need independent study records.

For a producer freeze file, also include `protocol` (relative JSON path) and `protocol_id` (producer SHA-256 of the sorted compact JSON). They are required together when `run.json` records a protocol ID. The converter compares the digest, all four unique complete P1 cells at step 48 without collapse, their gains and shared LR, G1 budget flag, model, batch, cut level, capacity evidence and grid to the declared plan. The normalized document carries `stage2_protocol` and its ID. For archived v2.2 only, producer cut levels 0–1 use the standard design with two I2 pairs, 2–3 use the capacity design with two or one, and 4–5 use the final cut. A plan without a producer ID is accepted only for archived inputs. Freeze the plan and protocol together and retain the initial P1 evidence for any changed LR.

Use the actual S1 gate model ID in `s1_gate_model_id`. Supply the local path to the producer's `merge.json` in `merge`. Formal conversion checks the source fingerprint, reload and repeat drift (each at most 0.001) and records maximum and mean premerge drift. S1 scores, stage-2 model fingerprints, execution attempts, update identities, checkpoints, both KL domains and their common reference must agree with the reloaded ID.

## Dual-domain KL

The 2026-12-12 dual-domain supplement preserves math as the primary H2 predictor. New exports carry `kl_domains: ["math","if"]` and `kl_reference` from the shared v3 bank. Each KL observation stores the producer's `metrics.math` and `metrics.if` in `forward_kl`, including sums, active-token counts, response counts, and both means. `kl_sum`, `active_tokens`, `kl`, `mean_kl` and `H2` keep their math meanings. `kl_if` and `mean_kl_if` use the IF denominator and identical crossing weights. Historical single-domain exports omit the new fields and explicitly have no secondary result.

Use `if_cadence: "full"` by default. When the IF timing gate triggers, declare `"sparse"` before outcomes. I1 always needs math KL at every 16-step evaluation. In sparse mode, IF KL still needs steps 0, 48, 96, 144 and **both** adjacent measured checkpoints of every first chronological crossing of a frozen level, including an exact right endpoint. Only a non-anchor I1 step outside these brackets can omit IF. Optional extra scores cannot change the selected brackets. A missing IF value stays null in other sensitivities. Both self scores must be exactly zero. A missing formal domain cannot become an archived math-only record.

Formal `EXPERIMENT` conversion requires evaluation, KL and reference `formal=true`. Evaluation and KL step numbers must equal each other and the manifest step. The bank has a fixed `responses_sha256`, `token_sha256` and `sources_sha256` for both holdouts. Source hashes must equal the pinned producer's `hpc/data.sha256`. Each evaluation preserves `eval_evidence` and each KL score preserves `kl_evidence` so the normalized reader can recheck steps, identities and scope. Scope `dual` requires both domains. Scope `i1_savings` requires the approved sparse I1 path, math alone and a valid savings decision hash, stable within run. Diagnostic scope fails. Actual response and token bytes are verified by the producer. This offline interface checks the hashes in the records.

`H2_if` repeats the same regressions on the same targets and fold IDs. `H2_comparison.rmse_if_minus_math_pp` subtracts the pooled math leave-k-out KL-only RMSE from the corresponding IF error. Negative values indicate smaller IF error. The lower-error domain must itself reach in-sample R² ≥ 0.60 and strictly beat the paired training-fold mean baseline. If it fails either test or the domains tie, `decision` is `both_failed` and `winner` is null. The signed difference remains available. Undefined fits leave the comparison unavailable with a null difference. Math remains primary. The separate H2 support checks below retain the log₂(k) improvement criterion.

**SYNTHETIC regression for review `dbe40de`.** Run `python -m unittest analysis.test_domains.SyntheticHeadToHead -v`. For seed s and h = 1[k = 8], use loss s + 8h, math predictor 6 − s + 20h and IF predictor s + h. Across 20 rows, expected and observed R² are 8/11 and 2/5. Pooled leave-k-out RMSE is 14.101194 pp for math, 4.036397 pp for IF and √(70/3) = 4.830459 pp for the mean. At `68bf0b7` IF won using math's R². Corrected output reports `both_failed` in either order. Replacing the IF predictor by s + (16/9)h gives R² = 0.60 and a winning RMSE of 3.561940 pp. A tie with the mean or the other domain has no winner. For the archived **SYNTHETIC** check `python -m analysis --demo dual`, the signed difference is −1.487957 pp, matching −√(20/9) × 540/541.

## E0 log conversion and diagnostics

`python -m analysis --e0-metrics metrics.jsonl` audits one training file, strips prompts, generations and array data, and prints a `DIAGNOSTIC_ONLY` report with the file SHA-256, observed scalar fields, missing fields by step, duplicates, and gaps relative to 144 updates. This mode cannot generate an analysis input. A diagnostic with fewer steps can be complete for its own purpose. No reward sum or count is reconstructed from a rounded mean.

Use `python -m analysis --e0 manifest.json --output export.json` for joined data. The following archived v2.2 **SYNTHETIC** example shows one deliberately incomplete run. For a balanced manifest add the producer protocol file and digest and substitute the balanced plan specified above. The file and directory names are relative to the manifest. Original POSIX or Windows adapter paths are join keys only. No remote path is opened.

```json
{
  "schema": "cascade-e0-1",
  "kind": "SYNTHETIC",
  "merge": "fake-s1/merge.json",
  "plan": {
    "design": "standard", "i1_counts": [5,3,3,5], "i2_count": 2,
    "learning_rate": 0.00001, "batch": 8, "if_cadence": "full",
    "frozen_at_ns": 1,
    "s1_gate_model_id": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "p1_step48_means_pp": {"1":6.4,"8":7.1},
    "gain_levels_pp": [1.28,2.56,3.84,5.12,6.4]
  },
  "s1": {"evaluation": "fake-s1-eval", "kl": "fake-s1-identity"},
  "runs": [{
    "training": "fake-k8",
    "evals": [{"step": 16, "evaluation": "fake-16-eval", "kl": "fake-16-kl"}]
  }]
}
```

1. Package `run.json` and `metrics.jsonl` in each training directory. Use explicit I1, I2 or R stage, math and an adapter. Require trainer protocol 2.2 for the balanced design. Archived conversions accept 2.1 or a consistent set of 2.2 runs bound by ID to the matching archived protocol and plan. I1 and I2 use disjoint rollout batches. The converter recomputes the model ID from the recorded fingerprint, checks the training data digest and batch across arms, and joins each `cascade-train-v2.1` row to its run metadata. It checks reward count = 8 × batch, integral reward sum, mean reward, generation policy step, lag, reuse and bias correction. It preserves logged trainer `loss` and `dapo_loss` separately in `training_audit`. Only benchmark decisions enter IF loss. Training `kl_sum` never enters H2.
2. Supply `cascade-eval-v2.1` `summary.json` and `traces.jsonl` under each evaluation directory, including S1. The reader joins unique MATH IDs and decimal IFEval keys across all checkpoints, checks strict prompt booleans against instruction decisions, and reconciles counts, fractional accuracy, dataset hashes and greedy settings. No predictions are generated from panel averages. Other known benchmarks are ignored.
3. Supply `cascade-kl-v2.1` `summary.json` under each KL directory. Use one v3 bank with 256 prompts × 4 responses per domain. Each domain retains its own fixed active-token count. Supply both measured no-adapter S1 identity scores. Check both the per-response and per-active-token means against each nats sum. Evaluation and KL must agree on the model ID, adapter ID and checkpoint path ending in `checkpoint-{step}`. S1 requires explicit null adapter paths and IDs. I2 and R may omit forward KL altogether.
4. Run `python -m analysis --synthetic-input export.json` for labeled test data or `--experiment-input` for a separately stored `EXPERIMENT` export. Use `--archive` for pre-e352 experimental data. Explicitly failed runs can retain partial trajectories. Entirely absent arms appear in `missing_arms`. Missing required evidence for a submitted record can produce `cascade-e0-partial-1`, a list of issues and **exit 1**. The analysis reader refuses that schema. Malformed data or contradictory joins produce **exit 2**. Never relabel partial data to bypass validation.

**Execution and checkpoint evidence.** Include `execution.json` and `events.jsonl` in each training directory. The last event must equal the execution record. Stage, seed, k, model ID and training data hash must match the run. The final attempt must target 144 steps. An interrupted attempt can end at its opening `incomplete` event. Other outcomes need a matching start and end. The latest attempt supplies `status` and `adapter_root`. Legacy manifest hints are accepted only when consistent. For each evaluated step t, copy the relative path `checkpoint-t/checkpoint.json` under the local training directory. Its step, original absolute adapter path under the execution root, model ID and adapter ID must agree with both the evaluation and any KL summary. The reader checks the raw-response / scored-answer split when response text is present and checks the instruction count and aggregate strict accuracy when supplied.

**M6 accounting.** `wall_seconds` sums paired start-to-end durations across attempts, excluding queue gaps. It is unknown for an attempt without an end event. `runs[].systems` uses deduplicated observed updates. Generation throughput divides total fresh tokens by total `generate()` seconds, excluding weight sync, wake and sleep. End-to-end throughput uses recorded attempt seconds. These are separate from billed A100-hours, which require scheduler data. Fractions use active-token weights overall and per lag. Count upper clipping for ratio > 1.2 and positive advantage, lower for ratio < 0.8 and negative advantage. The `cascade.lag_metrics` format supplies `clip_upper`, `clip_lower`, `ratio_upper`, `ratio_lower` and `is_cap` with suffixes `_count` and `_fraction`. Validate integer counts against active tokens and pool counts before dividing. Verify combined clip counts against the two sides. Preserve raw reward sums and response denominators separately for each lag. `is_cap` includes equality at 3. The pinned trainer still emits aggregate `clip_fraction` and `is_capped_fraction` (pre-cap weight strictly above 3). It cannot resolve exact equality or split sides from these aggregates. The reader leaves missing side fractions null until the training writer emits the new fields.

**Live requirements.** Preserve the event history, terminal record, run metadata and checkpoint mappings alongside the scored files and bank summaries. The producer must verify actual weights, masks, cache bytes and checkpoint completeness. The offline converter checks the recorded identifiers. It does not read binary commit markers or tensors. The producer also remains responsible for reference freeze, fresh S2 adapter, group scaling and tested bias correction.

## B0 strict-prompt summary

Run `python -m analysis --b0 campaign.json --output report.json`. The UTF-8 manifest uses `schema` = `cascade-b0-1`, explicit `kind`, `timing_only` = false, `metric` = `ifeval_prompt_strict`, and the following fields.

- `prompt_keys` is the independent list of 541 distinct integer keys from the full benchmark. The timing subset is ineligible.
- `stages` maps SFT, RLHF, IFRL and MathRL to objects with `revision` and `tokenizer_sha256` (one lowercase SHA-256 or a filename-to-digest map).
- `traces` names a JSONL file relative to the manifest. Each line has `stage`, integer `key`, `mode`, `seed`, boolean strict prompt `correct` and boolean `truncated`. Include `instruction_correct` when available. The checker requires agreement with all instructions. For example, this **SYNTHETIC** cell is one sampled prompt.

```json
{"stage":"SFT","key":7,"mode":"sample","seed":1101,"correct":false,"truncated":false,"instruction_correct":[true,false]}
```

Sample mode requires exactly one cell per stage × key × seed 1101–1108 (17,312 cells). Optional `greedy` mode requires null seeds and complete coverage (2,164 cells). Duplicate cells, extra keys, mixed modes/seeds, missing cells and timing-only data are rejected. Greedy has its own diagnostic section and receives no reference comparison.

The sampled section reports each prompt's avg@8 as a percent, stage accuracy, signed and absolute deviations from 70.8, 50.1, 90.4 and 92.1, and strict >2-point flags. All six stage pairs report later minus earlier prompt changes in points, improved/tied/declined counts over 541 keys, and 00/01/10/11 transitions paired by **both** key and seed over 4,328 cells. The latter are binary sample transitions. Prompt averages are never thresholded to create binary outcomes.

**Producer needs.** Treat the 32-key B0 timing probe as diagnostic only. A separate full scoring pass must persist the prompt verdicts with stage, key, mode, seed and truncation, plus the full roster and provenance. Preserve generation settings and raw outputs for audit under the [launch contract](plan/launch-contract.md). This reader does not attest to generation settings or score response text.

## Integration against the pinned producer

The archived integration target is E0 `12e5987eea0289bac1e2627bc1bcd4e0861ee353`, including the formal evaluation and KL formats introduced in `a046b42`. The integration checks checkpoint, adapter, model, execution and bank identities on the pinned producer.

Run `python -m analysis.verify_e0` from the analysis repository with Python 3.11+ and that commit available locally. This separate CPU check loads a fixed list of source files and artifacts via `git cat-file blob` into a temporary directory. It reads no E0 checkout and uses no cluster, model weights, external services or network. Two labeled JSON lines keep the evidence apart.

**DIAGNOSTIC_ONLY — committed observations.** For the v1 repeat log, the two measured rollout means agreed with the separate `docs/g0/74165-recheck.json` counts of 23/64 and 59/64. The analysis never filled missing optimizer counts from those means. Canonical SHA-256 of the file-hash map in `cascade/qwen3.json` matched `docs/g0/74511-offline-merge.json` source ID `8922df67227a992c8624e60442f0b455a7a7e5804de384861f931e0d77025b85`. This checks the recorded source identity only. The merged diagnostic adapter is ineligible as S1.

| Committed artifact under E0 `docs/` | Audit result | SHA-256 of the Git blob contents |
| --- | --- | --- |
| `g0/74165-v1-R.jsonl` | 10 steps, missing consumed counts, finite state, DAPO and v2 identity | `fefb22c5a41632f171af5da466cfc9152c57e240ca2aef2e2c13ed8957a09b95` |
| `trace-k1.jsonl` | CPU test, 16 updates, 256 exposures, null stage and model ID | `14d12e6f3a8e8c9889c6edb272780301d5439319e20b8da9a0ffc01df2e19443` |
| `trace-k8.jsonl` | CPU test, 16 updates, 256 exposures, null stage and model ID | `3726e73a5bf8cb844dfb8527962a9bde7d41b79a1205de242d340ee5d0153783` |
| `trace-repeat.jsonl` | CPU test, 16 updates, 256 exposures, null stage and model ID | `05f7d815c33661ed6c8a037a3da5ef301c7ce77876e1e5ef3c8c29103deda141` |

**SYNTHETIC — producer-to-consumer test.** The pinned `cascade.provenance` writers create execution and checkpoint records from placeholder bytes. The test uses the pinned `evaluate.evaluate`, `kl.sample_reference` and `kl.score_checkpoint` functions with simulated generation, token scores, prompts and scorers. Training configuration and update rows are fixtures. The exercise runs the pinned Stage-2 protocol validator with placeholder weights, checks agreement with the producer's P1 grid and lag aggregation, and confirms that relabeling diagnostic summaries as formal fails. It does not bypass the producer's holdout hashes to create a formal result. No measured values from the diagnostic audit enter this second check. The stub strict checker receives text after the last closing thinking marker. A nonfinite attempt followed by a resumed crash leaves a failed run with one observed checkpoint at step 16. The converter recovered the following hand checks and withheld H1.

| SYNTHETIC quantity | Expected | Observed |
| --- | --- | --- |
| Frozen P1 grid ceiling | 6.49 rounded down once | 6.4 pp |
| Upper clip count | Sum 1 through 16 over 1,584 active tokens | 136, identical to the pinned lag aggregator |
| Raw reward by lag | 16 × 32 successes on 16 × 64 responses | 512 / 1,024 at lag 0 |
| MATH gain | 4 more correct out of 500 | +0.8 pp |
| Strict IF loss | 1 lost prompt out of 541 | +0.184843 pp, one 10 transition |
| KL per active token | 512 nats / 2,048 tokens | 0.25 nats, distinct from 0.5 per response |
| IF KL per active token | 1,536 nats / 3,072 tokens | 0.5 nats, distinct from 1.5 per response |
| Terminal state | Last attempt failed despite a saved checkpoint | crashed, H1 unavailable |

**Failure checks.** The tests reject conflicting terminal events, incorrect step or adapter mapping, stale model or adapter IDs, incompatible bank versions, wrong denominators and inconsistent prompt, instruction or answer fields. A missing execution or checkpoint file produces a partial export. A documented failed attempt retains its valid observations. The committed E0 artifacts contain no complete live I1/I2 execution, paired v2 evaluation, S1 identity bank or scored B0 sweep. No empirical H1, H2 or B0 claim follows from these checks.

**SYNTHETIC checks.** `python -m unittest analysis.test_e0 analysis.test_b0 -v` builds temporary inputs. Two complete synthetic arms round-tripped through conversion and the existing CLI. Expected and observed first-step IF loss was 100/541 points, MATH gain 0.8 points, and forward KL 16/4096 nats per active token. The B0 oracle recovered 17,312 sampled and 2,164 greedy records. SFT to RLHF changed by −12.5 points on all 541 synthetic prompts with 541 recoveries and 1,082 losses among paired sampled cells.

## Reading the report

- `runs` lists every expected arm. `raw_evals` preserves submitted checkpoint data, including conflicts. `points` contains chronological observations with shared step zero, gain = 100 × (current − S1) / 500 in correct MATH counts, loss = 100 × (S1 − current) / 541 in correct IF counts, and forward `kl` per active token. Missing values are null. Nonfinite numeric tokens from the CLI become text in raw data and invalidate affected numeric fields.
- `I1.completion`, `I2.completion` and, when planned, `R.completion` count fully recorded, uncollapsed runs over their own frozen counts. `I1.by_k` lists planned and observed denominators, terminal status, collapse, maximum gain, update-144 gain and loss and attempt time per arm. Missing, failed, collapsed and insufficient-gain lists are separate. Exact resumed step records count once regardless of key order. Conflicts invalidate that step and fail the run. Missing required data, nonfinite state and unrecovered crashes also fail. A missing reward makes subsequent collapse history unknown unless collapse was already established.
- For each update use the fraction of successes. Starting at 8 take the trailing eight-update mean. Compare each mean from 9 onward strictly against half the **previous** positive running maximum. A miss clears the streak and preserves the peak. The twentieth consecutive low mean is the collapse step. All-zero rewards fail the gain check without collapse. A complete trajectory with maximum gain below the frozen highest level (3 pp for legacy eligibility) also has insufficient gain. Incomplete gain history is marked unknown.
- `I1.fixed` contrasts k 8 minus 1 for each seed at all scheduled evaluations. `I2.fixed` contrasts beta 0.05 minus 0 at k 8 for the planned paired seeds only. `gain` and `if_change` are differences in changes, `loss` is the negative of `if_change`. Available observations remain visible when matching fails. Check `both_complete` and run errors before interpreting them. All four I1 k trajectories remain in `runs`.
- `transitions_from_s1` maps S1 to current. Pair `transitions` map low to high. Keys 00, 01, 10 and 11 count stable failures, recoveries, losses and stable successes by ID. Unknown pairing gives null. `nearest_transitions` uses the two named real checkpoints, earlier on interpolation ties.
- `matched` requires every designated run to complete without collapse and reach all P1 levels. A single failed, collapsed, missing or insufficient endpoint or interior arm blocks matched H1 and H2. The independent I2 comparison uses the same fixed levels on its paired runs only and never performs a seed test. `I1.sensitivity` uses the observed minimum of run maxima with width ≥ 3 pp. Its intervals and CV are descriptive. Any complete-case subset is marked exploratory and lists excluded IDs. Archived v2.1 inputs use their original observed grid. `first` and `last` record chronological upward edges with left gain < target ≤ right gain. A plateau counts only on entry. `weight` is the right endpoint's share for both loss and KL. These interpolations have no saved checkpoint of their own.
- `H1.first` uses D = R8 − R1 = L1 − L8 in points, positive favoring k 8. This supersedes the old loss contrast even on legacy exports. Paired two-sided t inference uses sample SD / √n, n−1 df, 95% CI and p-value. Report direction (lower > 0 favors k 8, upper < 0 favors k 1) independently of strict containment in (−3,+3). A beyond-margin claim requires the whole CI above +3 or below −3. The conservative pre-data margin reflects Cascade's Math-RL IF change of about 1.7 points and larger stage swings. A null test alone establishes no bound. Zero variance within roundoff leaves inference undefined. `design_power` reports noncentral-t power at fixed alternatives 1, 2 and 3 pp under paired SD 1.0 and 1.5. Step 144 always has its own observed and planned counts.
- `H1.conditional_prompt` fixes the MATH-derived weights. For each seed in order, reduce each sorted ID to its weighted paired difference, then draw 541 IDs with replacement per replicate. This uses the same draws across all paired checkpoints by linearity. NumPy PCG64 seed 20261211 generates 10,000 replicates per seed in sequence. Report linear 2.5th and 97.5th percentiles per seed and for the replicate-wise mean over the planned endpoint seeds. Unknown eligibility produces no interval. Prompt draws never increase the seed sample size.
- `H1.trend` reports exploratory per-seed retention slopes (−3R1 − R2 + R4 + 3R8)/10 and their t interval with df 4 (archived df 2). The k 8 minus k 4 retention contrast uses the same five common seeds (archived three). Its lack of significance cannot establish a plateau. The sensitivity uses seed fixed effects on **loss** across the full planned I1 grid, with the opposite sign convention and reported rank and residual df. Omitting k 2 removes this trend.
- `H2.rows` contains one first-crossing mean KL and mean loss for each of the 20 balanced I1 runs. Both KL predictors use the same IDs, targets and folds with 15 training and 5 held-out rows per k. The archived H2 core uses 12 rows with seeds 1–3 only. Both domains report slope and sign, fold extrapolation counts, whole groups outside the training range and pairwise disjoint arm ranges. Withhold a common-curve interpretation where arms lack KL overlap. `leave_k_out` and `leave_run_out` include fold IDs, predictions, training ranges, boundary extrapolations and MSE. Fit intercept OLS on KL alone and KL plus log₂(k), with training-only scaling and a training-only mean baseline. Pool squared errors before taking roots. Support requires KL-only in-sample R² ≥ 0.60, lower leave-k-out RMSE than the mean, and at most 10% relative reduction from adding log₂(k). At zero KL-only RMSE the ratio is null and the absolute reduction must be nonpositive. Treat roundoff within 64 machine epsilons of the outcome scale as zero RMSE and numerical ties as ties. Missing rows, zero training variance or deficient rank give inconclusive results.

## SYNTHETIC recovery evidence

| Independent oracle | Expected | Observed locally |
| --- | --- | --- |
| Balanced fixture with c = 384/541 and mean loss (2 + log₂ k) × seed × c | Mean D = −9c, five pairs, df 4 | −6.388170 pp with 95% CI [−10.568680, −2.207660] |
| Same fixture, retention slope and loss sensitivity | −3c and +3c | −2.129390 and +2.129390, sensitivity rank 6, residual df 14 |
| Same fixture, math R² and pooled RMSE IF minus math | 98/153 and −√(220/9) × c | 0.640523 and −3.509329 pp, 20 rows per domain |
| 12, 16 or 19 observed I1 runs under a 20-run freeze | No full matched estimates | 8, 4 or 1 missing, fixed-step observations retained |
| SYNTHETIC lower P1 mean 3.79 | Truncate once to 3.7 | Levels 0.74, 1.48, 2.22, 2.96, 3.7 |
| SYNTHETIC v22, mean gain 3.84 | IF minus math RMSE −√(20/9) × 384/541 | −1.058102 pp on the 12-run core with both 14 and 16 I1 runs |
| SYNTHETIC slopes 1, 2, 3 with endpoint-only slopes 4, 5 | Mean retention slope 2, loss sensitivity −70.5/24 | 2 with df 2 and −2.9375 with rank 6, residual df 10 |
| SYNTHETIC recovery reaching half the peak | Streak clears, original peak remains | Collapse 51 |
| Gains [0,4,2,6], losses [0,2,6,10], target 3 | First 1.5, last 7 | 1.5 and 7, right weights 0.75 and 0.25 |
| Differences [3,4,5] | Mean 4, df 2, interval about [1.516,6.484] | 4, df 2, [1.515862,6.484138] |
| One positive reward mean followed by zeros | Peak at 8, lows 9–28 | Collapse 28 |
| Eight ones followed by zeros | Step 12 equals half, lows 13–32 | Collapse 32 |
| KL-only fixture, 6 extra losses per eval, mean eval index 5.4 | D = −3240/541 points, KL-only R² 1 and RMSE 0 | −5.988909, 1, 0, ratio null |
| I2 fixture, two fewer losses per eval | Each pair −1080/541 points | −1.996303 for both |
| Balanced x = seed, y = 2x + log₂(k) | R² 32/47, leave-k-out KL RMSE √(20/9), augmented 0 | 0.680851, 1.490712, 0 |
| k-dependent fixture | Adding k eliminates residual error | 2.621930 to 0, H2 unsupported |
| Hold out k 8 then increase its targets by 1,000 | Training mean 5, identical predictions | 5, unchanged |
| Equal KL and mean prediction errors | No strict win | Tie after accounting for a 2.2 × 10⁻¹⁶ rounding difference |

The tests also cover nonpositive overlap, the exact 3-point boundary, repeated endpoints, failed resumes, unknown pairing, shuffled IDs, synchronized resampling, degenerate designs, failed arms and H1 decision branches. These checks establish synthetic recovery only.
