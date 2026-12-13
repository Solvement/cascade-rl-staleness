# Course production campaign, December 13 UTC

Owner decision e297 supersedes the IF8 short-window restrictions for production. The training, analysis and promotion criteria continue to apply. The historical IF8 bundles are unchanged. Jobs use only the course account on NYU Burst. CPU work uses n2c48m24 and each GPU request uses one c12m85-a100-1 A100. The production directory is `/scratch/$USER/Project3/production-acc6fc6`. The parent holds shared weights, overlay, data and evaluator assets. The production directory has separate runs, logs and temporary files.

## Inputs and launch

The initial source archive was built from `acc6fc6` with SHA-256 `93efa61d4524c4ed61962fd1c4b8ee28f4078f10698c795821eb80e51a20237e`. The six data hashes matched `hpc/data.sha256`. The deduplication report SHA-256 was `ddeb3c3d3080fadb8f4655ddf948fa0d9b3198e3ffaeb6f68da706db0a42ee8f`. The initial course check found only the zero-GPU Jupyter entry. There was no completed or active S1, production B0 or MATH filter.

| File in production | SHA-256 | Role |
| --- | --- | --- |
| cascade/train.py | e4ea18542105ac65648f023645bc6e726ac6d444a64b44e2b75e9970dc353b70 | Original production trainer with integer external-launcher seed |
| hpc/submit.sh | 643bdaec2ee8519e16bbc1c5f308899b12f264315e6823202a8d71a9d3336d9e | S1 invocation from acc6fc6 with the sbatch flag changed to `--requeue --open-mode=append` |
| hpc/gpu.sbatch | dafa2deb0420b2b34c5a3efead0c35c29ff78238eeaf51d10991dce506387fba | Append per-second device observations on same-ID restarts |
| cascade/filter_evidence.py | 41ce2563533b6677002b69752a5d4f5ba09eec7609560fc31c062647e872bbed | This branch's cascade/filter_math.py under a fresh name to keep the original deployment intact |
| cascade/b0_production.py | 1e745f98a6457006b4f0f2654f8558ab2b0fe6e8ad0ad44a129b7cc5e9d8645c | Four fixed 8B stages, official strict scoring |
| hpc/b0-live.sh | 803f823c769f6611bf15bf0fb4ea54124765ed38b1ab2c5190d0f69598cc12d7 | Greedy publication followed by sampled passes and joint export |

- S1 uses `WALLTIME=10:00:00 bash hpc/submit.sh S1 --run`. Preserve all 96 updates, save every 8, seed 100, k 1, b 8, 8 completions per prompt, LoRA 64, 2048 tokens, microbatch 2, LR 1e-5 with 10-step warmup. The first eight updates belong to the production run. Keep the first 512 raw responses and eight metric rows for independent review. Read driver observations from `logs/<id>.gpu.csv`, batch events from `logs/<id>.out`, and framework and generation observations separately from `runs/v22-S1-k1-s100-b8/metrics.jsonl`. A one-second sample can miss a transient peak. The trainer refuses a fresh run over existing step logs or checkpoints. A controlled resume requires a complete checkpoint and matching run spec.
- PLAN v2.2 D9 requires the **base** Qwen3-1.7B snapshot `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` for filtering. Use the 6,947 deduplicated training prompts, leaving 200 validation and 256 KL prompts untouched. The four original draws per prompt, temperature 1, base seed 42 and per-prompt hash seed are unchanged. Persist all outputs alongside decisions in the same SQLite transaction. Audit rows in `data/math_filtered.responses.jsonl` include input, gold, sample index, prompt identity, seed, raw response and reward. Require full coverage, validated hashes and at least 3,000 prompts with 1–3 passes. The merged S1 zero-variance rate is a separate measurement.
- B0 uses the isolated `runs/b0-live` campaign after verifying 14 shards at `9b379bd8f8ecb1feb19825efefe319bd30d8a223`. Greedy coverage is 4 × 541 and sampled coverage is 4 × 541 × 8. Keep `runs/b0-greedy-verified` before sampling. Never import old timing responses. The standalone producer verifies committed cells before resuming and refuses mixed protocols.

## S1 first checkpoint

Job 76343 loaded CUDA on b-19-35 after three configuration failures. The engine logged seed 100, slept, restored weights and restored KV blocks. First update 69.85 s, 8,621 generated tokens, 123.42 tokens per wall second, initial warmup LR zero. The second update had LR 1e-6 and a nonzero gradient. On eight reference probes the disabled adapter comparison after update had max absolute log probability difference zero. This comparison uses the S1 training base. The later merged-reference test is separate.

The original 8-row metrics and 512-row response snapshots in private scratch were independently rehashed and summarized locally with `hpc/summarize.py`. The trace covered eight complete groups on each of eight updates, 64 unique groups and 193,100 generated and consumed tokens. Mean and median times were 75.84 and 79.95 seconds, including generation, with 318.27 tokens per wall second and 443.08 tokens per decode second. Independent one-second device observations through step 8 peaked at 17,012 MiB of 40,960 MiB. PyTorch allocated and reserved peaks were 17.56 and 18.22 GiB. Allocation accounting can include sleeping vLLM blocks. The three quantities are distinct.

Checkpoint 8 contained adapter weights, optimizer, scheduler, RNG state, trainer state and the committed rollout marker. Adapter ID `9df5909c9a0a0ec5cf3b9237a885a9dcc1e3b8a7792db05b135b01b2a7468ff7`. The uninterrupted run continued past this checkpoint. No real restart is claimed.

### Independent model blind review

The [de-identified comparison](76343-audit.json) records the fixed e271 selection, input digests and all update times. The reviewer saw 50 unique groups with shuffled opaque IDs. Both frozen file hashes, unique IDs in both directions, binary decisions and nonempty reasons were checked before opening the private mapping. All selected fields matched the original rows. The reviewer agreed on 49/50. This sample does not establish verifier accuracy for other prompts.

| Blind decision | Training 0 | Training 1 |
|---|---:|---:|
| 0 | 21 | 0 |
| 1 | 1 | 28 |

The one disagreement was the only postscript in the blind subset. The model treated a bold heading followed by punctuation as separate from the postscript body. The frozen RLVR adapter's `verify_postscript` requires the literal marker at the beginning of the final line after optional horizontal whitespace, followed by nonempty text. The heading fails that condition. The vendored IFEvalG PostscriptChecker searches without the same line-start anchor and accepts it. Across all 16 postscript responses in the original 512, the native checker accepted 16 and the frozen adapter accepted one. This describes a systematic rule difference, not 15 additional independent reviews. Replaying the frozen reward on all 512 responses reproduced all stored scores. No training reward was edited. The source, reasons and mapping remain outside the repository.

### Post hoc sensitivity

| Question | First eight S1 steps |
|---|---:|
| Independent model blind verdict agreement | 49/50 |
| Discrepancies on same-rule replay | 0/512 |
| Discrepancies when substituting native postscript matching in the postscript subset | 15/16 |

The [post hoc counts](76343-postscript-8.json) hold the text and every other rule fixed. Both postscript groups changed, with 15 zero-to-one changes and no one-to-zero changes. One previously homogeneous group stayed homogeneous, changing from all zeros to all ones. One previously mixed group became homogeneous. None became mixed. Across 64 groups, active groups would change from 20 to 19. Matrices in the sensitivity file use frozen rows and alternative columns ordered 0,1. This local comparison cannot estimate global error or counterfactual training effects. The training adapter remains frozen. Formal strict IFEval uses Google's separate evaluator at `4f8b1d34`.

## Gates

### Strict replay failed on 76421

The [state comparison](76421-comparison.json) and [aligned differences](76421-replay-diff.json) came from independent CPU inspection after Slurm FAILED. The copied checkpoint-8 hashes passed, both run specs were byte-identical, and the 512 post-restore identities and prompt ordering matched. The first 64 texts and rewards matched by exposure. The first observable discrepancy among update statistics was the step-9 gradient norm (0.11849011480808258 versus 0.11849016696214676). At step 10 the first different text was exposure 576, group 72, sample 0, at zero-based Unicode character offset 358. Steps 9–16 contained 240 changed texts, 8 reward increases and 13 decreases. Equal texts never changed reward. No completion token IDs were recorded in this version. The digest of the isolated per-exposure text hash comparison is `a55eefbac6935bffba786234d388585e4c99edeca690ac685857d6e726c74ae3`.

Transformers 4.52.4 Trainer source SHA-256 `3595e63ece37b3a8b7ae6e80231fe4014d1789e7ce373dda7b618593b736fcd7` matched the local copy. The procedure initializes the policy and vLLM with seed 100, loads the PEFT checkpoint, restores optimizer and scheduler, and skips consumed batches. On mid-epoch resume, Trainer restores Python, NumPy and PyTorch CPU and CUDA RNG after fetching the next batch and before its training step. vLLM generation receives separate per-request seeds. For step 10 they are 100000876–100000939 by source, with no runtime seed log in these two jobs. The original continuation targeted 96 steps and the replay targeted 16 with the same 10-step warmup and constant LR. At checkpoint 16 both schedulers and all four saved RNG states matched. All 392 optimizer counters were 16. Adapter weights and optimizer state differed. Neither run captured post-load live state before step 9, so the first cause remains unknown.

At 03:01:57 UTC the replay wrote a complete application record. At interpreter teardown the log showed the undestroyed NCCL group warning and a SIGABRT from `CUDAPluggableAllocator::raw_delete` via `MemPool::~MemPool` and `Py_FinalizeEx`. The job and batch failed. The original S1 uses this same teardown path. At 03:04:20 a separate snapshot preserved the first 40 metric rows, 2,560 responses, original output and device logs, plus file manifests for checkpoints 8 through 40. The running production files have not been patched.

The installed V0 allocator retains (pool, allocator) pairs. Code in `2504dd4` restores sleeping allocations, drops the engine, tears down distributed state and releases pools while retaining their allocator owners. The destructor ordering is a hypothesis. No forced exit or failure suppression is used. Superseding the unsubmitted one-step check, `e298572` (archive SHA-256 `800e61f3e5dbefd696d5f0fd713995c6b52a09014995162776cbde83b65b05a3`) runs Full-1, Full-2 and Resume-8 serially as separate processes with a 96-step schedule, stop callback at 16 and save interval 8. The third uses the first run's independently hashed checkpoint and trace prefix. The comparator checks live pre-step-9 hashes against saved values, runtime request seeds, tokens, rewards, gradients and endpoint state. A successful diagnostic job can still find strict inequality. No role in training or model selection is assigned to its checkpoints.

### Original strict baseline

Job 76450 evaluated only the missing base panel, after confirming 76421 ended before evaluation. It scored 372/541 (68.7616%) in 141.84 s of evaluation, with 197,904 response tokens. The formal merged endpoint needs at least 400/541 to gain five percentage points. Benchmark SHA-256 `e3da06a7d2b707305ffd8954407909e7a1a8aa7382bd4c0848fb5ab5ebcb20d3`, trace `a8185aac2c2e7616504d861f472a0e6e011e13724a14b9de6340e1d4331d8b81`, summary `e507d738fc3c617cf952182586789f37c10ae6b841cce323f9cb7e4b65214575`. The base model ID is `8922df67227a992c8624e60442f0b455a7a7e5804de384861f931e0d77025b85`.

### MATH pool below threshold

The [independent file reconciliation](76348-draws.json) confirms **1,922 eligible prompts out of 6,947**, short by 1,078. Counts in order from zero to four successes were 1,214, 552, 566, 804 and 3,811. The producer generated 21,446,721 tokens in 4,637.66 s (4,624.47 tokens/s) with 4,711.43 s in the batch loop. The sampled device peak of 40,462 MiB belongs to inference only. Use `sha256sum -c hpc/data.sha256` and `python -m hpc.check_draws data` to repeat the checks. The latter prints the evidence and exits nonzero on the count gate.

All six prefilter hashes matched. All 27,788 draws joined the original prompt and target, deterministic seed, index and decision record. Each of the 6,947 normalized prompt IDs appeared once in the training input. There was no overlap between training, 200 validation prompts and 256 KL prompts. The kept rows are the ordered subsequence with one to three successes. This checks stored decisions and integrity. It does not independently grade the responses. Keep the original state DB, output, decisions, response sidecar and summary untouched. No expansion, alternate sampling, math RL or P1 is implied by completion of job 76348.

### Full-1 probe error and correction

Job 76456 saved eight updates but failed on the first pre-step-9 write. The diagnostic referenced an undefined local `trainer` instead of `self`. The exception path then detected unreleased V0 allocations. Its execution file recorded the secondary exception. No valid three-way comparison exists for that allocation. Version `36cf2c6` retains the first exception and attaches the teardown traceback and residual counts by tag. It drops the V0 worker's KV and model references and removes only its own Qwen rotary modules from the process cache before releasing the pools. The installed V0 sources confirm these references exist. Their individual contributions to the failure were not measured.

The seven focused CPU tests include both continuous and restored step-9 probes using the actual writer, with model hash readback, request seeds, sampler position and RNG checks. The tiny fixture also exercises an epoch boundary, where both paths consume a CPU RNG draw for a new loader. Production step 9 is inside the first epoch. The revised isolated job uses archive SHA-256 `a59e4fdf43db60cbad3437d2242dbacbb1f8f21296e1373b1f8d1e8a1c979c98`. No mismatched or incomplete prefix receives a pass.

The checkpoint replay uses `hpc/s1-replay.sh` in an isolated directory. It verifies every copied checkpoint file against the source, replays steps 9–16 with the same warmup and constant LR schedule, and compares the original and resumed trace, optimizer, scheduler, RNG, adapter tensors and rollout state via `hpc/check_resume.py`. The original-base strict IFEval invocation uses an explicit pinned model; only the merged S1 and downstream runs can use the formal merged-ID flag.

The math audit follows the research decision at SHA-256 `df1d70a10326e0e10db962064ea17590a29cb01bffd878df226b4ce86bc8d98c`. Use `python -m hpc.math_audit` on a completed, consumption-checked 16-step k=8 G0 trace with the intended batch and reloaded S1 ID. The 50 selected groups use the predeclared `math-audit-20261212` ranking. Planned coverage is 25/25 across waves for b=8 and 31/19 for b=16. Verify the realized trace against the filtered file before preparing a review. Keep the mapping in a separate private directory, with no reward or parser result in the review. Denominators after unblinding must exclude indeterminate cases, reported separately.

## B0 length diagnostics

The first committed SFT greedy batch took 955.60 s for 40,918 tokens. Of 32 responses, 31 ended in native EOS 151645. The remaining response had 40 input and 32,728 generated tokens with finish reason length. Neither 151645 nor 151643 occurred in its output. There was no PAD 151643 in any of the 32 responses. The SFT generation file lists 151643, which the tokenizer and model identify as PAD. Runtime V0 0.8.5 used EOS 151645, no explicit extra stop IDs and `ignore_eos=false`. The engine template digest `87a2728cb8dc9fe424d624542f6060ec05a1d285ebbec578bb078900e33396b5` and 541-request digest `b62f73a12647f5a7d3edac9df98cf64b85222b863e6547ffe4b490b34b2b5588` matched the pinned inputs. The length limit explains why the response ended, but the evidence does not explain the absence of EOS. Do not extrapolate from the older IFRL timing subset.

Read-only `python3 hpc/b0_progress.py runs/b0-live logs/76368.out` checks committed batch hashes and timing joins and reports operational counts per stage and mode. Supply all matching logs if the campaign spans multiple jobs. Timings exclude startup. Only the strict exporter can certify a complete panel.

## Promotion

Only merge checkpoint 96 after a successful run. Verify the standalone reload ID, report fusion and reload drift, and compare strict IFEval against the pinned original base. The S1 gate needs at least +5 percentage points. P1 requires the reloaded ID, the MATH filter and the other research checks, with k 1 and 8 crossed with seeds 101 and 102. No queue or provisioning event counts as a model update.

## Balanced freeze after P1

`cascade.protocol.freeze_balanced(path, *, stage1_id, batch, shared_lr, budget_ok, p1, if_cadence, initial_p1=None, synthetic=False)` requires four completed P1 cells with gain and no collapse. It calculates the gain grid, records the current nanosecond timestamp and writes a new file exclusively. The ID is SHA-256 of the entire Python `json.dumps(p, sort_keys=True, separators=(",", ":")).encode()` payload. Keep the returned ID outside the file. The analysis plan must consume the identical timestamp, S1 identity, learning rate, batch, cadence, grid and P1 means.

This design requires the literal balanced design, zero cuts, integer seeds 1–5 and five runs for each k in [1,2,4,8], two R and two I2 runs. Earlier unmarked protocols retain 5/3/3/5. Neither the trainer version nor two partial markers establish a balanced matrix. P1 still uses its earlier independent freeze.

[SYNTHETIC protocol](SYNTHETIC-protocol.json) was produced with the real writer and analysis fixture gains from `68bf0b7`. Expected ID `29fb7c1bbe74f6acdb39619f01a76b5425f400e145f43d5bf5870b5a59a40d0c`. The fixture cannot train. Recreating the same inputs at a later time produces a different ID. To run the exchange test, point `CASCADE_ANALYSIS_ROOT` to an extracted archive of `68bf0b7:analysis` with its parent directory on the import path, and run `python -m pytest tests/test_balanced_exchange.py tests/test_protocol.py` with SciPy available. Six disposable failed-run cases pass through convert, read and analyze. They cover the four added interior cells and both R seeds. None are experimental results.

## e352 fixed math pool

[The original 76348 result](76348-draws.json) failed the 3,000 question rule. The e352 exception authorizes only the unchanged ordered 1,922-question pool with eight prompts per update. Run `python -m hpc.verify_filter data --revision e352 --batch 8 --steps 16` to verify all four byte digests. The legacy call without a revision still enforces 3,000. The stage-2 protocol and each run store the exact draw ledger and output hashes in `math_pool`. The diagnostic also requires the standalone reloaded S1 identity. P1 and I1 remain subject to separate gates.

[The new synthetic fixture](SYNTHETIC-e352.json) has canonical ID `dc06cf29a5235037cc169c6f96ad190fad4beecf6cf41fd62a92b12a756770a4`. It is ineligible for training. [Projected positions](EXPECTED-e352.json) are zero-based indices into the pinned output, produced by `python -m hpc.pool_order NEW_FILE --expected`. The first 1,920 shuffled positions form complete waves for every k. I1 uses the first 1,152 per seed. R consumes one group of eight prompts eight times per wave, or 144 fresh prompts over 144 updates.

For observed consumption run `python -m hpc.pool_order NEW_FILE --run RUN_DIR SLURM_STATE` with one pair per cell, using independently reconciled parent states. The report joins exposures to rewards and prompt positions, checks within-seed pairing and reports inter-seed intersections of completed P1 and I1 streams. Every valid recorded prefix contributes its own lengths. Initial and later policies have separate fresh group denominators. The consumed denominator includes all repeats. Zero variance means all eight rewards agree. Do not present the projected positions as observations.

## Selection rule after 76343 (e362, recorded before any diagnostic score)

The first production attempt reached 96 updates. Its process aborted in the PyTorch CUDA pluggable allocator during interpreter shutdown. Slurm recorded FAILED. Keep 76343 and every failed attempt in the ledger even if the application recorded complete. The original adapter may only support a separate failed-run diagnostic after a full integrity check. No score, high or low, can promote it to stage 1, select a rerun or change any setting. No diagnostic checkpoint may enter a formal run, bank, P1, or acceptance statistic.

Once isolated processes demonstrate clean teardown with the same algorithm and precision, check for outstanding or duplicate work and adequate course balance. Start the replacement independently from the original pinned base, seed 100, k=1, b=8, eight completions per group, rank 64, 2,048 generated tokens, LR 1e-5, ten warmup updates and the full 96-step schedule. Save every eight steps. Keep the first fully valid run with clean process and Slurm exits. Record its own eight-step timing, memory, groups, responses, checkpoint evidence and blinded sample separately. Strict replay is a separate gate. Report twin drift without changing tolerances. P1 stays paused.

## e365 formal source seal

[The failed 76343 record](76343-terminal.psv) contains every UTC row of the six-column capture. Its bytes hash to `61d9282cfcd406f621bf43d2b5af6b7db6bc6fda1aa368552d91bb550f4bacbd`. The raw process log remains private. Its SHA-256 and those of the original event, traces and 12 checkpoint manifests are in [the integrity report](76343-integrity.json). The application marked itself complete. Its Slurm parent and batch each failed with exit code 1:0. No merge or score is permitted. Its [96-step profile](76343-summary.json) and [postscript-only sensitivity analysis](76343-postscript.json) describe a failed attempt. Out of 31 relevant groups, 25 changed. The native checker reversed 133 negative results and zero positive results. One constant group became mixed and 14 mixed groups became constant, changing 191 active groups to 178 out of 768. This post hoc calculation neither edits the training responses nor changes official evaluation.

Only the first valid replacement can proceed. Reject an incomplete or failed attempt irrespective of application status. A valid replacement with fewer than 400 strict passes out of 541 must be reported and held. It cannot be rerun for a better score.

After terminal reconciliation, store the unmodified output from `TZ=UTC sacct -D -nP -j "$job" -u "$USER" -o JobID,DBIndex,State,ExitCode,Start,End` once as `s1-terminal.sacct` in the new run directory. Keep the original `logs/<job>.out`. The header must identify the job, run and number of earlier configuration-only requeues. A step without DBIndex requires unique time ownership. The final parent and its only batch must complete with 0:0. The accepted step end tolerance is two seconds. Original run, adapter and checkpoint records and the application interval are checked independently.

The merge publisher accepts only the original checkpoint-96, verifies the evidence again after reload, and stamps `diagnostic_only=false`, `s1_source`, and `s1_source_id`. No diagnostic publication path exists. Both source and checkpoint digests use SHA-256 of UTF-8 Python JSON with sorted keys and comma and colon separators. The checkpoint digest covers the filename-to-byte-hash dictionary of every direct file. The remaining file digests cover unmodified bytes. Preserve the externally reviewed source ID in an independent regular file outside both the run and candidate. Provide its path as `CASCADE_S1_SOURCE_ID_FILE`, the frozen ID as `CASCADE_S1_SOURCE_ID` and the original run as `CASCADE_S1_RUN`. All formal consumers recheck original evidence. The reload content ID remains the model ID. Actual balanced freeze also requires `stage1_model`. A self-reported source ID alone cannot authorize a later stage.

[The synthetic exchange file](SYNTHETIC-e362.json) holds examples with zero and three pre-batch requeues. The `files` values are UTF-8 strings for a disposable run directory and `log` supplies the exact synthetic process log. Write without newline conversion. The synthetic adapters contain no trainable weights. To reproduce the cross-check set `CASCADE_ANALYSIS_ROOT` to a temporary extraction of `c0f551f:analysis` (parent directory on the import path) and run `python -m pytest tests/test_s1_source.py`. The raw 76343 terminal record is the negative case. Its log is never published.

## V0 exit evidence

The [PyTorch pool destructor](https://github.com/pytorch/pytorch/blob/v2.6.0/c10/cuda/CUDACachingAllocator.cpp) calls the pool allocator when returning its segments. In [vLLM 0.8.5](https://github.com/vllm-project/vllm/blob/v0.8.5/csrc/cumem_allocator.cpp) the extension borrows Python callables without owning them. The [Python context](https://github.com/vllm-project/vllm/blob/v0.8.5/vllm/device_allocator/cumem.py) passes transient bound methods. Holding the containing allocator instance alone allows those method objects to die. The [upstream fix](https://github.com/vllm-project/vllm/pull/22724) keeps the methods alive.

The 76343 and 76421 shutdown traces include raw_delete and SIGABRT. In isolated 76486, Full-1 reached 16 updates with all eight live vs saved state checks equal before step 9. Its residual check failed with 102 weight and 28 KV allocations. In 76561 the no-update check confirmed zero active tensor bytes across those 130 pool segments after releasing aliases. The process then took SIGSEGV. These observations localize failure to teardown but do not prove a common cause for every exit. No results were promoted.

The 7a63719 trainer pins both exact bound methods on the singleton before constructing the engine. All allocator owners remain live until pool disposal and the check for zero outstanding blocks. The initial no-update subprocess inside 76564 returned 0 at 04:27:03 UTC. Its training processes still require separate verification. The 8c51115 replacement tree uses the same cleanup and IF path, with an additional source ID for later math runs. SHA-256 of the replacement source archive is `245e1dfd69278398644448ae175d3ce50003c87ce40516494fef9ec98e0ce539`. The six data hashes and cleanup source matched before launch.

## Replacement S1 attempt ledger and first eight updates

The e362/e365 rule predates the replacement. Original attempt 76343 had three pre-batch requeues, a failed parent and a failed batch. It remains excluded. No merge or score was requested for it. At 04:48:36 UTC the only existing S1 accounting rows belonged to 76343. Both V0 pools had closed with no outstanding allocations after the first isolated 16-update process of 76564. That process exited zero and its trajectory and checkpoint verification succeeded. The other running A100 was B0.

At 04:48:48 UTC the first replacement, 76595, was submitted from the separate replacement-8c51115 tree. The application starts from the pinned Qwen3-1.7B base with seed 100, k=1, b=8, eight answers per group, r64, length 2048, ten-step linear warmup to 1e-5, a 96-update horizon and checkpoints every eight. No failed checkpoint was reused. Configuration was seen at 04:49:11, the batch header at 04:50:04 with zero restarts and a 40 GB A100, CUDA weight loading at 04:51:36 and V0 sleep at 04:51:45. The first finite update took 75.31 s.

The eight step durations in seconds were 75.31, 81.19, 91.66, 86.67, 90.75, 88.09, 40.82 and 74.82. The total within-update time of 629.31 s excludes initialization, writing checkpoints and teardown. Mean and median were 78.66 s and 83.93 s. There were 184,766 fresh and consumed response tokens, 410.70 tokens/s in generate and 293.60 tokens/s over the update clocks. All steps were finite. Each of 64 groups had eight responses, 17 groups had nonconstant rewards and the sum was 260/512. The eighth update had no group with different rewards. The disabled-adapter post-update check had zero maximum error against the base. It cannot establish a merged reference.

The 740 device readings at roughly 1 Hz from 04:50:04.976 through 05:02:24.608 UTC peaked at 17,012 MiB. This interval ends before the checkpoint directory timestamp at 05:02:25.399. Sampling can miss transient peaks. Phase snapshots after generation reached 16.61 GiB, after sleep 4.71 GiB. Independent framework allocated and reserved peaks were 17.56 and 18.22 GiB.

| Sealed artifact | SHA-256 |
| --- | --- |
| First eight metrics | `7b9a36dfefcd351e3185568cb3f9f36ab3826784cc96c84593cfdbc03fd27a16` |
| First 512 original samples | `a3f47cb48bc2ae2faa470e07392251f8ef3b8b9ea5f42133f1c420c0c82e197f` |
| Checkpoint-8 manifest of 17 files | `01c73c5138e03508c54363f96fe3b2b5ca97eb9f238cc7637f054104d68e0206` |
| Blinded cases | `7e0f168f1ba18627643ae36b38074886d5291c1757e1e28cf851041add099629` |
| Pre-unblinding independent model verdicts | `210a07551801c9e58a8e987a7894bb7e57886b5bc47fb0c4e833cbb705b70a34` |
| Private comparison record | `0e0ef1b39f167e7591296791b25aa9c39d76ca0c2e17dda0542437b58104d0b5` |

The frozen e271 selection covered 50 different groups and all eight updates. Case IDs and presentation order were randomized again. Before joining, we checked the source, selection, mapping, case and verdict hashes and all 50 unique cases and reasons in both directions. The independent model review agreed on 49/50. Rows of the confusion matrix are blind decisions 0 and 1, columns are recorded rewards 0 and 1. Counts were [[21, 0], [1, 28]]. The disagreement involved a heading before the postscript marker. Training requires a marker starting the final line after optional whitespace. The review accepted it in the body after the heading. The training rule replayed exactly on 512/512. The two review sets share 50 prompts and 28 exact prompt-response pairs. Their agreements cannot be pooled as independent observations.

Post hoc, replacing only the postscript predicate changed 14 of 16 responses in two groups from zero to one, none in reverse. One variable group became constant and none changed the opposite way. This local sensitivity does not estimate overall error. The formal IFEval scorer uses the pinned Google checker. Neither scorer changed.

## Strict trajectory comparison, 76564

The same A100 on b-19-9 hosted four successive processes with the 7a63719 lifetime fix. The no-update process and all three prefix processes closed both V0 pools with zero outstanding blocks. Full-1 ran 04:27:03–04:48:09 UTC, Full-2 ran 04:48:36–05:09:13 and Resume-8 ran 05:09:49–05:20:50. Each returned zero and passed its separate artifact check. Slurm recorded a clean exit at 05:21:27. These are diagnostics under the original 96-step schedule. No parameter, precision or kernel choice changed between arms.

**The predeclared strict comparison failed.** No P1 or derived acceptance can proceed on this evidence. The [comparison](76564-comparison.json) and [independent read-only check](76564-observed.json) use zero-based exposure IDs and token offsets. The latter also includes 70 per-file hashes. The summary below counts responses with different token sequences, not individual differing tokens.

| Compared with Full-1 | First recorded training difference | First token difference | Different sequences / texts | Different rewards |
| --- | --- | --- | ---: | ---: |
| Full-2, steps 1–16 | Step 4 grad norm 0.3127823770046234 vs 0.3127928674221039 | Step 5, exposure 265, offset 12 | 443 / 1,024 | 39 / 1,024 |
| Resume-8, steps 9–16 | Step 10 grad norm 0.22040699422359467 vs 0.22039419412612915 | Step 11, exposure 640, offset 116 | 192 / 512 | 13 / 512 |

The two uninterrupted runs agreed on the recorded training statistics through update 3. Their prompt hashes and actual request seeds agreed throughout. At step 4 only grad norm differed among logged training statistics. At checkpoint 8 and immediately before sampling step 9 their adapters and optimizers already differed. The model state hash consequently differed too. Each matched its own saved state. These observations cannot identify the first differing kernel or arithmetic operation.

The paired resume used the verified Full-1 checkpoint 8. Before step 9 the live adapter, optimizer, scheduler, Python, NumPy, CPU and CUDA RNG states, rollout boundary, policy state and prompt IDs all matched Full-1. Step 9 request seeds were 100000812–100000875 in both cases. All step 9 recorded training statistics agreed, and all 128 requests through step 10 matched on prompt, seed, generated tokens, text and reward. The first visible deviation was again a grad norm. Neither comparison contained a different reward for matching text. At step 16 both comparisons showed unequal adapter and optimizer hashes with equal scheduler, random state and rollout hashes. No native vLLM generator-state dump or per-kernel trace was captured. The control demonstrates variation without a restart, and cannot exclude an additional recovery defect.

Stored SHA-256 values are `8978b2ba1fdad3026e17999d1d7aafc5ed59407b2fae62854304950215bcf7c4` for the job log, `d2d8de9be537665357b1857bbc6392c10856ba05875d32ac6ed6b9e76884f374` for the device trace, `9a9c54ed48638a6e8a3475ca9aef24be7563ed64bae48747d67b6ed1141e41f3` for the original comparison, and `c783feeda140c66bd3600d2b541379463b7acc27762b72fd9e41f0db36711ff6` for the supplement. The latter can be reproduced with `python hpc/twin_observed.py runs/twins` in the original comparison tree after termination. It excludes timing, throughput and memory fields from equality checks. Retain the private traces in place.

## 76595 application evidence before accounting

On 13 December at 06:50 UTC the owner dashboard reported Completed after 01:59:50. One batch banner recorded zero restarts. Both V0 pools closed with zero outstanding allocations. There was one application start, no resume, one complete event and a matching final execution record. The raw Slurm allocation and step outcomes must still be reconciled. Never promote a model on these application observations alone.

The original seed-100 prompt order, raw group and exposure IDs, targets, metrics and rewards agree across 96 finite updates, 768 groups and 6,144 completions. The first 512 response bytes match the prior blind selection archive. There were 190 groups with differing rewards and 3,415 positive responses. The update clocks total 6,963.93 s, with mean 72.54 s and median 78.39 s. The process clock spans 7,115.36 s. Generated and consumed tokens each total 2,332,534, with throughput 334.95 tokens/s on the update clocks or 471.79 tokens/s in generation. The one-second device trace peaked at 18,130 MiB. This discrete series can miss transient peaks. Framework peak allocated and reserved memory were 17.60 and 18.35 GiB. The disabled-adapter check matched the original base.

The 12 checkpoint directories each listed 17 files. All 12 original metadata records and trainer states showed the expected step and target of 96. The complete final checkpoint was copied through Files, including its 392 finite adapter tensors, 392 optimizer counters at 96 and scheduler at 96. Its rollout buffer was empty. Early copies of two still-downloading files were isolated and excluded. The completed copies matched the downloaded files byte for byte. The adapter digest matched its training record. The earlier eleven checkpoints still need full byte-level verification on Burst.

| Private file or canonical digest | SHA-256 |
|---|---|
| Local inventory of 68 files before accounting | `f91a4de8385dbdab486c34160979cb2624c43bcb7304ae100b4381a9b679d9a1` |
| Checkpoint 96 file map | `8c4466c92526525bf3b164c0494db69e24b2a85684574b10d43d762b369379d9` |
| Adapter | `4aa00aae783ba8f48e88c1896526c41bfdcf5329f091e0c51752c521b9443717` |
| Job log | `129ed2a8e5bea9d5ab0ab2e71eb73eafee75250610e8e6d4137ab4081b7613bd` |
| Device trace | `fc9e96f4a8dd8aad655b5b18a21958de61bbe2d9c63b0fce0ca30b7f6b9109bb` |
| Metrics | `0eb9051599f9a47f4d215cebb254a021a19e76acc56d0fb54b2d95d9d27e43b5` |
| Reward samples | `c39a6ac4e3ced8b2acc85e60e6dd73a0157c74ed7ef4a8ab9d34374fc31a1164` |

Replacing only the postscript predicate after training affected 25 of 31 applicable groups. Of 248 responses, 136 changed from zero to one, none from one to zero, 20 remained zero and 92 remained one. Thirteen groups went from variable to constant and none in reverse. This is a local sensitivity check using unchanged text. Neither training nor the benchmark checker changed.

By 06:55 UTC B0 76368 had logged 541 SFT greedy writes across 17 batches, 1,396,085 generated tokens and 16,287.54 s of generation and scoring. The longest batch took 990.24 s. Startup took 136.75 s for SFT and 128.30 s for RLHF. Each stage reported 145,344 KV token slots. The next stage had started. This is an operational count pending independent batch replay.

At 07:08 UTC the unchanged S1 training verifier had reproduced all 6,144 replacement rewards (2,729 negative and 3,415 positive). This checks code reproducibility only. The independent model blind verdicts and the postscript sensitivity check answer separate questions.

B0 76368 started IFRL greedy at 07:06:48 UTC. The first 34 archived batches match the campaign, templates, prompt order, per-batch hashes, timing rows and token counts. SFT ended 504 responses with EOS 151645 and 37 at the context limit. RLHF ended all 541 with EOS and took 762.70 s for 264,271 completion tokens, with a longest batch of 120.46 s. Neither stage emitted PAD 151643. The [strict replay audit](ifeval-20261213.md) records a separate failure in the SFT instruction bits. Do not sign off on export or treat these operational totals as avg@8.
