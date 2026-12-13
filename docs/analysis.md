# Offline E0 conversion, B0 summary and I1/I2/R analysis

**SYNTHETIC recovery and local diagnostic validation only.** The e352 amendment in `f47c233:docs/plan/PLAN.md` fixes the training pool and batch within the balanced design. It retains the P1 gain grid, matching rules and decision thresholds. The archived v2.1 and v2.2 paths retain their original row sets. All seed inference conditions on one reloaded merged S1. H2 checks prediction and cannot establish mediation.

## Run locally

From the repository root, use Python 3.10+ with NumPy 1.22+ and SciPy on CPU. Verification used Python 3.14.3, NumPy 2.3.4 and SciPy 1.17.0. Reuse these versions and BLAS for numerical reproducibility. No network, model, training code or test runner package is needed.

```powershell
python -m unittest discover -s analysis -t . -v
python -m analysis.verify_e0
python -m analysis.verify_balanced
python -m analysis.verify_pool
python -m analysis.verify_s1
python -m analysis.verify_downstream
python -m analysis.verify_continuity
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

## e362 formal S1 evidence

Review `6a5899b` identified a failure after step 96 and after the application wrote `complete`. Job 76343 is permanently ineligible. A successful app event alone cannot establish process exit. The formal path requires an independently archived source ID and the original evidence on every conversion, read, analysis and figure import. A diagnostic copy stays ineligible after a rename. The archived v2.1 shape lacks the merge proof, so this reader accepts it only for SYNTHETIC replay. The `--archive` option still requires source evidence for v2.2 and balanced experimental data. Historical fixtures and `--e0-metrics` stay independent of this gate.

Use local copies and pass the same source arguments on every invocation. The example paths are placeholders. The run directory must keep its original basename.

```powershell
$sourceArgs = @(
  '--s1-source-id-file', 'independent/s1-source-id.txt',
  '--s1-run', 'candidate/runs/REPLACE_WITH_RUN_NAME',
  '--s1-sacct', 'candidate/accounting.txt',
  '--s1-log', 'candidate/process.log'
)
$continuity = @(
  '--stage2-ledger', 'retained',
  '--stage2-head-file', 'independent/latest-snapshot-id.txt',
  '--pilot-protocol', 'retained/pilot.json'
)
$scores = @(
  '--ifeval-protocol', 'independent/ifeval-e440-linux.json',
  '--ifeval-base', 'scored/base/summary.json',
  '--ifeval-originals', 'retained/76450'
)
python -m analysis --s1-gate candidate/gate/summary.json --s1-merge candidate/merge.json @sourceArgs @scores
python -m analysis --pilot-merge candidate/merge.json @sourceArgs @continuity
python -m analysis --e0 candidate/manifest.json @sourceArgs @continuity @scores --output candidate/export.json
python -m analysis --experiment-input candidate/export.json --stage2-manifest candidate/manifest.json @sourceArgs @continuity @scores --output candidate/report.json
python -m analysis.figure --report candidate/report.json --stage2-manifest candidate/manifest.json @sourceArgs @continuity @scores --output candidate/figure.png
```

The ID file must be a separate regular file outside the candidate, run and merge directories. Supply the frozen lowercase SHA-256 from the independent archive, optionally with a final newline. Never derive it from the submission being checked. For Python calls use `analysis.s1.S1Files(expected, run, sacct, log, candidate, ledger=..., head=..., pilot=..., manifest=..., ifeval_protocol=..., ifeval_base=..., ifeval_originals=...)` with local `Path` objects and pass `s1_files=` to `convert`, `read`, `analyze` or `display_data`. The fifth argument is the candidate directory. Logs and original paths stay out of normalized reports.

The merge needs explicit JSON `diagnostic_only=false`, `adapter_sha256`, `s1_source` and `s1_source_id` alongside the existing model, base and reload evidence. The canonical ID uses the full `cascade-s1-source-v1` object and the compact sorted serialization below. It must match both the declaration and the separate freeze. The source binds the run name, job, step, base, merged model, adapter, parent and batch outcomes and five evidence digests. The checker hashes the original bytes of `run.json`, `execution.json`, accounting and log files. It hashes the compact sorted map of direct file names to byte hashes for `checkpoint-96`. It also recomputes the adapter ID from its weights and configuration. It never deserializes weights.

The run and execution records must identify the same S1. Require a complete uninterrupted 96-step event, the matching checkpoint, a clean job log and a successful final allocation. The JSON Schema specifies record shapes. Python checks the joins, file bytes and independent ID. Hash consistency cannot certify an archive's origin or prove selection of the first valid replacement. Independent custodians must establish those facts and retain the original accounting and exit records. The replacement also needs its own step audit, reward replay, blinded checks, strict gate, reference checks, resume and twin controls and dual-domain bank.

### Startup requeues and terminal evidence

Supply the **original** full process log and complete six-column accounting capture for the target job. The capture format is `sacct -D -nP -o JobID,DBIndex,State,ExitCode,Start,End`. The offline checker never invokes the scheduler. It hashes the unmodified bytes of each file before parsing. Keep every parent, `.batch` and `.extern` row, row order and line ending. Cropping, reordering or rewriting a frozen capture invalidates the byte digest. Older three-column captures lack evidence of which allocation ran the batch.

* The first and only job header starts with `Job <id> <run_name> ` and contains one `restarts=N` field. There must be exactly N + 1 parents for the same job, each with a distinct decimal DBIndex. Parent intervals must be unambiguous and nonoverlapping. Sorting by start time determines the final allocation independently of input order.
* Only earlier `REQUEUED` parents with no batch are eligible. Zero prior allocations is valid. The final parent and the only `.batch` must both show `COMPLETED` and `0:0`. Job 76343 remains ineligible even with three startup requeues, one batch and a completed application event. Its final allocation failed.
* A blank step DBIndex requires a unique parent interval. A populated step DBIndex must also agree with that parent. A step starts within its parent interval. The step end can trail the parent end by up to two seconds, following the archived IF8 accounting rule in `7a63719`. Timestamps need second precision or finer. An optional `.extern` is checked separately and cannot stand in for a batch. Duplicate or orphan steps fail.

### S1 isolation regression

On `321c096` a disposable **SYNTHETIC** attack renamed a merge marked `diagnostic_only=true`. Conversion discarded the flag. Both formal CLI commands exited 0, the reader accepted the 24-cell plan and a figure could be built. Run `python -m unittest -v analysis.test_s1` to reproduce the negative checks. Both commands now exit 2 without creating the requested file. The tests also exercise a separate test pin, a self-issued replacement pin, a fully rehashed replacement bundle, swapped or missing files, rehashed contradictory job records, both nonzero exits and shutdown errors. The positive case uses temporary simulated artifacts with formal-shaped records, exercises a failed I1 prefix and yields no matched inference.

The **SYNTHETIC** six-column tests reproduce the old reader's rejection of both zero and three startup requeues at `ba92067`. The new reader accepts both successful cases, including all 24 orders of the four parents when each capture has its own matching digest. It rejects missing or contradictory restart counts, a prior batch, wrong exit status, ambiguous times, duplicate DBIndex values, mixed job IDs and post-freeze changes.

The original S1 directory must include the pinned base file map in `run.json`, the IF training configuration and exactly two matching events in `events.jsonl` (incomplete then complete). Process times in integer nanoseconds must fit both the final parent and its batch. Accounting uses UTC. Each recorded end includes its final second, with an exclusive upper limit one second later. The separate two-second tolerance applies only to child accounting rows. The log must include the original header with node and restart count and exactly one normal V0 shutdown message. The step-96 directory needs the checkpoint record, trainer state with global and maximum steps 96, rank-64 adapter config and weights, plus `optimizer.pt`, `scheduler.pt`, `rng_state.pth` and `cascade_rollout.pt`. Every direct file contributes to the digest.

### Independent e362 exchange

Run `python -m analysis.verify_s1` with engineering commit `8c511154dd46286c3f0e39e5850b4dd12f06183f` available in local Git. The [saved SYNTHETIC verification](../analysis/examples/SYNTHETIC-e362-verification.json) separates the two generated cases from archived failure evidence. The verifier builds each case from the pinned base fingerprint and fixture specification before reading the sample. It checks the complete exchange including all 12 files and log per case. It imports only byte-pinned producer code in a temporary directory.

At `00ca452`, `python -m unittest discover -s analysis -t . -q` passed all 120 CPU tests on Python 3.14.3, including reproduction of the saved S1 verification.

| SYNTHETIC startup requeues | Independently generated and producer-reported source ID | Result |
|---|---|---|
| 0 | `8b566f840d914e3f7d4d48640f6a3fd97d873daf0853ccbff0c9e36a266c2568` | Equal |
| 3 | `0de9a037c40f4a9ade4beb396af7369636dedd4ad4e5f547a51db8e30410b71a` | Equal |

The published samples pass structural checks and remain ineligible for EXPERIMENT. The actual writer requires the original absolute run path, so the test constructs a second local copy from the specification with its own independently calculated test ID. It runs both phases of `seal` and the producer's external-pin check. A separate disposable test of the formal converter, reader and report uses simulated downstream files and a failed I1 prefix. Both restart counts pass the join, with matched inference unavailable. Both implementations accept unambiguous blank step DBIndex values and a batch end exactly 2 s late. Both reject 2.000001 s, an end outside the application window, a wrong owner and a failed batch. No weights, training, scoring or real replacement selection were exercised.

**Archived failure only.** The 490 original bytes of `docs/g0/76343-terminal.psv` hash to `61d9282cfcd406f621bf43d2b5af6b7db6bc6fda1aa368552d91bb550f4bacbd`. After three requeues both the final parent and batch show `FAILED 1:0`. Both parsers reject the allocation. The `76343-integrity.json` entry for `76343.out` records `56514ef45984010e3926652b4b9677e300bd65bc73932488ad594708141beb3e`. The original log bytes were unavailable for independent hashing.

**76595 pre-merge check, 2026-12-13 UTC.** All 68 original files matched their prior inventory (file SHA-256 `f91a4de8385dbdab486c34160979cb2624c43bcb7304ae100b4381a9b679d9a1`). The canonical file-to-digest map recomputed from the 17 endpoint originals matched `8c4466c92526525bf3b164c0494db69e24b2a85684574b10d43d762b369379d9`. The 256-byte six-column accounting capture hashed to `a013641d5c6d70efb14bd220ba4b3ebed1b8e651508d99a0a41bd4b034fabe5e`. Its three rows and the earlier six rows matched all common fields in the 905-byte attempt history (`c5b16e37c3013a3172355f1e774fa347f5a94766b32a0a1b3f1691591c6c77ab`). The earlier failure stays in the record.

The replacement had one start, no resume, zero requeues and 96 consecutive finite updates. The 96 logged records matched the ordered metrics after accounting for the omitted step number and two-decimal epoch in stdout. The 7,115.362-second application interval fell inside the single 7,190-second allocation. Parent, batch and extern all recorded `COMPLETED 0:0`. This was the first successful replacement in the supplied history. The temporary comparison used a null merged model ID. Formal verification still needs the actual merged model and independently frozen source ID.

### Downstream identity and panel coverage

Review `7952853` identified a gap at `c0f551f` where an unchanged model ID could hide a different source. For EXPERIMENT, every supplied evaluation summary, embedded KL bank reference and Stage-2 training `run.json` must carry `s1_source_id` equal to the independently verified merge ID. Conversion retains it in `eval_evidence`, `kl_reference`, `kl_evidence` and each run. Analysis and figure import recheck these joins, including failed prefixes. Any repeated per-domain ID must agree. The existing model, adapter, step, cache, dual-domain and savings checks still apply. Base-model diagnostics, standalone 8B/B0 records and historical SYNTHETIC inputs do not supply formal Stage-2 evidence.

The current formal contract follows PLAN v2.3 at `6cb8c87` and the writer and `docs/eval.md` at `35fa99279641edae1006dd88c0599cd569e0ef6c`. In a disposable SYNTHETIC case the old reader at `00ca452` accepted a falsely labelled gate and partial panel, a swapped KL domain with a broken bank ID and a protocol with no S1 source. That case reached figure import. The current reader rejects each contradiction separately.

The production protocol must include the external `s1_source_id` **inside** the canonical protocol hash. The value must match the verified S1 merge. Each Stage-2 run must carry both IDs. The reader retains `stage2_protocol` in formal reports so figure import can recompute the hash and recheck run membership. A rehashed protocol and adjusted run ID cannot replace the independent source pin. Even `--archive` requires these proofs for an EXPERIMENT. Historical SYNTHETIC replays keep their original interpretation and hashes.

| Final evaluation artifact | Required coverage and metadata |
|---|---|
| S1 step 0, P1 step 48, I1/I2/R step 144, both brackets of the first crossings used for gain matching | `panel_scope=full`, `panel_role=full` or `matched`, `panel_complete=true`. IFEval 541, MATH-500 500, IFBench 300, GSM8K 1,319 and MMLU-Redux 300 |
| Other 16-update checkpoints | Either a full panel or `panel_scope=core`, `panel_role=cadence`, `panel_complete=false` with exactly IFEval and MATH-500 |
| `s1_gate`, `partial`, `diagnostic` | Ineligible as analysis panels. Supply the producer's final assembled evaluation after replay of reusable parts. Preserve the original parts for separate audit. |

The complete artifact must have `formal=true` and match its stage, checkpoint, model, adapter, source and the pinned [panel contract](../analysis/formal_panel.json). The converter checks greedy settings, benchmark revisions, trace file SHA-256 and each trace row's source. It reconstructs each ordered benchmark JSONL from the input fields using the writer's UTF-8 serialization and checks its frozen byte hash. It verifies strict prompt and instruction counts, response token counts, accuracies and the panel mean and minimum. No secondary outcome enters H1 or H2. P1 inputs to the campaign reader remain the four frozen summaries. The scope checker also covers P1, but G0 and P1 raw evaluations and first-replacement chronology require independent audit.

### KL evidence for 35fa992

Include `summary.json` and `traces.jsonl` in every formal KL score directory. The converter verifies the score's top-level source, the embedded reference and **both** entries of `reference.domain_banks`, including on math-only savings steps. Each binding covers the domain, model, source, holdout SHA-256, 1,024 responses and ordered row and token hashes. Recompute `bank_id` over this binding without the ID itself. A scored domain must match the binding and carry its own domain, source and bank ID.

For each present domain, remove only `token_forward_kl_nats` and `forward_kl_nats` from the score rows. Hash the ordered list of original rows, then the ordered projections `[domain, source_row, sample, prompt_token_ids, response_token_ids]`, using compact sorted Python JSON with ASCII escapes. Check the 256 distinct prompts, four unique sample indices per prompt, request seeds, stable prompt tokens, response lengths, per-token sums, denominators and both means. Step zero also reconstructs the shared UTF-8 response bytes and shared token hash. Sampling and scoring may order the two domain blocks differently. No prompt, completion or token sequence is copied into the analysis export.

When the original local files are available, add these top-level fields to the E0 manifest for direct byte verification. `reference_dir` contains `reference.json` and `responses.jsonl`. The optional `holdout_files` requires that directory and both files. Paths are relative to the manifest. The reader never follows the writer's machine-specific holdout paths.

```json
{
  "reference_dir": "bank",
  "holdout_files": {"math": "data/math_holdout.jsonl", "if": "data/if_holdout.jsonl"}
}
```

Without these files the verifier checks the published holdout hashes and reconstructs the shared bank from the step-zero traces. It cannot establish the original holdout bytes or prompt membership independently. Normalized evidence records per-domain digests and metric hashes. The reader and figure importer recheck those bindings. The figure importer also rebuilds plotted values and matched crossings from the saved observations. These consistency checks cannot authenticate a wholly rewritten downstream archive. Retain independent originals, the P1 decision and savings evidence.

### SYNTHETIC offline comparison

Run `python -m analysis.verify_downstream` and `python -m unittest -q analysis.test_downstream`. The [saved comparison](../analysis/examples/SYNTHETIC-downstream-verification.json) covers 13 pinned Git blobs, 93 stage, step and coverage combinations, the actual Python freeze writer with disposable source evidence, and the producer's domain and token hash functions. The hand checks use 1,024 responses per domain. Math gives 16 nats over 4,096 tokens and IF gives 32 over 2,048. The original shared bank is ordered IF first, while the scores are ordered math first.

Unit tests use a separate in-memory SYNTHETIC panel contract with generated input rows and a different digest. The production CLI rejects it even with a matching test source pin. No experimental output is saved. The fixed Git objects lack the prepared benchmark data, official scorer assets and original KL holdout files. No official scoring replay, genuine replacement approval, model execution or live measurement was performed.

### Continuous Stage-2 training under e401 and e405

The owner approved candidate A in item 6 e401. See `223f5d0:docs/plan/PLAN.md` §5.2. This evidence check grants no launch or study approval. Analysis retains the P1 grid, planned 20 I1 cells, two R and two I2 cells and existing inferential rules.

The external register covers every ordinal, including failed submissions. The canonical digest uses SHA-256 of compact UTF-8 JSON with recursive key sorting, ASCII escaping and nonfinite numbers forbidden. The 17 cell fields and six attempt fields are listed in `analysis/continuity.py`. A fresh registration after a reviewed technical failure must reference the previous terminal digest. A completed run with low scores or collapsed rewards stays selected. A conflicting or unresolved record cannot justify another draw. An independent evaluation failure gives no permission to replace training.

Check the raw six-column UTC accounting capture, startup log, allocation, unique PID and visible device. The only restart allowance is a same-job parent requeue before first batch entry. A two-device job needs independent process evidence for each card and matching shared terminal records. A repeated batch, launch, resumed checkpoint, omitted or foreign step fails validation. Recompute the initial-state and process binding, each metric row and each 64-line first-exposure reward block with line endings included. R reuses that block eight times. The link for each eighth update binds the map of checkpoint filenames to their original byte hashes. No optimizer or weight file is deserialized. A mismatched link cannot be fixed by replacing just the final hash.

Each phase reports per-cell submissions, pre-batch requeues, reviews, whole reruns, missingness and selected attempt. The parser compares the entire normalized export to a new conversion from the original manifest and independent evidence. Plotting recreates the report and checks the supplied results before drawing the snapshot identifier. Replaying pre-e401 experimental inputs requires `--archive` at every stage, without the continuity arguments. Outputs carry `HISTORICAL`. S1, panel, bank and protocol checks still run on this path. Existing `SYNTHETIC` inputs retain their own label and statistical interpretation.

**SYNTHETIC interchange.** `python -m analysis.verify_continuity` reads only local Git blobs at `832dd3f904ebe845861049758bddb5e9f89ca747`. It needs CPU PyTorch for the producer's deterministic permutation. Pass the optional path to the original `e401-test02` exchange for byte comparison. The verifier checks its independently pinned register and all 122 external files first, then recreates the example in isolation. No original files are edited. The supplied and regenerated inventories matched byte for byte.

| SYNTHETIC check | Expected | Observed |
|---|---|---|
| Register | `aff553a33ed43b07610fe9b50b508dd3a8b1f48164fb94d5ff4c77a4aaec5647` | Exact match |
| P1 k=1 seed 101 | BOOT_FAIL at zero steps, then full rerun | 20 allocated seconds retained, second attempt selected |
| P1 k=8 seed 101 | One 48-step run | First attempt selected |
| Shared job 91002 | One pre-batch requeue, two GPUs | Devices 0 and 1, PIDs 300 and 301, final DBIndex 502 |
| Raw chains | 96 links, 6,144 reward rows, 12 checkpoints | Both tails matched, prefixes `2c46781f` and `4d4a1bf1` |
| Changed events | Reject resume and second launches | Both writer and consumer rejected the same changed logs |
| G0 k=8 | Two continuous waves | 16 steps checked without a checkpoint load |
| R k=8 | 18 fresh blocks for 144 updates | 18 distinct raw-block hashes |

Both seed-102 P1 cells are missing in this fixture. Its placeholder trainer states, shortened metric records and minimal checkpoints cannot establish formal eligibility. Additional I1, I2 and R fixtures exercise raw chain mechanics only. In particular the I2 example does not demonstrate the formal penalty. This exercise verifies no accelerator behavior, live scheduler, external custody, failure diagnosis, evaluation scores or actual selected model.

The [saved SYNTHETIC exchange](../analysis/examples/SYNTHETIC-e401-verification.json) records 33 rejection checks. A separate 144-step test for k=4 and seed 5 substitutes only the gradient norm from step 65 onwards. The first differing raw metric byte digest breaks the chain at step 65 even though the steps, identities, rewards and terminal declaration still agree.

### Independent snapshots and raw P1 evidence

The original `832dd3f` writer alone cannot attest which P1 trials were used for the main freeze. It has no required `p1_evidence`. Its complete-table hash changes as attempts are added. A single current table cannot independently recover the earlier register used by an evaluation. Its technical review format has no separate algorithmic outcome terminal. The consumer therefore also requires the e409 evidence for new formal imports. It never fills missing fields from the final result.

Keep the submitted manifest, held archive and independent latest snapshot ID in separate directories. In the command above `retained/runs/` holds the original attempt directories with their original basenames. Use paths to these directories for each manifest `training` entry. Keep the current external ledger at `retained/evidence/stage2/` and every frozen register and external tree at `retained/evidence/registers/<register_id>/`. The head file contains the independently retained lowercase SHA-256, optionally followed by one newline. The archive supplied by the candidate cannot attest its own freshness. Preserving the head outside the archive is essential for detecting a coordinated rollback.

Each snapshot directory contains `register.json`, `external/` and `snapshot.json`. The last file contains exactly `sequence`, `register_id` and `previous_snapshot_id`. Hash that object to obtain the snapshot ID. There is no separate index. A later capture must preserve earlier attempts and their existing files. An evaluation or KL result references a snapshot already containing the selected terminal. The five fields `cell_id`, `attempt_id`, `terminal_id`, `register_id` and `snapshot_id` must agree with that selection. Verify them on every evaluation trace as well as the summary. The pre-P1 protocol must identify P1 and exclude the later P1 scores, grid and design. Use `--pilot-merge` for a standalone continuity audit. This audit does not approve training. Once the main protocol exists, its P1 snapshot must precede the main registrations and refer to the same model and independent S1 source.

Include `p1_evals` in the E0 manifest as four original step-48 evaluation directories in order (1,101), (1,102), (8,101), (8,102). All paths are relative to that manifest. Retain the S1 baseline directory at `s1.evaluation`. Recompute the complete formal panels, ordered MATH-500 roster, raw hashes, matching checkpoint, adapter and training metrics before using the four gains. One additional correct answer is 0.2 pp. Independently recompute collapse from the raw 64-reward blocks and the unchanged eight-update criterion. Missing panels or mismatching gains block use of the frozen grid.

Run `python -m unittest -q analysis.test_continuity analysis.test_pilot_evidence analysis.test_stage2_history` for the isolated challenges. The CPU suite passed 151 tests with no skips at the first snapshot integration. The four historical counterexamples remain reproducible only as historical results. Snapshot extension and the four P1 joins use disposable SYNTHETIC tests with no production credentials. The panel test exchanges two correct MATH-500 rows and recomputes the submitted digests. The independent ordered roster check still rejects this mutation. The 832dd3f interchange does not supply production P1 evaluations or a later e409 snapshot chain.

### SYNTHETIC e409 exchange and timeout regression

Run `python -m unittest -q analysis.test_e409` from the analysis root. The test requires CPU PyTorch and both pinned commits in local Git. It reconstructs `hpc.pilot_example` in disposable directories, using extended absolute paths on Windows. Each reconstruction matched the original read-only SYNTHETIC package across all 828 relative filenames and file bytes. The inventory digest hashes a map of slash-separated relative filenames to lowercase SHA-256 file digests. Object digests use SHA-256 over compact UTF-8 JSON with sorted keys, ASCII escaping and finite numbers.

| Independent check | Observed value |
|---|---|
| Original writer | `82f169c4d1643fbdb8f540517f7ce54630a11396` |
| Repaired writer | `c3b0bc1e9480f05975f6a6ada20fcad6f27cfbb0` |
| Inventory | `17671a5da97699c28961464b57d68b0be231f44a5c5f15a695db71c456b11f3b` |
| Snapshot head | `124d32ab315151ca2f9f2575d3aa9a4358ad3facd4079f221107174ac75adf91` |
| Latest register | `512e476f34d7d611b64e59f74e8776ba9d3fec8052556541dbfe6be86094fdfa` |
| Pilot protocol | `378a8191678a5738d15194477faef74e599c3c23dd9437ee30e70ae283fef6af` |
| P1 evidence | `e8eb6eaf6923850d2cf1a5af7b5c3ea71fdf302c12518cc766de16c6fa5b9180` |

All five focused tests passed locally. The complete CPU regression `python -m unittest discover -s analysis -t . -q` passed 156 tests without skips on Python 3.14.3.

**SYNTHETIC results only.** The first snapshot held three attempts. The second preserved all three and added two. After a reviewed 20-second BOOT_FAIL on job 91001, the four cells in the order above used ordinals 2, 1, 1, 1. Jobs 91002 and 91003 each bound two distinct processes and devices after one pre-batch requeue. The consumer replayed 192 updates, 12,288 first-exposure responses and 24 checkpoint digests. Each update had 32 successes in 64 responses. For k=8, group by `first_exposure_step` because each rollout covers eight updates.

The five panels contained 14,800 ordered items. Reading the SYNTHETIC answer markers independently gave 200/500 baseline and 220, 240, 260, 280 correct at step 48. Gains were 4, 8, 12 and 16 pp. Arm means of 6 and 14 gave a grid of 1.2, 2.4, 3.6, 4.8 and 6 pp. All four panels used one pilot snapshot. The consumer now rejects mixed trace identities even after rehashing, a mismatched snapshot, changed historical bytes, head rollback and reordered gate rows.

**SYNTHETIC timeout differential.** The k=1 seed 102 prefix earned 32/64 on steps 1–8 and zero on steps 9–32. The eight-step sum equalled half the peak at step 12. Steps 13–32 were strictly below it. The first collapse therefore preceded the TIMEOUT.

| Case | Writer and independent consumer |
|---|---|
| Old history | 82f169c permitted another registration. The repaired writer rejected that stored history and refused registration. The consumer rejected its missing retained prefix. |
| Same failure under c3b0bc1 | Both computed step 32. The writer recorded `algorithm_outcome` with `first_collapse=32` and denied retry. The consumer retained the outcome without selecting it and rejected a changed step or technical relabel. |
| Missing metrics | The repaired writer returned `unresolved` and blocked retry. The consumer rejected the incomplete evidence. |
| Reviewed TIMEOUT after 32 updates of 32/64 | Both recognized a technical failure. Ordinal 2 linked to its reviewed predecessor. |

Keep independent `failure-metrics.jsonl` and `failure-reward_samples.jsonl` copies of failed runs that produced those streams. The consumer checks them against the failed-run manifest and originals. A generic FAILED job requires corroborating execution, log and diagnosis, a matching engineering cause, revision, repair and validation bytes. A separate SYNTHETIC disposition check rejected replacement of `repair.diff`.

**Scope.** The fixture uses a test-only roster and answer rule. Only the test adapter removes the fixture marker for the header comparison. The unchanged formal entry rejects the SYNTHETIC protocol and marked panel. The exchange ends with a pilot evidence packet. We tested the producer's `bound` and `p1_gate` on those values and shared S1 identifiers. It contains no signed-off main freeze, live register, original S1, official scorer assets or main trials. A live review must verify those independently. No experimental result or launch permission follows from these tests.

### Historical Stage-2 investigation at 2ee5922

The following observations describe the consumer before approval. Run `python -m unittest -v analysis.test_stage2_history` to reproduce the isolated SYNTHETIC counterexamples through historical replay and verify their rejection as new formal inputs. A disposable e352 archive contains simulated G0 and P1 history and one I1 cell (`k=4`, seed 5) with 144 optimizer rows and nine downstream checkpoints. The test exercises conversion, normalized reading, reporting and, with Matplotlib installed, figure validation. The other 19 I1 cells are absent. H1 remains unavailable in every case.

All four investigation cases passed locally. The combined CPU regression on Python 3.14.3 passed 136 tests with no skips. All five verification commands listed above passed, including the historical E0 replay and its expected rejection of a relabelled protocol lacking the frozen source ID.

| SYNTHETIC input | Current result |
|---|---|
| A crashed attempt followed by a paired restart from the same run's checkpoint 64 and a successful terminal event | The arm counts as complete. The export retains the final resume path and job, the earliest start and the sum of recorded durations. |
| A crashed attempt followed by a second paired attempt with null resume | The arm counts as complete. Both launches are visible in the original events. |
| Two starts with only the last terminal event | The raw event reader accepts the last pair. Wall time is unknown. The missing time prevents a complete arm. |
| One start with null resume, steps 1–64 from stream A and 65–144 from stream B | The arm counts as complete. The streams have matching configuration, prompt order, exposures and lags. Their synthetic gradient norms are 0.25 and 0.75. No per-row attempt evidence identifies the join. |
| Wrong resume root, missing step 64, repeated step 64 or interchanged steps 64 and 65 | Rejected. The e352 raw metrics reader requires a contiguous prefix. An interrupted prefix can still be described as failed. |
| Delete the last resume field from an already normalized export | The reader still counts the arm. Changing its S1 source ID instead is rejected. |

**What can be established today.** In `35fa992:cascade/provenance.py`, `execution` appends startup and terminal records. `cascade/train.py` can rewind metrics and reward samples on resume. A request already at the target step can return before a new execution event. The raw reader checks event identity, legal in-run resume paths and the last terminal pair. Earlier launches can be counted from the original history. A difference between earliest and final start times is a clue in the export. The full event list is absent there, and the report drops the terminal event. The pool sidecar joins the final job and run digest, order and group counts. Neither the shared `s1_source_id` nor the common protocol ID distinguishes attempts of the same Stage-2 cell. Neither the optimizer rows nor checkpoint records carry a verified attempt identifier. These examples demonstrate a limit of attribution. They provide no evidence of splicing in any real run.

**Evidence for a future decision.** If continuity is approved, a minimally auditable archive would need the following.

1. Independently register a fresh output root and attempt ID before any training or rewind. Bind the planned cell, S1 source, model, protocol, data hash, command, scheduler job and allocation. Keep all submissions, failures and previous attempts, including commands that exit before the event writer.
2. Retain the unedited history, terminal file, process log and six-column allocation history. Verify exactly one training start and matching successful end with null resume, a clean final parent and sole batch, and a process interval inside both. Distinguish any pre-batch requeues from new training starts.
3. Bind every optimizer observation, reward group and checkpoint to that attempt. Check the uninterrupted step range, ordered exposures, checkpoint progression and evaluation adapter IDs. Archive authenticated ordered digests outside the candidate directory as records are produced. A final locally recomputed hash alone cannot exclude a splice that happened before hashing.
4. Preserve the attempt identity, history and ordered-record digests, launch count, resume evidence and verification outcome through conversion, analysis and figure import. Missing original records leave continuity unknown. The raw P1 and G0 histories would need separate coverage.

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
3. Use `python -m analysis --pool-audit pool-observed.json` for a standalone audit. Only the full conversion joins this evidence to the runs. Follow the formal commands above. The join checks job, run hash, model, protocol, terminal evidence, steps, both orders and all group counts. The converter projects the eight ordered `groups[].prompt_id` values per update and checks group and exposure IDs. It retains the sidecar and projected observations in the export. Never add new pool metadata to old runs.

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
| `s1_source_id` for EXPERIMENT | External S1 source ID, included in the protocol hash and checked against the merge, runs, evaluations and both KL domains |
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

Formal `EXPERIMENT` conversion requires evaluation, KL and reference `formal=true`. Evaluation and KL step numbers must equal each other and the manifest step. The bank has a fixed `responses_sha256`, `token_sha256` and `sources_sha256` for both holdouts. Source hashes must equal the pinned producer's `hpc/data.sha256`. Each evaluation preserves `eval_evidence` and each KL score preserves `kl_evidence` so the normalized reader can recheck steps, identities and scope. Scope `dual` requires both domains. Scope `i1_savings` requires the approved sparse I1 path, math alone and a valid savings decision hash, stable within run. Diagnostic scope fails. See the KL trace requirements above.

`H2_if` repeats the same regressions on the same targets and fold IDs. `H2_comparison.rmse_if_minus_math_pp` subtracts the pooled math leave-k-out KL-only RMSE from the corresponding IF error. Negative values indicate smaller IF error. The lower-error domain must itself reach in-sample R² ≥ 0.60 and strictly beat the paired training-fold mean baseline. If it fails either test or the domains tie, `decision` is `both_failed` and `winner` is null. The signed difference remains available. Undefined fits leave the comparison unavailable with a null difference. Math remains primary. The separate H2 support checks below retain the log₂(k) improvement criterion.

**SYNTHETIC regression for review `dbe40de`.** Run `python -m unittest analysis.test_domains.SyntheticHeadToHead -v`. For seed s and h = 1[k = 8], use loss s + 8h, math predictor 6 − s + 20h and IF predictor s + h. Across 20 rows, expected and observed R² are 8/11 and 2/5. Pooled leave-k-out RMSE is 14.101194 pp for math, 4.036397 pp for IF and √(70/3) = 4.830459 pp for the mean. At `68bf0b7` IF won using math's R². Corrected output reports `both_failed` in either order. Replacing the IF predictor by s + (16/9)h gives R² = 0.60 and a winning RMSE of 3.561940 pp. A tie with the mean or the other domain has no winner. For the archived **SYNTHETIC** check `python -m analysis --demo dual`, the signed difference is −1.487957 pp, matching −√(20/9) × 540/541.

## E0 log conversion and diagnostics

`python -m analysis --e0-metrics metrics.jsonl` audits one training file, strips prompts, generations and array data, and prints a `DIAGNOSTIC_ONLY` report with the file SHA-256, observed scalar fields, missing fields by step, duplicates, and gaps relative to 144 updates. This mode cannot generate an analysis input. A diagnostic with fewer steps can be complete for its own purpose. No reward sum or count is reconstructed from a rounded mean.

Use `python -m analysis --e0 manifest.json --output export.json` for joined synthetic data. Formal runs also require the four S1 evidence arguments above. The following archived v2.2 **SYNTHETIC** example shows one deliberately incomplete run. For a balanced manifest add the producer protocol file and digest and substitute the balanced plan specified above. The file and directory names are relative to the manifest. Original POSIX or Windows adapter paths are join keys only. No remote path is opened.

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
2. Supply `cascade-eval-v2.1` `summary.json` and `traces.jsonl` under each evaluation directory, including S1. The reader joins unique MATH IDs and decimal IFEval keys across all checkpoints, checks strict prompt booleans against instruction decisions, and reconciles counts, fractional accuracy, dataset hashes and greedy settings. Formal panels must meet the coverage rules above. Historical SYNTHETIC replay uses only the two core benchmarks.
3. Supply `cascade-kl-v2.1` `summary.json` and formal `traces.jsonl` under each KL directory. Use one v3 bank with 256 prompts × 4 responses per domain. Each domain retains its own fixed active-token count. Supply both measured no-adapter S1 identity scores. Check both the per-response and per-active-token means against each nats sum. Evaluation and KL must agree on the model ID, adapter ID and checkpoint path ending in `checkpoint-{step}`. S1 requires explicit null adapter paths and IDs. I2 and R may omit forward KL altogether.
4. Run `python -m analysis --synthetic-input export.json` for labeled test data or `--experiment-input` for a separately stored `EXPERIMENT` export. Use `--archive` for pre-e352 experimental data. Explicitly failed runs can retain partial trajectories. Entirely absent arms appear in `missing_arms`. Missing required evidence for a submitted record can produce `cascade-e0-partial-1`, a list of issues and **exit 1**. The analysis reader refuses that schema. Malformed data or contradictory joins produce **exit 2**. Never relabel partial data to bypass validation.

**Execution and checkpoint evidence.** Include `execution.json` and `events.jsonl` in each training directory. The last event must equal the execution record. Stage, seed, k, model ID and training data hash must match the run. The final attempt must target 144 steps. An interrupted attempt can end at its opening `incomplete` event. Other outcomes need a matching start and end. The latest attempt supplies `status` and `adapter_root`. Legacy manifest hints are accepted only when consistent. For each evaluated step t, copy the relative path `checkpoint-t/checkpoint.json` under the local training directory. Its step, original absolute adapter path under the execution root, model ID and adapter ID must agree with both the evaluation and any KL summary. The reader checks the raw-response / scored-answer split when response text is present and checks the instruction count and aggregate strict accuracy when supplied.

**M6 accounting.** `wall_seconds` sums paired start-to-end durations across attempts, excluding queue gaps. It is unknown for an attempt without an end event. `runs[].systems` uses deduplicated observed updates. Generation throughput divides total fresh tokens by total `generate()` seconds, excluding weight sync, wake and sleep. End-to-end throughput uses recorded attempt seconds. These are separate from billed A100-hours, which require scheduler data. Fractions use active-token weights overall and per lag. Count upper clipping for ratio > 1.2 and positive advantage, lower for ratio < 0.8 and negative advantage. The `cascade.lag_metrics` format supplies `clip_upper`, `clip_lower`, `ratio_upper`, `ratio_lower` and `is_cap` with suffixes `_count` and `_fraction`. Validate integer counts against active tokens and pool counts before dividing. Verify combined clip counts against the two sides. Preserve raw reward sums and response denominators separately for each lag. `is_cap` includes equality at 3. The pinned trainer still emits aggregate `clip_fraction` and `is_capped_fraction` (pre-cap weight strictly above 3). It cannot resolve exact equality or split sides from these aggregates. The reader leaves missing side fractions null until the training writer emits the new fields.

**Live requirements.** Preserve the event history, terminal record, run metadata and checkpoint mappings alongside the scored files and bank summaries. The producer must verify actual weights, masks, cache bytes and checkpoint completeness. The offline converter checks the recorded identifiers. It does not read binary commit markers or tensors. The producer also remains responsible for reference freeze, fresh S2 adapter, group scaling and tested bias correction.

## e440 IFEval checks

**Archived greedy answers, 2026-12-13 UTC.** The scoring amendment followed a failed replay. The inference seed does not recover the Python state used for the first verdicts. The initial sensitivity calculation held all other instruction decisions fixed. A separate comparison with the 77106 Linux rescoring traces then checked each of those decisions against its first value. No completion was regenerated. The original verdicts, failed replay, archived files and checker stayed read-only.

The e432 rule digest is `e4ca5ed25d2b69d2568be3a3746f48d328ceab14fd76da7a7a5131df583f8af8` and the e443 draw record digest is `ee72239b9c2178ec7df32f87d6d1d5e1bf1100d3609addceb4d5842f1ec58686`. Append the ASCII pipe and decimal key to `4f8b1d34ffe4f6440b4ed5a14af16b22699e8546` without whitespace or newline. Interpret SHA-256 of the 45 bytes as an unsigned big-endian integer. In this order, create a fresh Python Random instance per key, call `choice(list(string.ascii_letters))` once and lowercase the result. Independent CPython 3.11.9 and 3.14.3 Windows checks agreed and left global state unchanged.

| Key | Prompt / instruction, one-based | Seed digest | Raw → checked |
|---|---|---|---|
| 1122 | 20 / 2 | `a79b6f3121155483a6e5ffde4d84352990a0d75856f252ee6faa407982e016ae` | t → t |
| 1129 | 23 / 1 | `3312a0b697ae7bc6a3d075b010769d93dfb1167688416ca56ba382a7f642d65f` | V → v |

The 76450 trace SHA-256 was `a8185aac2c2e7616504d861f472a0e6e011e13724a14b9de6340e1d4331d8b81`. The canonical map of B0 greedy batch basenames to original file digests hashed to `f96b4c549f25a5e44f8af022ce00499d65a8156a8c3cb5ccb110aeb635283764`. All 68 batch checksums matched. All five panels had 541 ordered keys and 834 instruction bits. Qwen used the saved final answer and B0 used the response extracted from the unaltered raw generation. Independent lowercase counts agreed with the frozen Google letter checker methods for the two draws. Other instructions were held at their first decisions.

| Greedy panel | First / Linux e440 correct of 541 | Instruction passes of 834 | Changed bits / prompts | Shared 676 range | Literal # and ! diagnostic |
|---|---:|---:|---:|---:|---:|
| Qwen base 76450 | 372 / 372 | 641 → 641 | 0 / 0 | 371–372 | 373 |
| B0 SFT | 353 / 353 | 620 → 619 | 1 / 0 | 353 | 353 |
| B0 RLHF | 336 / 336 | 613 → 612 | 1 / 0 | 336 | 336 |
| B0 IFRL | 492 / 492 | 783 → 783 | 2 / 2 | 491–493 | 493 |
| B0 MathRL | 497 / 497 | 788 → 788 | 2 / 2 | 496–498 | 498 |

All six bit changes were confined to the target instructions. SFT and RLHF each lost instruction 1 on 1129, already a strict failure. IFRL and MathRL each gained instruction 2 on 1122 and lost instruction 1 on 1129, reversing the strict decisions on both prompts. The base had no changes. The contrasts below subtract counts in the indicated order over 541 prompts. Multiply by 100/541 for percentage points. Each pair of letters applies to every answer, including every seed in an eight-sample panel. These are dependent scenarios on the same data.

| Greedy contrast | Linux e440 | Shared range | Literal # and ! diagnostic |
|---|---:|---:|---:|
| RLHF − SFT | −17 | −17 | −17 |
| IFRL − SFT | 139 | 138–140 | 140 |
| MathRL − SFT | 144 | 143–145 | 145 |
| IFRL − RLHF | 156 | 155–157 | 157 |
| MathRL − RLHF | 161 | 160–162 | 162 |
| MathRL − IFRL | 5 | 5–6 | 5 |
| Qwen base − SFT | 19 | 18–19 | 20 |
| Qwen base − RLHF | 36 | 35–36 | 37 |
| Qwen base − IFRL | −120 | −121 to −119 | −120 |
| Qwen base − MathRL | −125 | −126 to −124 | −125 |

No paired direction changed. MathRL − IFRL was 5 in 624 combinations and 6 in 52. B0 reference flags apply to complete sampled panels only. No eight-sample, merged S1 or main-trial answers were available for these checks. The base alone gave 371 in 104 combinations and 372 in 572. Passing the paired S1 gate needs 28 further correct prompts, hence 399 or 400 respectively. The frozen Linux result requires at least 400/541. Whether the gate flips is unknown. No H1 or H2 inference follows.

**76564 early diagnostic only.** Both Full-1 and Full-2 had 16 finite recorded steps. Each had three locally available files matching its 17-entry checkpoint-16 checksum list. Their training reward sums were 513 and 516 over 1,024 responses, with 32 and 31 active groups over 128. No twin IFEval answers were available. These short runs cannot establish endpoint variability or enter the S1 gate, P1 or main analysis.

### Consumer checks

Engineering revision `32f5ce61382f0f48f20b64cb45e48108a125821f` writes `ifeval-e440-archive-v1` summaries for `base`, `greedy` and `both`. For example, use the following local copies.

```powershell
python -m analysis --ifeval-rescore scored/base/summary.json --ifeval-originals retained/76450 --ifeval-protocol independent/ifeval-e440-linux.json
python -m analysis --ifeval-rescore scored/greedy/summary.json --ifeval-originals retained/b0-live --ifeval-protocol independent/ifeval-e440-linux.json
python -m unittest -q analysis.test_ifeval analysis.test_b0 analysis.test_downstream analysis.test_pilot_evidence
```

Both independently retained e456 configuration files contained the same 1,518 canonical bytes. Raw and canonical SHA-256 were `b26d74877a48553f7c7d5f1e91a23e14cfac3d633f1e38218e4f29720375f497`. The Linux x86_64 CPython 3.11.18 environment recorded nltk 3.9.1, langdetect 1.0.9 with seed 0, absl-py 2.2.2 and immutabledict 4.2.1. The wrapper bytes at the fixed revision hashed to `9f6b714ee78b5fef5f7d5edf44227e89e830c7b0b09ae9d432f42f480e1f9c46`. The prepared input and all four Google checker files matched the frozen pins. The formal reader checks the exact e456 digest and an external file outside the candidate directory.

| 77106 Linux input | Summary SHA-256 | Trace SHA-256 | Prompts / instruction bits |
|---|---|---|---:|
| Qwen base | `f860cb952cb19ddaebf6fcc6120d3857734caa4b8daefb01e1dd15035f64e156` | `b422ce222599ae17037574e1d819768c4c141e4d97df533f348e0d9ec8da2dad` | 541 / 834 |
| B0 greedy | `948d91692706200d90f0384487f954b3ef79f6544af517bb7a4bae2a69ace0c6` | `8c27c4c200fd502798e62cd4938eeb8a560b6523d5ed2a74887466e2d136505e` | 2,164 / 3,336 |

Both commands passed. The reader checked the producer's independent-process `ifeval_replay` against the protocol, trace bytes and exact counts. It compared every row against the original 76450 files or the ordered B0 batches and recomputed the producer totals. A second count from the archived responses reproduced the paired ranges above. Independent local work covered every first/new bit and the two frequency checks. This machine did not rerun the entire Linux scorer. The Windows diagnostic ID `9473bc64fa23abc7df26b2c4b5a010510d8251e6bb0e96ff56530d1a0ee1ab88` is ineligible for formal use. Windows rows agreed with Linux except for this ID. The early Windows summaries lacked totals. Only DIAGNOSTIC inputs may omit them, with `producer_totals_verified=false` and independently computed row totals.

The external `--ifeval-protocol` is the separately retained scoring configuration. Its `ifeval_protocol_id` is the SHA-256 of the complete JSON object serialized as compact UTF-8 with sorted keys, `ensure_ascii=False` and `allow_nan=False`. This differs from hashing the bytes of a formatted JSON file. Each summary and IFEval row must carry the same ID. The S1 baseline, all four original P1 panels, every main evaluation, the normalized export, the report and the figure use that ID. KL metrics retain their own math and IF bank proofs. If either declares a scorer it must agree with the shared evaluation. Neither KL predictor can select a separate loss label.

For Qwen use the original `response` bytes and score `answer`. For B0 use `raw_response` and score `response`. The reader verifies the UTF-8 `raw_response_sha256`, answer extraction and the strict conjunction of all instruction bits. A rescored row preserves the first `correct` and `instruction_correct` in `first_verdict` and the canonical initial row digest in `original_row_sha256`. The reader reconstructs the initial record and checks one-based `changed_instructions` and B0 `original_batch_sha256` against the original files. A first pass through the frozen writer's conversion functions used conditional decisions in memory. The two actual Linux archives were checked separately.

**SYNTHETIC only.** A disposable combined fixture had 17,312 sample cells and 2,164 greedy cells, totaling 30,024 instruction bits. Each sampled stage had 16 correct prompts out of 4,328 at the frozen draw, range 0–16, and all six paired changes stayed zero across 676 pairs. Rehashing a modified source batch failed the join. This tests the eight-seed path without implying that any sampled study results exist.

The report lists every bit change with the stage, mode, seed, key, instruction position and both strict decisions. It excludes answer text. Each Linux archive failed with the Windows configuration or its own sidecar supplied as the external pin. Both Windows archives failed with the Linux pin. Rechecked all four archive file hashes against engineering record `220e641`. The formal join also rejects the twin flags and 76564 source marker from `32cc7b4`.

### Paired S1 decision and Stage-2 sensitivity

Use the `--s1-gate` command above to inspect the decision even when the gain falls short. A valid receipt, source and merge, step zero with no adapter, and a formal S1 panel are required. Only this command accepts the IFEval-only `s1_gate` role and scope with `panel_complete=false`. Main conversion checks all five S1 tasks and recomputes the gate from those rows. It rejects a failed gate. Both paths check the e456 base against the pinned 76450 originals, and match the two models to the merge. Readers and plots replay conversion from independent evidence.

The primary gate counts strict prompt transitions on the same 541 keys. It passes when gains (`01`) minus losses (`10`) are at least 28. At the verified 372-correct base this requires at least 400 correct. No rounded percentages enter the decision. Under `letter_sensitivity`, `net_by_pair` lists the 676 net counts in alphabetical order with key 1122 on the outer loop and 1129 on the inner loop. Each combination is shared by both policies. `flips` counts disagreements with the frozen t/v decision. The literal #/! result is separate and excluded from every range and frequency.

Each current evaluation stores `ifeval_letter_pass` for the two keys only. Each 27-bit string records strict prompt decisions for a–z followed by its literal punctuation. The other instruction on the same prompt must still pass. The report uses one shared pair throughout each scenario across checkpoints, seeds and models. It attaches diagnostics to fixed-step I1, R and I2 comparisons, first and last matched pairs, the H1 seed tests and conditional prompt intervals, and the paired H2 domain comparison. They retain the primary gain crossings, weights, folds and populations. The conditional intervals use the two prompt multiplicities from the exact primary bootstrap draws. No new answers or bootstrap samples are drawn. Missing matches remain unavailable. Ranges and category counts exclude the literal case and report undefined fits separately. These checks cannot select another scorer, gate or primary model.

Run `python -m unittest -q analysis.test_e456 analysis.test_downstream`. In a SYNTHETIC boundary check, 27 failed and 28 passed. Opposite changes on the two keys produced 29 gains and one loss at the frozen draw, net 27–29 over the shared combinations, 25 flips and a literal net of 27. A separate SYNTHETIC full recount with one changed high-arm prompt checked the seed and conditional intervals, fixed endpoint, both R² values and paired RMSE difference. The bootstrap unit test uses 200 draws. At 10,000 draws, direct and reweighted SYNTHETIC literal results agreed for all five seed intervals and the mean interval [−7.014292, −5.861146] pp. Both methods gave RMSE difference −3.469934 pp. The real 77106 base and greedy verification above is independent of these fixtures. A merged S1 score, Stage-2 panel, eight-sample study and step-16 twin evaluations remain outside this verification.

## B0 strict-prompt summary

Run `python -m analysis --b0 campaign.json --output report.json` with a SYNTHETIC fixture. For unversioned EXPERIMENT records add `--archive` for a HISTORICAL report. For current scoring use `--ifeval-rescore` as above. The older UTF-8 manifest uses `schema` = `cascade-b0-1`, explicit `kind`, `timing_only` = false, `metric` = `ifeval_prompt_strict`, and the following fields.

- `prompt_keys` is the independent list of 541 distinct integer keys from the full benchmark. The timing subset is ineligible.
- `stages` maps SFT, RLHF, IFRL and MathRL to objects with `revision` and `tokenizer_sha256` (one lowercase SHA-256 or a filename-to-digest map).
- `traces` names a JSONL file relative to the manifest. Each line has `stage`, integer `key`, `mode`, `seed`, boolean strict prompt `correct` and boolean `truncated`. Include `instruction_correct` when available. The checker requires agreement with all instructions. For example, this **SYNTHETIC** cell is one sampled prompt.

```json
{"stage":"SFT","key":7,"mode":"sample","seed":1101,"correct":false,"truncated":false,"instruction_correct":[true,false]}
```

Sample mode requires exactly one cell per stage × key × seed 1101–1108 (17,312 cells). Optional `greedy` mode requires null seeds and complete coverage (2,164 cells). Duplicate cells, extra keys, mixed modes/seeds, missing cells and timing-only data are rejected. Greedy has its own diagnostic section and receives no reference comparison. An explicitly isolated greedy campaign must declare `"counts":{"sample":0,"greedy":2164}`. In this case the sampled section is null and the report has no sample seeds.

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
