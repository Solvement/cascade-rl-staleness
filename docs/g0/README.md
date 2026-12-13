# G0 evidence

**December 13 UTC.** See the [production record](production.md) for the current S1, B0 and MATH campaign. Earlier allocation limits and launch decisions below describe the closed diagnostic attempts.

**December 12, 07:13 UTC.** The [restricted-node test](node-reuse.md) returned a scheduler estimate outside the protected window. No allocation was requested. The observed release and power transitions do not establish that a queued job can reuse an already booted node.

**December 12, 07:04 UTC.** Access was restored through CPU 74903. The held request [74908](74908-state.txt) could not be released and cost zero. Replacement [74917](74917-state.txt) spent 115 s configuring b-19-85 before requeue. Guard 74915 stopped the retry. No batch step appeared and no GPU work remained in the queue. See the [startup diagnosis](startup-check.md) and [reconciliation instructions](resume.md).

**Gate status: fail pending A100 capacity.** No v2 GPU process started. The pending work is the actual two-endpoint b=8 smoke and evaluation, the 32-prompt B0 timing check and the full four-sample MATH filter. The two larger candidate batches are unmeasured. No b or S1 launch is approved. No main campaign, S1, paid rental or full-parameter run was launched. Full-parameter training is outside PLAN v2 scope, and its fit has not been established.

See [the ledger](../plan/LEDGER.md) and [capacity and cost sensitivities](capacity.md). Conservative elapsed time including failed attempts is 97.03 of 300 A100-min. At most 202 min 58 s remain for diagnostics. The only GPU measurements are from [v1 R](74165-v1-R.jsonl). Regrading its [128 original completions](74165-recheck.json) reproduced the logged sums of 23 and 59 of 64 with zero disagreements and six missing or invalid final boxes. These v1 metrics have no v2 identity fields or exact forward-KL totals and cannot be joined as main results. No actual v2 strict flags or generated evaluation fixtures were available.

## What the CPU checks cover

The [final Burst suite](74471-cpu-tests.txt) passed **42 tests**, including raw-vs-scored text, missing or repeated closing tags, offline cache identity and mismatch rejection. `bash tests/test_hpc.sh` passed on Burst. The CPU session used the same read-only overlay as the batch jobs. The first attempt at 74471 lost its CPU node before Python started. Its completed attempt took 73 s including container startup.

Job 74511 ran the [offline regression](../../hpc/offline_merge_check.sbatch) through the actual merge template in 253 s. Hub and Transformers were offline and Python DNS, connection and sendto attempts were blocked. The [run extract](74511-offline-run.txt) confirms all 392 restored diagnostic adapter tensors and the original standalone merged weights agreed. The [new report](74511-offline-merge.json) records the pinned source and reloaded model IDs, with the scratch prefix redacted. The nine-file source matches the offline cache pin. Post-merge reload and repeat errors were both zero on all 48 positions. The pre-merge vs reloaded maximum remained 0.3730965. This regression used the saved v1 delta without taking a training step. The first check, 74470, exposed a Conda shell-startup conflict in the test guard, which now uses stderr. Job 74473 was held before execution after a cluster environment failure and was canceled before replacing it.

Burst CPU job 74436 used the frozen overlay, the real prepared evaluation panel, the Qwen3 tokenizer and the Nemotron IFRL timing tokenizer. [All 32 tests passed](74436-cpu-tests.txt). The only warning came from syllapy importing deprecated pkg_resources. The first test job with the 8B assets found a directory mismatch in the staging code. The rerun used the revision-specific directory recorded in the manifest.

The [34-test follow-up](74447-cpu-tests.txt) includes the producer execution checks. The status file records the original absolute adapter root and terminal outcome. Checkpoint records bind step to model and adapter hashes and the original path. A hard stop leaves explicit incomplete status. Only pass the joined artifacts through the analysis worker’s converter after the real campaigns exist.

The [installed TRL](installed-source.txt) shuffles individual responses at line 973 in its default rollout preparation. Cascade overrides that method. The installed-stack optimizer tests use a tiny Qwen3, a fixed injected sampler, two prompts per update, and a deliberately large LR of 0.02 to make the ratios easy to inspect. All three traces have 16 optimizer updates with eight completions per prompt, and record the microbatch lengths, log probabilities, engine correction, PPO ratios, and denominators.

| CPU trace | Waves | Fresh completions | Total exposures | Policy lag |
| --- | ---: | ---: | ---: | --- |
| [k=1](../trace-k1.jsonl) | 16 | 256 | 256 | 0 |
| [k=8](../trace-k8.jsonl) | 2 | 256 | 256 | 0 through 7 twice |
| [R](../trace-repeat.jsonl) | 2 | 32 | 256 | 0 through 7 twice |

Each primary arm uses the same ordered prompt and exposure IDs. Group scaling uses the sample standard deviation plus 0.0001. The two token ratios are independent. The sampler correction clips old trainer over vLLM at 3, while PPO uses current over old trainer and clips at 1 ± 0.2. I2 applies the unclipped current over old ratio to k3. Tests compare selected log probabilities to dense log-softmax and compare exact resumed weights, reward rows and trace values to uninterrupted training, including a mid-wave checkpoint. Production checkpoints are on complete wave boundaries only.

[Unequal-length comparison](../trace-dapo.jsonl) used 31 active tokens at update one. Changing the following seven minibatches changed neither first loss nor gradient. The largest absolute gradient was 0.09129539. The largest difference against the direct reference was 3.36e-8 or less. The first nonzero update preserved the disabled-adapter reference on all eight fixed cases with zero measured drift.

Burst CPU job 74403 merged the v1 diagnostic adapter on the 1.7B model and reloaded it. The [report](merge.json) covers 48 token log probabilities across eight fixed examples. Merged vs reloaded and frozen repeat drift were zero. Before vs after BF16 merge the maximum absolute difference was 0.37310 and the mean was 0.03985. These data establish separate numerical baselines for the merged policy and the live adapter. A real S1 has yet to be trained, merged, and evaluated.

## Data evidence

Burst CPU job 74433 reproduced all six train, validation and KL file hashes plus the [deduplication report](dedup_report.json) and [normalized IDs](split_ids.json.gz). The gzip file expands to the byte-identical JSON described in [data.md](../data.md). The verifier audit has 100 hand-checked positive examples and 18 negative or invalid controls. These are authored references with independent checks. They do not measure model accuracy.

## Output identities

Trainer rows have schema `cascade-train-v2.1`, stage, seed, k, repeat, beta, bias correction, step, raw reward_sum and reward_count. The group records map each sample back to a prompt and first exposure. A run writes `run.json` with data and model hashes. For beta zero the training `kl_sum` is null. The forward KL used for analysis comes from a separate evaluation.

The model ID is SHA-256 of canonical JSON mapping model weight, configuration and tokenizer filenames to SHA-256. The adapter ID hashes the adapter weight and config the same way. Greedy summaries use `cascade-eval-v2.1`. Strict IFEval rows have the original integer `key`, a boolean `correct` and per-instruction flags. Forward KL summaries use `cascade-kl-v2.1`. The schema-3 bank stores the model ID and `responses_sha256` covering exact token IDs. Every sampled response position is active. For each domain divide `forward_kl_nats_sum` by `n_active_tokens` to obtain the active-token mean. No downstream matched analysis is run at this gate.

After the [initial check](closing-state.txt), the [single guarded resumption](74558-state.txt) failed to provision job 74558. At 02:34:29 UTC only CPU Jupyter 74389 was active for this user. The single-A100 queue had 31 configuring, 141 pending and 58 running jobs. See the [bounded resumption instructions](resume.md) for paths, the remaining budget and outstanding measurements.
