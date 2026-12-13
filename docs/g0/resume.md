# G0 resumption from Burst

**Stopped at 07:04 UTC on December 12.** Job 74917 failed provisioning, and guard 74915 cancelled its forced pending retry. Both are terminal. The authorization for one actual GPU allocation is exhausted. No outstanding request or workload checkpoint exists. Reconcile live state before any decision. Do not remove the single-use lock or repeat the submitted command.

Use the existing NYU Burst CPU terminal in the Orca browser. CPU Jupyter 74903 on b-10-11 restored access on December 12. Earlier sessions 74389 and 74807 ended with `CANCELLED by 0`. The accounting records do not establish a reason for either cancellation. A browser fetch error need not imply terminal failure. Use the working terminal before requesting another session.

## Read-only reconciliation first

```bash
cd "$SCRATCH/Project3"
date -u
squeue -u "$USER" -o '%i %P %j %t %M %L %R'
sacct -D -u "$USER" -A cs_gy_6923-2026fa -j 74908,74909,74915,74917 \
  -nP -o JobID,Partition,State,Start,End,ElapsedRaw,NodeList,AllocTRES,ExitCode
sshare -u "$USER" -A cs_gy_6923-2026fa -P -o User,GrpTRESMins,GrpTRESRaw,TRESRunMins
tail -n 8 logs/74915.out
test ! -e logs/74917.out || tail -n 20 logs/74917.out
```

If live work exists, follow its exact ID. Never submit another job based on an empty UI or an unsuccessful query. The read-only `bash hpc/g0_preflight.sh` checks the course partition, recent starts, accounting and duplicate work. It deliberately stops on an existing GPU request or guard. Reconcile duplicate allocation rows and the 118 s correction for 74419 against [the ledger](../plan/LEDGER.md). The diagnostic cap includes all failed allocations.

## One authorized request and its replacement

The [first held request](74908-state.txt) never received a node. The course controller rejected ordinary release with an unspecified error. Its Lua plugin is configured, but the available logs do not identify the cause. Do not try changing priority or bypassing site policy. Request 74908 was cancelled with zero elapsed. Its guard 74909 finished before replacement.

The coordinator authorized exactly one replacement under the same 190-minute walltime. CPU guard 74915 ran [the one-shot wrapper](../../hpc/g0_guard_submit.sh) with the two prior IDs. It checked account, ownership, queue and prior terminal records before creating the persistent directory `logs/g0-replace-74908.once`. Preserve that directory even if a terminal disconnects. The wrapper submitted **74917** with [Slurm's normal deferred start](https://slurm.schedmd.com/sbatch.html#OPT_begin) of 240 seconds and verified at least two minutes remained to check protection. This is a one-time job eligibility setting. No repeated submission is scheduled.

The [guard](../../hpc/guard.sh) records readiness and periodic state in `logs/74915.out` until the batch writes its log or exits. Check those lines and the live CPU job before eligibility. On loss of protection, withdraw only a verified pending request. Slurm has overridden `--no-requeue` in this environment. Stop any forced pending retry whose allocation never entered the batch. The wrapper attempts pending-only withdrawal on an abnormal exit. Neither this nor a delayed start can guarantee availability or prevent controller actions between observations.

## Evidence before proceeding

[The protected job](74917-state.txt) uses a single course A100 40 GB, one task, eight requested CPUs and 64 GiB. `hpc/diagnostics.sh train timing filter` fixes b=8. The CPU-stage checks on Burst passed the six data hashes, `tests/test_hpc.sh`, `tests/test_g0_startup.sh` and `tests/test_g0_once.sh`. The deployed files were verified against local Git blob IDs. The earlier versions of the first three changed scripts are backed up in `logs/deploy-7ea5efb/original.tar.gz`.

Separate CF from R and inspect the `.batch` record. Require the batch log, GPU identity, container entry, Python version, successful synchronized CUDA calculation and the first optimizer row as separate evidence. Inspect `runs/g0-74917/k{1,8}`, the evaluation output, `runs/b0-time-74917` and `data/math_filtered.state.sqlite3` before considering any continuation. Keep timing samples separate. Never reuse the v1 model as an S1 result. A partial filter may resume only on the same backend and matching inputs after approval. A complete summary must cover 6,947 prompts.

Use [the audit instructions](../../hpc/README.md) on complete waves. Check each arm's 1,024 completions, group order, lag, rewards, device peaks and throughput. Preserve raw logs. No full B0, S1 or main sweep follows automatically.
