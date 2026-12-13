# IF8 diagnostic on NYU Burst, December 12, 2026

Scope is one course A100 40 GB job. G0 remains open. This diagnostic cannot authorize S1, a stage-2 run, the MATH filter or a full B0 run. Timestamps are UTC.

## Reconciliation

The [preflight transcript](if8-preflight.txt) retains the duplicate-aware accounting, hash checks, software versions and one whole-node scheduling estimate. The original logs remain under $SCRATCH/Project3/logs. Job 74989 entered Python 3.11.18 at 07:52:17, passed a CUDA probe on A100-SXM4-40GB at 07:52:26, then stopped k1 at 07:53:36 with an external-launcher seed assertion in vLLM 0.8.5. It made zero updates. The Slurm job failed after an independently successful timing phase. This was a code error after provisioning. Earlier failed configurations never ran the trainer.

Commit 43cb9a2 passes the integer experiment seed to the external-launcher constructor. Constructor tests cover 0, 42, 100 and 101. Request-level RNG streams remain independent. The installed V0 worker, prefix-cache reset, split wake, level-1 sleep and weight loading paths were checked against the pinned packages. Verified train blob `0d2c9da33781044fcef8f977504a50d1f9c16ea6`. Deployment 62fefce contains the identical trainer, guard, batch checks and tests. The staged archive matched SHA-256 `355926b6bbcd2b1d7b603bd5f5ccfd9b271c7dfaf3aa4d9d9f17004f9e681992`. Preflight verified all six data hashes and all files of the pinned Qwen3-1.7B snapshot at 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e.

The local resume regression extends a checkpoint from step 8 to 12 using the same configuration. It checks optimizer progression, sample order, raw rewards, LR and final parameters against continuous execution and rejects seed drift. This CPU result cannot establish deterministic vLLM replay. The independent guard simulations cover temporary loss of Slurm visibility, recovery, persistent loss, timeouts, older rows, folded attempts, restart after batch entry, normal training and terminal errors.

## Timing-only job 74989

[Live readings](if8-status.txt) and [hashes and totals](if8-preflight.txt) identify the original summary at `runs/b0-time-74989/summary.json`. IFRL used only the fixed 32-prompt subset.

| Phase | Seconds | Responses | Generated tokens | Truncated |
|---|---:|---:|---:|---:|
| Engine startup | 118.915 | | | |
| Scorer startup | 0.918 | | | |
| Seeded generation | 375.551 | 256 | 71,209 | 0 |
| Greedy generation | 48.109 | 32 | 9,962 | 0 |
| Whole timing invocation including scoring and I/O | 544.782 | 288 | 81,171 | 0 |

The device sample peak of 37,108 MiB occurred during inference. The maximum before timing was 4,096 MiB. Neither establishes training fit. Linear scaling at this generation rate would give about 62 minutes for 2,164 greedy outputs with four engine starts, and 7.05 hours for 17,312 sampled outputs before startup, scoring and I/O. Output lengths and engine settings can vary by checkpoint. Neither projection is a scored baseline or a measured production cost. B0 remains offline. Full weight verification and per-stage KV headroom require separate approval.

## Protected request

CPU 75804 is the zero-GPU Jupyter entry point. Guard 75819 runs independently in n2c48m24. It alone submitted 75821 at 20:30:26 after validating the user queue, prior allocation rows and association balance. The paired estimate 75817 selected b-19-9. The recent registration-to-running intervals were 25 s on b-19-38 and 12 s on b-19-44. Only healthy candidates and ordinary cold nodes outside the prior failed-node list were eligible.

Limit the first batch to before 02:26:08 on December 13. The scheduler deadline is 03:26:08, with CPU protection through 04:30:22. The plan clock begins before submission and reserves 180 seconds. The GPU request has a 60-minute wall limit. Only pre-batch Slurm retries under the same ID are eligible. The guard reserves monitoring intervals, tracks independent restart rows and closes an unstarted request at 7,020 of 7,200 s. The smaller overall cap is 300 A100-min including previous costs. The global provisioning ceiling is the lower of 20 hours and 15% of remaining course GPU time. No other submitter is used. An exclusive batch directory, current bound lease, identity checks and a fresh CPU readiness check prevent a second training entry. Code errors, OOM and safety violations end the diagnostic.

The frozen diagnostic is non-thinking IF, seed 100, rank 64, k=1, eight groups of eight responses per update, microbatch 2, length 2,048, LR 1e-5 with ten warmup steps, vLLM share 0.30, beta zero. It stops after eight updates and checkpoint-8. Step 1 has zero LR. Verify the first positive update separately. The guardrails include the 36,864 MiB ceiling, finite metrics, intact groups, nonzero aggregate reward per update and post-update reference check.

Use `runs/g0-if8-75821/` for any traces. The first 50 responses in audit50 are quick diagnostics only. Retain all raw rows, targets, IDs, metrics, GPU samples, hashes and checkpoint members. Independent review selects 50 distinct groups. A run that stops before 512 responses cannot supply complete evidence. No result here covers k=8, the filter yield, a merged S1 evaluation, downstream dual KL or a production B0 timing measurement.

## Outcome at 21:17 UTC

**G0 remains blocked before GPU batch startup.** See [the final accounting and selected guard transitions](if8-terminal.txt) and [ledger](../plan/LEDGER.md). At 20:51:02 CPU Jupyter 75804 was cancelled by UID 0. Guard 75819 ran independently for another 19 min 59 s. At 21:10:57 it recorded PENDING, restart 9, batch None, 1,064 conservative seconds. Slurm cancelled the CPU guard by UID 0 on b-10-18 at 21:11:01, well before the requested end. The log records termination and the guard closing the unstarted GPU request. Slurm shows 75821 cancelled at that same second. The nine assigned attempts took 928 s. The last pending row has zero seconds. The recorded reason for the CPU cancellation is None. No evidence identifies a specific administrator action, cloud quota or idle-time policy as the cause.

The raw OOD status label Completed covered both cancelled jobs. The sole subsequent zero-GPU session 75911 verified the detailed rows with sacct -D, confirmed no remaining running GPU or guard, and was then released. None of the assigned attempts has a batch row. No Python, CUDA, vLLM startup, first optimizer update, raw reward samples, metrics, adapter, checkpoint or 50-group review set was produced by 75821. There is no accepted training peak or throughput. Do not reuse 74989 timing or old positive examples to fill these gaps.

No resubmission. The next authorized check should first establish why the two independently scheduled CPU jobs ended early and whether the course provides a stable guard lifetime. Revalidate course allowance, the remaining **10,477 s** G0 envelope and recent cold starts before requesting new authority. Any later plan must reduce the original 7,200 + 3,600 s bound and retain cleanup margin. The original single-use guard and plan cannot be replayed. If the course cannot support the necessary lifetime, pause for a reviewed scheduling alternative. No outside party was contacted.

## Local follow-up, separate from the frozen remote run

The [v2.2 decisions](../plan/DECISIONS.md), [training contract](../train.md), [KL contract](../eval.md) and [greedy acceptance](../b0.md) describe the new local version. IF8 used the immutable earlier deployment. Only after both jobs left the active queue was the isolated training integration incorporated into the local source. No later code was deployed. The one-off IF8 preflight intentionally rejects any different trainer blob.

On Windows, the final disjoint CPU test groups passed 60 training/guard/protocol tests, 42 evaluation/B0-production/KL/batch tests, three legacy timing tests and eight data/reward tests. The timing tests used a temporary reconstruction with already pinned tokenizer, upstream and scorer assets and no network or model weights. The shell templates passed local argument checks. The two real local holdouts match the pinned hashes and each has 256 distinct prompts. The synthetic full-bank test uses unequal response lengths and different token KL values by domain. It checks two separate denominators and rejects missing, duplicate and altered rows. These are software checks only.

Remaining gates include the IF and MATH training trajectories, the disjoint k=8 comparison, measured headroom and throughput for both k endpoints, raw sample review, MATH filter yield and cost, G1 and the frozen gain grid, the true reloaded pi_1 and exact joint KL timing, B0 shard and per-stage GPU verification and real sampling cost. The 12/18 capacity decision, endpoint n and IF cadence remain open.
