# Burst GPU ledger

## Production, December 13 UTC

The [e297 production launch](../g0/production.md) uses the remaining course allowance. Previous short-window ceilings applied only to the earlier diagnostics. At 01:50 the association showed 865 raw GPU-min out of 18,000 and TRESRunMins 23. The raw balance was 17,135 min, or 17,112 min if reserving the latter separately. CPU portal 76337 and B0 weight preparation 76344 each request zero GPUs. Track duplicate allocation rows since December 13 for this user only. Exclude steps from the expense sum and report chargeable configurations separately from actual execution.

| Job | Submission UTC | Limit | Work and first observations |
|---|---|---|---|
| 76343 | 01:53:24 | 10 h | S1, 78 + 119 + 78 s before successful batch at 02:06:29 on b-19-35 |
| 76348 | 01:58:32 | 8 h | Original Qwen3 four-draw MATH filter, 78 + 108 s before successful batch 02:08:29–03:28:58 on b-19-13. COMPLETED 0:0, 4,829 s + 186 s = 5,015 s. Only 1,922 eligible. |
| 76368 | 02:14:50 | 20 h | Four-stage B0 entered batch at 02:17:29 on b-19-21, greedy then sampled. Weight preparation 76344 completed after 1,182 CPU-job seconds. |
| 76421 | 02:41:58 | 2 h | b-19-4 configuration requeued at 52 s. b-19-8 ran 02:50:31–03:02:10, 699 s, FAILED 1:0 after checkpoint 16. Total 751 s. No evaluation started. |
| 76450 | 03:03:10 | 2 h | Original Qwen3 strict IFEval only. b-19-33, 03:05:01–03:09:00, COMPLETED 0:0, 239 s. |
| 76456 | 03:12:21 | 3 h | v0-e298572, b-19-8 03:13:32–03:25:33. FAILED 1:0, 721 s before first step-9 sample. No separate single-update request. |
| 76486 | 03:32:20 | 3 h | Isolated corrected prefix comparison in v0-36cf2c6. One GPU and serial processes. |

[Closed allocations as of 03:30](../g0/closed-0330.psv) total 6,726 s (112.10 min) across 76348, 76421, 76450 and 76456, excluding step rows. Two ongoing runs are outside that subtotal. The course balance was 16,865 min with TRESRunMins 1,669. Portal 76416 was cancelled by UID 0 at 03:21:02, actual cause unknown. After the portal and personal queue showed no other interactive request, zero-GPU 76476 started at 03:29:01.

The first CPU portal, 76337, was cancelled by UID 0 after 1,923 s. The cause was not recorded. After confirming no other interactive job was present, the replacement zero-GPU portal 76416 started at 02:40:30 on b-10-1. At 02:41:34 the raw association balance was 17,043 GPU-min and TRESRunMins was 2,218. Three independent GPU jobs were then running. Four GPU batches were simultaneously executing at 02:54. At 03:10 the raw balance was 16,936 of 18,000 min and TRESRunMins was 2,128. The two closed requests 76421 and 76450 together used 990 s (16.5 A100-min) on the allocation-row basis. Do not count their matching batch or extern steps again.

At 02:15:09 the five terminal provisioning records accounted for 461 s (7 min 41 s). Three in-flight parent rows then showed 520, 400 and 17 s respectively. The third was still configuring. A live allocation clock can reset on entry to batch. Use the terminal duplicate-aware allocation rows for the final ledger.

## Historical diagnostic ledger

NYU Cloud Bursting, account `cs_gy_6923-2026fa`, 2026-12-11. All times in UTC.

The initial query in Jupyter CPU job 74125 produced 84 historical A100 allocations totalling 39,447 s = 657.45 min. A later cross-check revealed two sources of accounting differences.

- `sacct -X` hides earlier attempts when a job is requeued. With `-DX`, the pre-E0 sum was 67,481 s (1,124.68 min), including 16,982 s NODE_FAIL and 11,052 s REQUEUED.
- Slurm's association counter determines the available budget. At 23:34 UTC, after 74159's first provisioning failure and before a training process started, `sshare` showed 769 of 18,000 GPU-min used, **17,231 min remaining** (287.18 h). This is the first confirmed association balance. The exact pre-submission balance was not captured. Elapsed time and debited minutes differ.

```bash
account=cs_gy_6923-2026fa
sacct -u "$USER" -A "$account" -S 2026-08-01 -DX -nP -o JobID,Partition,State,ElapsedRaw,AllocTRES
sshare -u "$USER" -A "$account" -P -o User,GrpTRESMins,GrpTRESRaw,TRESRunMins
```

Use `bash hpc/check_jobs.sh`. For each top-level allocation, multiply ElapsedRaw by the generic gres/gpu count, sum before rounding and divide by 60. Include failed attempts. CPU setup jobs 74145 and 74155 completed with zero GPU-min.

## E0

Each job below reserved one A100. [Attempt history](e0-attempts.csv) includes allocations that failed before creating a batch log. A canceled pending retry has no GPU allocation. The Slurm controller on Burst reports `Requeue=1` despite `--no-requeue` on the request. Inspect it and stop forced retries with [the CPU guard](../../hpc/guard.sh).

| ID | Purpose | State | Seconds | A100-min |
| --- | --- | --- | ---: | ---: |
| 74159 | v1 k=1 | 27 failed provisions and one canceled allocation, no training | 2856 | 47.60 |
| 74165 | v1 repeated samples | 11 failed provisions plus 510 s successful allocation | 1746 | 29.10 |
| 74391 | MATH filter | provision failed, pending retry canceled | 58 | 0.97 |
| 74401 | MATH filter | provision failed, pending retry canceled | 63 | 1.05 |
| 74405 | MATH filter | provision failed, pending retry canceled | 132 | 2.20 |
| 74419 | v2.1 smoke and eval | provision failed, pending retry canceled, see below | 0 | 0.00 |
| 74426 | MATH filter | provision failed, pending retry canceled | 130 | 2.17 |
| 74429 | B0 timing only | provision failed, pending retry canceled | 103 | 1.72 |
| 74437 | v2.1 smoke and eval | provision failed, pending retry canceled | 129 | 2.15 |
| 74441 | G0 pair, eval, B0 timing and MATH filter | provision failed, pending retry canceled | 135 | 2.25 |
| 74448 | G0 pair, eval, B0 timing and MATH filter | provision failed, pending retry canceled | 130 | 2.17 |
| 74558 | G0 b=8 pair, eval, B0 timing and MATH filter | provision failed, guard 74559 canceled forced retry | 107 | 1.78 |
| 74908 | Held G0, normal release failed | cancelled without a node or any allocation | 0 | 0.00 |
| 74917 | One authorized replacement, G0 b=8 pair, eval, B0 timing and MATH filter | provisioning failed on b-19-85, guard 74915 cancelled forced retry | 115 | 1.92 |

Through 74448, `sacct -DX` recorded 5,482 s or 91.37 A100-min. For 74419 its final record collapsed to zero elapsed even though live polling saw provisioning begin at 01:42:38 and requeue at 01:44:36 UTC. Reserve another 118 s in the budget. That puts the conservative elapsed total at **5,600 s or 93.33 A100-min**, of which 5,090 s were unsuccessful provisioning. At most **12,400 s or 206.67 min** remain under the cumulative 300-minute E0 cap. At 02:00:36 UTC on December 12, `sshare` reported 838 GPU-min used and 17,162 left. Association debits do not reset the E0 cap.

CPU-only jobs 74125, 74145, 74155, 74389, 74403, 74411 (rejected), 74414, 74415, 74427, 74430, 74432, 74433, 74436, 74438, 74442, 74447, 74449, 74470, 74471, 74473 and 74511 consumed zero A100-min. Estimates 74446 and 74472 came from Slurm test-only requests and incurred zero GPU time. The other A100 and L4 dry runs were rejected. See [capacity and cost](../g0/capacity.md).

The [02:16:13 UTC check](../g0/closing-state.txt) confirmed 838 of 18,000 GPU-min used and no GPU job running or pending. The accounting export then counted 49 one-GPU attempts and 5,482 s. Remaining association balance was 17,162 GPU-min or 286.03 h.

### December 12, 02:32 UTC resumption

The single 190-minute submission 74558 requested `--no-requeue`. The controller set `Requeue=1`. The [captured states](../g0/74558-state.txt) show that `sacct` reported RUNNING while `squeue` still showed CF. Provisioning on b-19-54 ended at 02:33:55 without a batch log. CPU guard 74559 ran for 62 s, charged zero GPU-min and stopped the forced pending retry at 02:34:08. Slurm then showed CANCELLED with one restart recorded. There was no second allocation.

The 02:34:29 UTC reconciliation found only CPU Jupyter 74389 active. The 50 one-GPU attempts total 5,589 s in `sacct -DX`. Including the 118 s adjustment for 74419 gives **5,707 s (95.12 A100-min) consumed**, of which 5,197 s were failed provisioning. **12,293 s (204 min 53 s) remain** under the 300-minute E0 cap. The course association showed 840 GPU-min used and 17,160 left (286 h).

### December 12, 05:28 UTC access check

The [startup diagnosis](../g0/startup-check.md) identified a Jupyter authentication failure before a live Slurm query. OOD listed CPU Jupyter 74389 completed and existing CPU Jupyter 74807 running on b-10-9. The card is not a current accounting record. No new CPU job, GPU job or test-only request was made by this check. Its incremental A100 cost is **zero**. No row was added to the GPU attempt CSV.

The last verified figures are still the 02:34:29 UTC snapshot above. The E0 bound of 12,293 s permits at most one 11,400 s request with 893 s in reserve at that balance. Treat these numbers as historical until duplicate accounting, the CPU end time, any later allocations, and the association's remaining limit have been refreshed. Do not infer GPU recovery from the dashboard's running count.

### December 12, 06:51–06:56 UTC revalidation and held request

The [new terminal evidence](../g0/74908-state.txt) confirmed one active CPU session 74903, 840 of 18,000 GPU-min used, and 50 single-GPU allocations totaling 5,589 s since 23:00 UTC. Adding the existing 118 s reserve preserves the **5,707 s** conservative cost. The 06:51:36 snapshot contained 58 R and 9 CF jobs, including two fresh R starts at 06:51:07. CPU 74389 had one NODE_FAIL followed by a restarted allocation cancelled by UID 0. CPU 74807 was also cancelled by UID 0. CPU 74898 was requeued for an environment problem and cancelled. No GPU was charged for those sessions or for 74903.

- **74908** was submitted held for 190 minutes. The controller returned an unspecified error for normal release even after guard readiness. The held request remained pending with zero restarts and no allocated TRES. It was cancelled at 06:54:54. Final duplicate accounting showed zero elapsed, no start or assigned node. It adds zero GPU-min and no allocation row.
- **74909** was the CPU guard, ready at 06:53:09 and completed at 06:55:09 after 122 s, zero GPU-min. The final check found no other job except 74903 before any replacement. The 06:56:32 snapshot retained the same 50 attempts and 840 GPU-min used.

The authorized one-time replacement used CPU guard **74915** on b-10-4. At 06:58:09 it bound new GPU job **74917** with the same single-A100 request and `--begin=now+240`. [Readiness and heartbeat evidence](../g0/74917-state.txt) shows the deferred start, the original guard ID and no restart. The four minutes before eligibility were pending time. `sshare` remained at 840 GPU-min at 07:00:59. The requested limit is 11,400 s and cannot be used as the actual cost.

### December 12, 07:04 UTC reconciliation

[Job 74917](../g0/74917-state.txt) received one allocation on b-19-85 at 07:02:09. It stayed in CONFIGURING and was requeued at 07:04:04, before batch entry. The guard caught the forced pending restart at 07:04:09. The cancellation row at 07:04:10 has no assigned node and zero elapsed. Guard 74915 completed after 363 CPU-only seconds. No second GPU allocation occurred.

The [51 allocation rows](e0-attempts.csv) sum to **5,704 s** including 115 new seconds. With the previous 118 s correction the conservative total is **5,822 s (97.03 A100-min)**, of which 5,312 s preceded or failed to reach execution. The remaining E0 bound is **12,178 s (202 min 58 s)**. A new 190-minute job would leave only 778 s of contingency. No additional job is authorized by this ledger. The association changed from 840 to **842 GPU-min** of 18,000 by 07:04:26. The **17,158 GPU-min (285 h 58 min)** association balance is distinct from the diagnostic cap. Only CPU Jupyter 74903 remained active.

### December 12, 07:12 UTC restricted node estimate

[Node reuse check](../g0/node-reuse.md) used exactly one test-only call. Estimate **74945** selected b-19-197 at 09:37:34 from 28 candidates. No allocation, queue entry or CPU guard was created. Incremental cost was zero. The 07:13:50 check confirmed only CPU Jupyter 74903 active and the same 51 allocation rows / 5,704 s. The latest association reading was 842 of 18,000 GPU-min used. Conservative E0 usage remains **5,822 s (97.03 min)** with **12,178 s (202 min 58 s)** remaining. The historical exclusion snapshot is not authorization to submit.

### December 12, 07:46 UTC guarded segment

[Preflight](../g0/74982-preflight.txt) confirmed 51 allocated GPU rows, 5,704 s plus the existing 118 s correction, 97.03 of 300 A100-min used and 202 min 58 s left. Association usage was 842 of 18,000 GPU-min. CPU sessions 74903, 74959 and 74977 and CPU guards 74982 and 74986 request zero GPUs. Estimate **74981** created no allocation. Guard 74982 failed before its batch began and the resulting held CPU request was cancelled. Its authorized CPU replacement **74986** started at 07:46:39 and bound single-GPU job **74989** at 07:46:42. [State evidence](../g0/74989-state.txt) shows a 60-minute limit and a deferred eligibility time of 07:50:42. Pending time adds no GPU cost.

### December 12, 20:16–20:29 UTC reconciliation

[Duplicate-aware accounting and deployment evidence](../g0/if8-preflight.txt) closes **74989** on b-19-21 at 08:02:45, FAILED after **637 s**. The batch and extern rows overlap the allocation. CPU guard **74986** completed at 08:03:01. The [52 GPU rows](e0-attempts.csv) total 6,341 s. With the historical 118 s correction, E0 used **6,459 s** (107 min 39 s), including 5,312 s failed provisioning. The 300 min limit leaves **11,541 s**. CPU Jupyter **75804** consumes zero GPU time. The association shows 853/18,000 GPU-min used and **17,147** remaining.

**75805** was the single whole-node two-A100 test-only estimate at 20:17:24, predicting 20:35:24 on b-20-35. No allocation. Single-A100 **75817** was the IF8 estimate at 20:29:08. CPU guard **75819** was submitted at 20:29:18. Only this guard may submit IF8. Reserve at most 7,200 s for failed configurations and 3,600 s wall, leaving 741 s outside those limits. The guard begins closing an unstarted request 180 s early. Reserve and actual charge are separate.

### December 12, 20:30 UTC IF8

[Start evidence](../g0/if8-status.txt) shows 75819 ready on b-10-18. It bound single A100 request **75821** at 20:30:26 with eligibility from 20:34:26. The first attempt on b-19-81 and the second on b-19-57 ended before batch entry at 20:36:56 and 20:40:59. Their duplicate-aware Slurm allocation rows total 229 s. The guard reserved 259 s including two transition intervals. The [IF8 report](../g0/if8.md) records the authorization and budget boundaries.

### December 12, 21:17 UTC closed IF8

[Terminal records](../g0/if8-terminal.txt) show **75821** requeued nine times, with allocation durations 128, 101, 95, 99, 113, 94, 98, 101 and 99 seconds. Total **928 s (15 min 28 s)**. Restart 9 was cancelled pending, zero elapsed, no allocated node. There is no GPU batch row. **75819** on b-10-18 was cancelled by UID 0 at 21:11:01 with no reason recorded. Its signal handler closed 75821 at the same timestamp. CPU Jupyter **75804** on b-10-1 had also been cancelled by UID 0 at 20:51:02. Zero-GPU **75911** on b-10-5 was opened after both jobs exited solely to reconcile accounting, then released. All three CPU allocations add zero GPU seconds.

| Cost basis | Seconds | Remaining against 18,000 s |
|---|---:|---:|
| [61 assigned A100 rows](e0-attempts.csv) | 7,269 | 10,731 |
| Plus historical 118 s correction | 7,387 | 10,613 |
| Plus IF8 transition reserve of 136 s | 7,523 | **10,477** |

The guard counted 1,064 s for the nine configurations including the 136 s monitoring reserve. Use **125 min 23 s spent, 174 min 37 s remaining** for conservative planning. Do not bill the 1,064 s on top of 928 s. Cumulative provisioning is 5,312 + 928 = 6,240 s, or 6,376 s with the additional interval reserve. The live share at 21:17:12 showed 865 of 18,000 GPU-min raw, nominal balance 17,135 min, and TRESRunMins 23. Subtracting that field as a further precaution gives 17,112 min. Its meaning for the final bill is unverified. The raw increase since preflight was 12 minutes while allocation rows show 928 s. Keep the higher allocation-based expense in the project ledger. No additional GPU request is authorized.

### December 13 UTC production accounting under e297

The owner replaced the earlier diagnostic cap with the live course balance. Only single A100 allocations are listed here. Use the parent rows from duplicate-aware Slurm accounting once each. The batch and extern steps share the allocation. A successful cloud startup can reset the displayed start time in Slurm, so these row totals need not reproduce every second of observed configuration or the association counter.

| ID | Work | Failed configuration seconds in retained rows | Last allocation seconds | Total A100 minutes | State |
| --- | --- | ---: | ---: | ---: | --- |
| 76343 | Original S1 | 275 | 7,213 | 124.80 | FAILED at process teardown |
| 76348 | Frozen base MATH filter | 186 | 4,829 | 83.58 | COMPLETED, original count gate failed |
| 76368 | B0 greedy then sample | 0 | 10,994 at 05:20:42 | 183.23 so far | RUNNING |
| 76421 | S1 isolated recovery | 52 | 699 | 12.52 | FAILED |
| 76450 | Original Qwen3 IFEval | 0 | 239 | 3.98 | COMPLETED |
| 76456 | Prefix comparison | 0 | 721 | 12.02 | FAILED at pre-step-9 instrumentation |
| 76486 | Prefix comparison | 0 | 1,295 | 21.58 | FAILED at V0 residual check |
| 76561 | V0 shutdown and conditional prefixes | 0 | 109 | 1.82 | FAILED before training, SIGSEGV |
| 76564 | Bound callbacks and prefix comparison | 0 | 3,356 | 55.93 | COMPLETED, strict equality failed |
| 76595 | First replacement S1 | 0 | 1,841 at 05:20:42 | 30.68 so far | RUNNING |

At 04:14:23 UTC, after the original S1 exit, raw GPU use was 1,234/18,000 minutes and the running allocation field was 1,112 minutes. At 04:23:52 UTC these fields were 1,245 and 1,282. The running field reserves time. Do not charge it in addition to actual use. The apparent provisioning start of 76564 was 04:23:40 UTC and the actual batch start was 04:25:31. Only 76368 and 76564 were using GPUs during the subsequent comparison. Zero-GPU sessions 76476, 76543, 76546 and 76553 add no GPU charge. The two held startup failures were cancelled before the single successful serial replacement.

At 04:48:36 UTC, before submitting the first replacement S1, use was 1,290/18,000 and TRESRunMins was 1,238. The new submission at 04:48:48 was configuring at 04:49:11 and began its batch at 04:50:04. At 05:20:42 the three concurrent jobs above were running. Use was 1,389/18,000 and TRESRunMins was 1,738. Zero-card session 76553 ended after 2,250 seconds. OOD displayed Completed but the later accounting row showed CANCELLED by 0 and a cancelled batch. The reason is unknown. The sole replacement interactive session was 76598.

The 05:07:13 UTC read-only partition query listed c12m85-a100-1, c24m170-a100-2 and a100-4-std as UP with MaxTime=UNLIMITED and AllowAccounts/AllowQos=ALL. The course association and normal QOS both showed an empty MaxWall field. This establishes no six-hour limit in those records. It does not establish guaranteed runtime, uninterrupted availability or granted multi-GPU capacity. Slurm assigned 20, 3 and 10 hours to 76368, 76564 and 76595 respectively. The observed time and the requested time are distinct.

Job 76564, DBIndex 15404150992721741824, ran from 04:25:31 through 05:21:27 UTC. Parent, batch and extern each reported COMPLETED 0:0 and 3,356 seconds. Count the parent once. No replacement comparison was submitted. Only 76368 and 76595 remained as GPU jobs at 05:21:32.

At 06:50 UTC on 13 December the personal portal showed 76595 Completed with 7,190 seconds elapsed (119.83 A100-minutes provisionally). This supersedes its running observation. The six-column parent, batch and extern records are pending. At 06:52 the portal showed 76368 Running with 04:34:42 elapsed (274.70 A100-minutes so far). These two observations are cumulative per job. Do not add them to earlier observations of the same IDs. The latest direct association read at 05:29 showed 1,411 of 18,000 GPU-minutes consumed, TRESRunMins 1,592. It predates both observations. Sessions 76598, 76632 and 76666 requested zero GPUs. See [portal evidence](../g0/ood-20261213.md).

### 13 December 2026, terminal accounting from session 77106

These parent totals replace the preliminary observations. Each row represents a single allocation including its concurrent steps.

| Job | Parent DBIndex | UTC interval | Parent and batch | Extern | Seconds | A100 min |
|---|---|---|---|---|---:|---:|
| 76595 | 15404150994269290496 | 04:50:02–06:49:52 | COMPLETED 0:0 | COMPLETED 0:0 | 7,190 | 119.83 |
| 76368 | 15404150984809428992 | 02:17:29–07:27:09 | FAILED 1:0 | COMPLETED 0:0 | 18,580 | 309.67 |

76595 is the first successful replacement. The earlier 76343 failure stands. The six-column file SHA-256 is `a013641d5c6d70efb14bd220ba4b3ebed1b8e651508d99a0a41bd4b034fabe5e` and the nine-row attempt inventory is `c5b16e37c3013a3172355f1e774fa347f5a94766b32a0a1b3f1691591c6c77ab`. Independent review preceded final verification of all twelve onsite checkpoint manifests and optimizer, scheduler, RNG, buffer and adapter records. Report SHA-256 `23d8d9f52794138c1bbece233ffe3ee03a5aaa94ecfb49180c8982d403693bb0` covers 96 updates, 768 groups including 190 active and 6,144 responses. The premerge source with null model identity cannot authorize evaluation.

The course balance read 1,609 of 18,000 GPU-minutes used at 17:02 UTC and 1,619 used at 17:22:19. The latter running reservation was 210 minutes. Slurm requeues prior to any batch had consumed 378 seconds for 77127 (fixed backward), 346 for 77128 (sample only) and 222 for 77129 (merge). At that instant 77129 and 77133 (prefix diagnostics) were configuring, and 77127 and 77128 were pending. No batch was verified for any of these four jobs at that observation. The [scoring record](../g0/e440.md) distinguishes the failed original export from later CPU-only replay.

### 17:35:48 UTC, Project3 allocation snapshot

The private redacted PSV from job 74159 onward has SHA-256 `eff1c6fb0155a91e7953ba4877c7c40c61b62da2a8e91f13972344e0be9d9738`. It preserves 267 project records plus eight nonoverlapping historical rows for 74908, 74959 and 75911 retrieved at 17:36:28. Fields in order are JobID, DBIndex, State, ExitCode, Start, End, ElapsedRaw, Timelimit, AllocTRES, Partition, Reason, Submit, Eligible, ReqTRES, NodeList and JobName. Preserve DBIndex as text. The 275 rows cover 73 job IDs, with 163 distinct parent pairs (JobID, DBIndex), 112 on the A100 partition. Child steps document execution and contribute no additional allocation seconds.

| Parent status | Records | Allocated one A100 | Elapsed seconds |
|---|---:|---:|---:|
| COMPLETED | 5 | 5 | 16,124 |
| FAILED | 7 | 7 | 29,254 |
| REQUEUED | 84 | 84 | 8,992 |
| CANCELLED | 14 | 1 | 61 |
| RUNNING in accounting, CONFIGURING in queue | 1 | 1 | 21 |
| PENDING | 1 | 0 | 0 |

The concluded allocation rows total 54,431 seconds (907.18 A100-minutes). This includes the 7,269 recorded seconds through 75821. The earlier 118-second historical difference and 136-second conservative allowance remain separate from these raw observations. The current 21 seconds belong to 77129. For 77127 and 77128, accounting had six REQUEUED rows each while the queue already showed the next pending request. Neither job had ended. At the same instant the account showed 1,636 GPU-minutes consumed of 18,000 and 97 reserved. Do not add reservations to usage or infer the cause of the account-wide difference from the project snapshot.
