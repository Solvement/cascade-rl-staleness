# G0 startup diagnosis, 2026-12-12

**Current finding, 07:04 UTC.** The protected [replacement 74917](74917-state.txt) never reached the batch script. On b-19-85 at 07:02:24 and 07:03:04 the controller reported `ALLOCATED+CLOUD+NOT_RESPONDING+POWERING_UP`. It was still CONFIGURING at 07:04:03, requeued at 07:04:04, and then marked POWERING_DOWN. Its recorded boot and slurmd start timestamps predate the request. There was no `.batch` accounting row, host log, GPU trace, training output, timing directory or MATH filter state. The CPU guard stopped the retry after 5 s. No Python, CUDA or optimizer measurement can be attributed to this allocation.

The 115 s duration was below the configured 600 s ResumeTimeout. There was no failed-node detail and the node reason said only that the job was finishing. Recent starts continued elsewhere on the partition. Neither a systemic outage nor a specific cloud capacity error is proven. The next useful evidence is the site's provisioning or controller log for `slurm-cloud`, b-19-85, job 74917, 07:02:09–07:04:04 UTC. The separate 74908 release error should be reported with its original hold and zero elapsed time if site support is contacted. No support request was sent.

**Follow-up at 06:51 UTC.** Terminal access on 74903 restored live scheduler visibility. The [recovered records](74908-state.txt) show 74389 first lost its node at 02:04:11. Its restarted allocation was cancelled by UID 0 at 02:41:01. CPU 74807 was also cancelled by UID 0 at 05:51:01. The reason for the system cancellations is not recorded. Job 74558 has no batch step. The 74165 batch ran for 510 s on b-19-9. [Updated recovery instructions](resume.md) supersede the earlier access and hold/release advice below.

**Decision at 05:28 UTC (00:28 ET): blocked before live scheduler checks.** No new allocation, guard, automation or campaign. The [previous result](74558-state.txt) isolates a provisioning failure. It does not identify a specific cloud quota, outage or hardware defect.

## What was visible

The authenticated Burst [My Interactive Sessions](https://ood.burst.hpc.nyu.edu/pun/sys/dashboard/batch_connect/sessions) card showed CPU Jupyter 74807 running on b-10-9, created 05:17:03 UTC, 24 cores, 5 h 55 min left on the 05:22 card. That implies an end around 11:17 UTC if uninterrupted. The normal OOD Connect form POST to the existing Jupyter login returned HTTP 401. The popup remained on the Jupyter login page. The owner was asked to complete the normal login for 74807 and leave the file browser open. No credentials were saved and no other session was launched.

The 74389 card said Completed. It had been running at 02:34:29 and its [previous expected end](closing-state.txt) was 08:07:37 UTC. The card implies an early end, but cannot distinguish a normal server exit, a cancellation, or node loss. Check the duplicate accounting rows and batch exit codes before attributing a cause. Preserve work in scratch and rely on the independent batch job and CPU guard after a validated release. Do not use keepalives or change timeouts.

No terminal was available to refresh `squeue`, `sinfo`, `sacct -D`, `sshare`, partition limits or the exact CPU time left. The coordinator's 05:15 UTC UI count of 60 running and 65 queued on the A100 partition cannot establish new GPU execution or rule out duplicate work. No test-only request was sent. All Slurm numbers below are historical.

## Where the previous attempt stopped

| Boundary | Evidence for 74558 | What to require next |
|---|---|---|
| Request | One course A100 for 190 min on `c12m85-a100-1`, no fixed node, type constraint, feature or reservation | Check partition and request, guard ready, no duplicate |
| Allocation | b-19-54 at 02:32:08, 12 allocated CPUs and 64 GiB. At 02:33:54 `sacct` showed RUNNING at 106 s while `squeue` showed CF | Separate live CF, R and pending reasons. Check eligible plain idle nodes or recent genuine starts |
| Batch | Requeued at 02:33:55 after 107 s. No batch log. CPU guard 74559 stopped the pending restart at 02:34:08 | Inspect `.batch` attempt, first host log line and `nvidia-smi` identity |
| Container and Python | No evidence of entry | Require separate container and interpreter log lines |
| CUDA and training | No CUDA or update evidence | Require device identity and synchronized CUDA result, then actual step 1 in each arm's metrics file. The probe alone is not training |

The older v1 [74165 record](../plan/e0-attempts.csv) had eleven failed attempts before the successful 00:23:05 allocation of 510 seconds. [Ten recorded steps](74165-v1-R.jsonl) establish real v1 execution. Comparing `3c865b4` to `f321f63`, the only change in `hpc/gpu.sbatch` was adding `--no-requeue`. The same one-node, one-task, 8-CPU, 64 GiB, generic single-GPU request and container wrapper were used in both versions. The controller assigned 12 CPUs on 74558 and overrode no-requeue. The current training command and model differ. There is no evidence that lowering RAM, pinning b-19-54, changing the GPU request or replacing Python would repair a pre-batch failure. Current node eligibility and any cloud capacity reason remain unverified.

## Local repairs and verification

- The old empty-queue shell test passed when a simulated `squeue` returned exit code 1 with no text. The [one-shot snapshot](../../hpc/g0_preflight.sh) now fails on a query error, surfaces both step and allocation records, and rejects an existing GPU request or CPU guard. It makes no submission or automatic capacity decision.
- The old [guard](../../hpc/guard.sh) returned 0 after one simulated controller error. The revised guard stays unarmed on failure, waits within its CPU walltime and reports readiness only after verifying the exact job, owner, account, partition and restart count. The [runbook](resume.md) requests a held job so the CPU guard can arm before release. On 74558 the guard only started 58 s after GPU allocation. If holding or releasing is unavailable, do not substitute an unguarded request. Controller-enforced retries can still consume configuration time between guard checks. A restarted diagnostic batch now refuses to start the workload.
- The combined diagnostic pins b=8, records each task exit code, and now distinguishes container startup, Python startup and the first synchronized calculation on a single A100 40 GB. Independent tasks still run after a task error if the shared CUDA probe succeeded. A failed common probe stops the run.
- Local Git Bash `tests/test_hpc.sh`, `tests/test_g0_startup.sh` and six Python tests in `tests/test_g0_probe.py` exercise the shell paths, mocked scheduler and mocked device. There was no real GPU, remote code update or Slurm request during these checks. The fixes improve safety and diagnosis. They cannot provision a node.

## Next decision

Stage only the changed HPC files and test script in the existing Project3 scratch directory after checking for live work. Run the [resumption checks](resume.md) from the existing Jupyter terminal. Compare the timestamps of current R jobs and actual batch starts against the old floor of 56–60. Exclude cold, powering, drained or unavailable nodes. Check eligibility against the course association. Require concrete recovery, a fresh quota, time left for the guard and no other work before one held request. Without those conditions, stop and preserve the failure evidence for NYU HPC support. Do not send support mail automatically.
