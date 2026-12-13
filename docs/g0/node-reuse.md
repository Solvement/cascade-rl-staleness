# G0 node reuse check, 2026-12-12 UTC

**Decision: no allocation.** The controller accepted one test-only request and returned estimate **74945**. No new GPU request or CPU guard was submitted. The partition offered no plain idle node and there was no demonstrated handoff between jobs on a running machine. A static list would allow Slurm to power up a previously selected node after it shut down.

## What the course scheduler accepted

[NYU's Burst guidance](https://services.rt.nyu.edu/docs/cloud/hpc_bursting_to_cloud/intro/) describes partition approval and normal batch submission. We used the existing CPU terminal for Jupyter 74903, course account `cs_gy_6923-2026fa` and partition `c12m85-a100-1`. No priority, reservation, account, partition or power settings were changed. The live partition was UP and exclusive, with preemption off. The local client advertised [`--exclude`](https://slurm.schedmd.com/sbatch.html#OPT_exclude). The successful [`--test-only`](https://slurm.schedmd.com/sbatch.html#OPT_test-only) validates the specific request and supplies a scheduler estimate. It creates no job or reservation.

The [single snapshot tool](../../hpc/g0_candidates.py) used public node states, queue times and the user's own unsuccessful course allocations since August 1. It checks the 400-node roster, intersects exact plain states with node registration and running-job observations, and verifies that Slurm expands the exclusion list to precisely the rejected set. As a conservative stability check, a running job needed 180 s elapsed and one requested GPU. This is a local selection rule. A previous unsuccessful allocation disqualified a node even when the cause was unknown.

At 07:12:23 the [snapshot](74945-scope.json) showed 52 plain allocated nodes, 329 powered down, 9 powering down, 6 draining with a power transition, 4 configuring and no plain idle node. Of the 52, one job was too recent and 23 others had adverse history. The test excluded **372 nodes**, including b-19-85, leaving **28 eligible names**. It requested exactly one node, one task, one GPU, eight CPUs and 64 GiB. It did not specify a required node list. Never replay this historical list as a current one.

## Why the estimate was insufficient

See the [terminal evidence and exact test command](74945-test-only.txt). At 07:12:44 the command exited 0 and estimated **b-19-197 at 09:37:34**. The running job's expected end was 08:51:34. The 46-minute gap exceeds the global 300 s suspend setting. Earlier completion of the incumbent could lengthen the gap. Both times are estimates.

- At 07:08:29 b-19-66 was running with an expected end at 08:02:37. It actually finished at 07:08:41. By 07:09:22, only 41 s later, its state was POWERING_DOWN. The 07:13:14 observation showed DRAIN, NOT_RESPONDING and POWERING_UP for that name, with a different finishing job.
- b-19-22 had an expected end of 08:56:36. Its last busy timestamp was 07:10:12 and the 07:10:57 observation already showed it powering down.
- All 52 running starts were just 3–30 s after the corresponding slurmd startup. The partition had `PowerDownOnIdle=NO` and `SuspendTime=GLOBAL`. The controller reported a separate `epilog_suspend.sh` and `prolog_resume.sh`. The [ordinary idle suspend policy](https://slurm.schedmd.com/power_save.html) therefore cannot establish a guaranteed 300 s reuse window. The observed transitions are consistent with job-specific teardown. The hook implementation and exact site policy remain unverified.
- All 400 available and active feature fields were null. No administrator-provided warm-node [constraint](https://slurm.schedmd.com/sbatch.html#OPT_constraint) was visible. [`--delay-boot`](https://slurm.schedmd.com/sbatch.html#OPT_delay-boot) concerns rebooting to satisfy features and cannot establish protection from cloud provisioning here.

## Coverage and cost

The 12,178 s remaining diagnostic allowance leaves 898 s in reserve for a **188-minute** allocation. This preserves the previous contingency of at least 893 s. The test included the 240 s deferred start and a conservative [completion deadline](https://slurm.schedmd.com/sbatch.html#OPT_deadline) of 12:22 UTC to allow cleanup before Jupyter's scheduled 12:48:07 end. At 188 minutes the latest start fitting that deadline was 09:14. The estimate exceeded it by 23 min 34 s. Its implied completion at 12:45:34 was just 153 s before the scheduled Jupyter end. An accepted test does not guarantee the deadline can be met.

The projected wait from 07:12:44 was 2 h 24 min 50 s. A 2 h CPU guard starting at the time of the test would have expired 24 min 50 s before the projected start. The [original guard](../../hpc/guard.sh) also exits when the batch log becomes nonempty. The [one-shot wrapper](../../hpc/g0_guard_submit.sh) attempts pending-only cleanup on an abnormal exit before that point. Neither protects against a subsequent forced restart after batch entry. A future authorized run would need an independent guard with verified lifetime through the last allowed execution and retry window, pending-only cleanup, a server-side latest-start bound, and the existing restart refusal. The site may end interactive sessions early. Extending the CPU guard alone does not solve the absence of evidence for warm reuse.

At 07:13:50 the only live job was CPU 74903. The ledger remained at 51 allocated rows and 5,704 recorded seconds. See [accounting](../plan/LEDGER.md). No Python training, CUDA step, evaluation, B0 timing or filter work was attempted.

## Remaining options

Ask NYU HPC whether this course partition can retain a VM between jobs, offers a supported warm-only feature or has a known provisioning issue for job 74917 on b-19-85. No external message was sent. Another valid basis would be an observed normal idle window with consistent boot and registration timestamps across successive jobs, fresh node eligibility, and a new estimate inside the protected time window. Retain the one-job and course-only limits. No recurring check or automatic submission was added.
