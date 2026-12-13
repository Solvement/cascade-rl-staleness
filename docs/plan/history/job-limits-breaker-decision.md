# Decision record: job time limits and the failed-allocation review line (2026-12-13)

Status: research-lead decision (Claude group, msg_7cb48b752fcb), Google review ctx_c15224bb0caa CONDITIONAL PASS, accounting handoff msg_ef1fef7b61bd (17:35:48 UTC). Folded into PLAN v2.3 "Changes in v2.3" item 3, §6 and §11, marked [v2.3 amendment, 2026-12-13].

Sources: item 6 e390, e450, e453, e455, e459; Google review ctx_c15224bb0caa (follow-up of ctx_0c11e707c26b).

## 1. "6 h job caps"

Fact (e390, 05:07 UTC): the course single- and dual-A100 partitions have MaxTime UNLIMITED; the course association and the normal QOS have empty MaxWall. These checks did not show a uniform six-hour limit.

Actual requested limits: S1 76595 10 h, 76564 3 h, B0 76368 20 h, missing avg@8 sampling 77128 48 h (e453). Merge-reload 77129 1 h (e455); twin evaluation 77133 2 h (e459).

Decision:
1. "6 h job caps" stays in PLAN only as a historical record.
2. That these checks did not show a uniform limit is not proof of no preemption. It does not replace measured wall clock.
3. The Claude group withdraws its earlier claim in the candidate A opinion that a 6 h Burst cap exceeds the about 3.5 h I1 run. Candidate A does not depend on it.

## 2. Time-limit rule

1. Per job, estimate one complete run's wall clock with the same method within a stage: measured s/step x steps + evaluation, KL, startup and merge overhead, plus a margin.
2. Arms within a stage use the same method, each from its own measurement, so no arm is more exposed to time-limit technical failures.
3. About 1.5x is only a forward-looking starting point. Set the stage upper bound from measurements and the concurrently usable balance (review condition 4: avoid inflating TRESRunMins with >= 2 concurrent I1 jobs).
4. Time limits and reservations are not charge commitments. Slurm charges actual elapsed time.
5. Record the requested limit and the actual elapsed time per job.
6. In-flight jobs are not changed.

## 3. 20 A100-h failed-allocation review line

A review line, not a budget cap. The owner set no compute-saving caps.

1. Counts from job 74159 on. Separate from the G3 rerun budget.
2. Per distinct allocation DBIndex: parent-row ElapsedRaw x GPU count from AllocTRES. .batch and .extern rows are never added.
3. Missing AllocTRES: use the requested or partition GPU count as a separately listed conservative upper bound. Zero-GPU jobs are excluded.
4. A job missing its .batch row is checked against logs and events. It is not treated as a proven failure.
5. Never-allocated zero-second jobs are listed separately.
6. Jobs that failed after entering .batch are counted under the e401 technical-failure rule, not here.
7. On crossing: in-flight work continues; only new submissions pause; immediate review by the other model group and Google; no design change. The owner is not asked.

## 4. Accounting (17:35:48 UTC, 2026-12-13)

- Balance: 1,636 of 18,000 GPU-minutes used, 16,364 left. TRESRunMins 97 listed separately.
- Full 275-row check against 61 historical items. Closed parent allocations of this project: 54,431 GPU-seconds.
- Conservative review total (formula confirmed by engineering, follow-up dispatch ctx_6b82684e6b8e): 9,171 s = 8,992 + 61 + 118, about 2.55 A100-h, far below 20.
  - 8,992 s: 83 positive-duration REQUEUED parent allocations with no .batch seen.
  - 61 s: job 74159, a separate parent row cancelled during configuration.
  - 118 s: job 74419, the historical gap between the observed configuration time and its 0 s parent row; a conservative estimate only.
- 74419 anomaly: parent ElapsedRaw 0 s, but a 1 s .batch child step of the same DBIndex exists. The 1 s is not added. 74419 is not counted as an 84th proven pre-batch failure.
- 9,171 s serves the conservative review only. The closed-ledger 54,431 GPU-seconds include the 8,992 s and 61 s, not the 118 s and not the 1 s .batch.
- This replaces the Google review's estimate (about 2.1-2.2 A100-h, from 6,240 s pre-e297 plus later pre-batch requeues) and its 1,619/18,000 GPU-minute figure at 17:22:19 UTC.
- Actual consumption, parent rows, time limits and reservations are separate quantities.
- §6 budget: the old balance (about 286 A100-h, 12/12 07:04 UTC) is replaced. B0 avg@8 runtime is still to be measured; greedy run time is not used as an observation for it.

## 5. Disclosures for the report

1. PLAN's 6 h cap did not match the cluster; replaced by per-job limits from measurements.
2. Requested limit and actual elapsed per job.
3. Time-limit stops and e401 technical-failure reruns, by stage, k and seed.
4. Cumulative failed-allocation A100-h and whether the review line was crossed.
5. Split of total A100-h into normal training, evaluation, technical failures and failed allocations.

## Open

Per-submission deduplicated sacct -D / sshare enforcement on the engineering and research side.
