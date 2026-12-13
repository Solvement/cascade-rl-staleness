# Decision record: continuous-run rule, candidate A (2026-12-13)

Status: owner-approved 2026-12-13 (item 6 e401). Folded into PLAN v2.3 §5.2. Engineering investigation and final admission are pending.

Sources:
- Proposal `resume-76564-pending.md` (research notes, not in repo), candidate A.
- Google review: review-plan-rl aae0c99, `docs/reviews/resume-76564-triad-audit-review.md`, audited against e0-rl-stack 6b0d017.
- Item 6 events e400-e402.

Decisions:
1. Formal training accepts only runs completed continuously from the specified start. No mid-run resume, splicing or make-up steps across attempts. Keep start point, actual step sequence and Slurm evidence. Requeue before training starts is allowed.
2. Technical failure (node allocation failure, preemption, hardware, abnormal process exit) is defined before formal launch. After confirming the end state, no duplicates and enough budget, rerun from that run's start with identical settings. Keep every attempt; take the first valid result. Collapse, low scores and missed research gates are never technical failures. Report rerun counts per arm; check clustering by k.
   Aligned 2026-12-13 with the e401 record (`continuous-training-e401.md`, item 6 e404): adds pre-registration, scheduler time limits as technical failures, engineering-fix limits, unknown causes kept pending, eval-only failures, pre-resubmission checks and per-stage/k/seed disclosure. Full text in PLAN §5.2.
3. 76564 record kept: three runs exited normally (Resolved 2026-12-13: sacct confirms 76564, 76564.batch and 76564.extern COMPLETED 0:0, 04:25:31-05:21:27 UTC, 3,356 s each (parent counted once; e0-rl-stack 6b0d017 `docs/plan/LEDGER.md` line 147). The three child processes each returned 0. Strict trajectory reproduction still FAILED.); 10 pre-sampling state items matched after resume; strict trajectory reproduction FAILED. Saved-state strict equality stays a hard gate. Uninterrupted twins diverged (step-4 grad norm, step-5 reward sum): no tolerance from this pair, no equivalence claim.
4. G3 scope: statistical reproducibility, not bitwise.
5. G0 wave trace (research-lead decision, 2026-12-13; follows candidate A and aae0c99 §5.2 item 3): the k = 8 two-complete-wave trace keeps group integrity, sample identities and no duplicate or lost updates across wave boundaries within one continuous run. The restart part is dropped: formal runs never resume, so a resume test would be a circular gate. Replacement negative check: the stage-2 trainer and cascade-analysis reject any formal run whose events contain a resume or more than one launch after .batch start; only a Slurm REQUEUED before .batch start is allowed. The check is tested once with a synthetic event log.

Pending (not done):
- Engineering investigation and final admission (review aae0c99 §5.1 blocks A1-A3).
- Twin evaluation: resolved 2026-12-13 (owner): evaluate the step-16 checkpoints of Full-1 and Full-2, early divergence only, diagnostic only, no new training. See `ifeval-letters-twin-decision.md`.
- P1 stays paused.
