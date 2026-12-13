# Decision record: S1 76343 failure and replacement S1 (2026-12-12)

Status: owner-approved; folded into PLAN v2.3 §5.2. This file is the decision record. Kept outside `docs/plan/DECISIONS.md`, which engineering owns on e0-rl-stack.

Sources:
- Item 6 comment e362 (failure report and isolation rule).
- e0-rl-stack 4a35b35, `docs/g0/production.md`, "Selection rule after 76343": rule pre-fixed before any diagnostic score.
- review-plan-rl 6a5899b, `docs/reviews/s1-e362-replacement-review.md`: Google audit; approves the protocol principles; requires a code isolation fix before any diagnostic merge.

Facts:
- S1 76343 wrote step 96 on 2026-12-12 at 23:06:42 ET, then raised raw_delete and SIGABRT while freeing CUDA memory.
- OOD shows FAILED / NonZeroExitCode. The program's complete marker does not change that.
- All 96 steps finite; active groups 191/768; reward sum 3,440.

Decisions:
1. 76343 = FAILED. Not merged. Not scored for acceptance. The record is kept and never deleted.
2. Failed artifacts and the original first-eight-step 49/50 blind review are diagnostic only. They never become a formal model and are never used for model selection or tuning.
3. Valid replacement S1 = the first attempt that trains from the repaired, original base model with the same configuration, from scratch, fully, and whose process, Slurm job and .batch step all exit normally.
4. On the replacement: re-run the first-eight-step check and a new blind review. The three-way strict resume check is accepted separately. Twin drift means stop and judge.
5. Original requirements stay: reloaded merged model ID as pi_1, strict IFEval +5 gate, reference check, dual-domain KL.
6. P1 stays paused until the replacement S1 passes. B0 continues.

Conflicts between sources and these decisions: none found.
