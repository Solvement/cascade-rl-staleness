# Plan changelog

## v2.2 (2026-12-12), consolidating v2 + v2.1 + launch contract + v2.2 amendment as modified by Google review 890f9ca

One canonical docs/plan/PLAN.md; earlier documents archived in docs/plan/history/ and docs/reviews/plan-v2.2-review.md.
1. D1: single spec, frozen on main before P1; protocol-code parity gate for cascade-analysis before I1 analysis.
2. D2: H1 two-sided; classification reversal / material_increase / small_increase / bounded_small / uncertain; paired t only at seed level; seed-fixed-effects log2(k) trend.
3. D3: endpoints n = 5 (4 if capacity binds) from G0 capacity, not P1 variance; exact noncentral-t power table replaces the amendment's normal approximation; cut order R -> seeds 5->4 -> I2 1 seed -> seeds 4->3 -> k = 2.
4. D4: forward KL on math (primary) and IF prompts (secondary) with a G0 timing gate and a pre-registered head-to-head rule.
5. D5: stage-2 LR 1e-5 shared across k; a P1 collapse or stall changes the shared LR and reruns P1; frozen after I1 launch.
6. D6-D9 accepted as drafted, with the review's execution notes (separate upper/lower clip fractions, C = 3 provenance, abstract throughput todo removed).
7. D10: toy ablations run in a separate CPU Codex session, NOT gated behind G0 (research-lead override of the review); review's k = 32 STEPS = 160 fix and matched-gain check for the LR/k arm kept.
8. Budget re-estimated at about 113-209 A100-h of about 286 (b_S2 in {8, 16}).
9. Codex cross-review (report-draft b7e3742, docs/reviews/REVIEW-codex.md) folded in via research-lead decisions P1-P7 (docs/plan/history/xreview-decisions.md); these win over the Google review: fixed gain grid from P1 (G_P1, v2.1 grid as sensitivity); sign D_s = retention(8) - retention(1); conservative 95% CI margin rule replacing the Google classification labels; n = 5 frozen before I1 (seed cut to 4 only at G0, never to 3); per-seed trend slope primary with fixed-effects OLS as sensitivity; H2 and KL head-to-head on the balanced 3x4 core; pi_1 = reloaded merged model ID. M6 collapse / clip / throughput definitions and the M7 run matrix adopted. P8 kept as report-only work.

## v2 (2026-12-11), applying Google review of v1 (REVISE, docs/reviews/plan-v1-review.md)

1. k redefined as ScaleRL PPO-off-policy-k (steps_per_generation = k x grad_accum, num_iterations = 1): pure staleness, compute matched across k by construction. Repetition (num_iterations) becomes optional control R. TRL flags pinned: dapo loss, constant LR, top_p 1, IS correction on, k = 1 noise floor logged. (CR1)
2. S1 LoRA merged into standalone pi_stage1 before stage 2, with a reference-log-prob assertion; I2 is k = 8, beta 0.05, 2 seeds, framed as current-task reverse KL (2607.04364). (CR2)
3. S1 runs before P1; P1 runs from pi_stage1 with k = 1 and k = 8 controls, 2 seeds; 3-point threshold with bootstrap CI. Code+IF fallback replaced by sandbox-free RM-RL fallback. (CR3)
4. Eval cadence: core metrics every 20 steps, full panel at endpoints; E rebudgeted. H1 paired by seed with bootstrap; H2 run-level / mixed-effects with a 1-df log2(k) term and leave-one-k-out RMSE. (CR4)
5. KL: cached pi_stage1 samples at T = 1, exact per-token forward KL by chunked softmax; k3 for 8B. (CR5)
6. G0 adds sacct, 40 GB fit with sleep mode, MATH pass-rate filter, dedup against test sets; B0 adds MathRL checkpoint, greedy IFEval only; I3 dropped; report requirements listed. (CR6)
Also cited: mu-GRPO 2605.17570, RL Forgets! 2607.04364, Retaining by Doing 2510.18874.

## v1 (2026-12-11)

Initial plan after topic switch from GCSD.
