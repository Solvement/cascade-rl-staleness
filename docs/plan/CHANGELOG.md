# Plan changelog

## v2.3 (2026-12-12), owner-approved amendment of v2.2

v2.2 archived unchanged as docs/plan/history/PLAN-v2.2.md. Amended text in PLAN.md is marked [v2.3 amendment]; pre-registered v2.2 text is kept beside it.
1. MATH pool: G0 gate (>= 3,000 eligible) FAILED. Filter job 76348: 6,947 prompts, 27,788 verdicts, hit counts 0-4 = 1214/552/566/804/3811, eligible 1,922 (27.67%). Owner proceeds with the 1,922 prompts; no unfiltered prompts, re-filtering or expansion. b_S2 = 8 frozen; 1,152 prompts per 144-update run without replacement; identical ordered stream across k within a seed; P1 same rule. Post-hoc margins (1,922 / 1,152 = 1.67) do not replace the gate. b_S2 = 8 deviates from the G0 largest-b rule (pool capacity; 12/18 wall clock). Report disclosures listed in §2.2.
2. Balanced I1: k in {1, 2, 4, 8} x 5 seeds = 20 runs. H1 unchanged (k = 8 vs k = 1, n = 5). Trend on seeds 1-5 (df = 4); fixed-effects OLS over 20 runs (df = 14). H2 core = all 20 runs. G2 parity gate updated. R and I2 stay at 2 seeds.
3. Compute-saving reductions removed: n = 4 fallback, 8 A100-h IF-KL cap, seed cut 5 -> 4. Safety items kept: provisioning breaker, checkpoints every 8 updates, 6 h job caps. Cuts now only for wall-clock deadline risk.
4. Budget: I1 about 70 A100-h (3.5/run incl. evals); total about 110-150 of about 286.
5. Quality bar added to §1: top-venue result; completeness, full eval panel, logs and reproducibility over saving compute.
6. S1 76343 failure and replacement rule (2026-12-12; e362, pre-fixed at e0-rl-stack 4a35b35, reviewed at review-plan-rl 6a5899b): 76343 recorded as FAILED (SIGABRT at CUDA free after step 96; OOD NonZeroExitCode), not merged, not scored for acceptance; failed artifacts and the 49/50 blind review are diagnostic only; valid replacement = first full from-scratch run on the repaired original base with the same config and normal process, Slurm job and .batch exits; new eight-step check and blind review; strict resume check separate; twin drift = stop and judge; pi_1 ID, +5 gate, reference check and dual KL unchanged; P1 paused until the replacement passes; B0 continues. Decision record: history/s1-76343-decision.md.
7. Continuous-run rule, candidate A (2026-12-13; owner approval e401; proposal resume-76564-pending.md; review review-plan-rl aae0c99 vs e0-rl-stack 6b0d017): formal training accepts only continuous runs from the specified start (no resume, splicing or make-up steps; pre-training requeue allowed); predefined technical failures rerun from the run's start, first valid result kept, all attempts kept, rerun counts per arm reported; 76564 record kept (normal exits, 10/10 pre-sampling state match, strict trajectory reproduction FAILED, twins diverged at step 4/5, no tolerance, no equivalence claim); G3 scope is statistical, not bitwise. Pending: engineering investigation and final admission; twin evaluation endpoint missing (runs ended at step 16), substitute is an open owner decision (e402); G0 restart check under A open; P1 paused. Decision record: history/continuous-run-decision.md.
8. G0 wave trace under candidate A (2026-12-13, research-lead decision following candidate A and review aae0c99 §5.2 item 3): the k = 8 two-complete-wave trace keeps group integrity, sample identities and no duplicate or lost updates across wave boundaries within one continuous run; the restart part is dropped (circular gate); replaced by a negative check that the stage-2 trainer and cascade-analysis reject formal runs with a resume or more than one launch after .batch start (only pre-.batch Slurm REQUEUED allowed), tested once with a synthetic event log. Open: the three 76564 clean exits must be confirmed from sacct terminal state, not only execution.json.
9. Technical-failure rule aligned with the e401 record (continuous-training-e401.md, item 6 e404; stage-2 scope; S1 replacement order unchanged): pre-registration of conditions, attempt numbers and fresh output directories; scheduler time-limit stops counted as technical failures with cause fixed and whole rerun in a new directory; engineering errors fixed only without changing the experiment definition, abnormal exits never valid; zero-variance groups, numerical divergence, insufficient gain and deliberate exits are not technical failures; unknown causes stay pending, no presumed success or rerun; eval-only failures redo the missing eval, never retrain; pre-resubmission checks and stop on repeated or grouped failures; first compliant result in pre-registered order; disclosure by stage, k and seed of submissions, requeues, failures with causes, reruns and inclusion, plus cross-arm missingness.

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
