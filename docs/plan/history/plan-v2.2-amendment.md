> Archived copy, superseded by docs/plan/PLAN.md (v2.2). Erratum: the power estimate in item 3 below used normal quantiles and an unpaired sqrt(2); the exact noncentral-t values are in PLAN.md §4.5 (n = 3 detects 3.26-4.90 pts at s_diff 1.0-1.5; 2 pts needs s_diff <= 1.19 at n = 5).

# PLAN v2.2 amendment (draft for Google review) — 2026-12-12

Author: Researcher (research lead). Base: PLAN v2 (main f5f43d8) + v2.1 amendment (review-plan-rl c28516e) + launch contract (cascade-analysis d4b6be0).
Inputs: report draft open questions (report-draft fae46c0, report/OPEN_QUESTIONS.md); CPU toy (toy-model f6e87cb, docs/toy/README.md);
closest-work read (research/neurips2026/cascade/staleness-closest-work.md).

## New evidence

1. Toy (11k-param GRU, 48 paired seeds/arm, PPO-off-policy-k, clip 0.2): H1 reversed. At matched stage-2 gain, k=8 retained
   +0.63 pp more stage-1 skill than k=1 (95% CI +0.47..+0.80), monotone in k (k=2 +0.34, k=4 +0.60). Clip fraction at k=8 0.95%.
   H2 (prior-task KL) R² 0.36 < 0.60. KL penalty at k=8 retained +1.03 pp; mu-GRPO repetition retained 1.58 pp less.
2. Literature: no prior work varies staleness and measures retention of another skill (gap confirmed, 16 papers).
   Staleness costs on the trained task are small (AReaL ≤2 pts at staleness 1–2, 2606.22570 ~2.7 pts from 2→16 updates).
   GRPO at k=1 forgets ~0.5–0.9% (Retaining by Doing). In Nemotron-Cascade 8B, IFEval ROSE 90.4→92.1 after Math-RL.
   Expected k=1 vs k=8 gap: 0–2 IFEval points; a null is the most likely outcome.
3. Power: with seed SD 1–1.5 pts, 3 seeds/arm detects only 2.3–3.4 pts; 2 pts needs 4–9 seeds/arm.
4. The repo's PLAN.md is v2; code follows v2.1 + launch contract.

## Decisions

D1 Source of truth. Commit v2.1 + launch contract + this amendment to docs/plan/ on main before S1. Report follows them.

D2 H1 becomes a two-sided estimate, not a one-sided confirmation. Primary output: paired k=8 minus k=1 matched-gain
   IFEval retention difference with 95% CI, plus the v2.1 ±3-point equivalence band. Secondary: trend over log2(k) across
   all four arms. Reason: toy shows the sign can be reversed (stale + clipped updates drift less), literature predicts ≤2 pts.

D3 Seeds by measured variance. P1 (k=1 and k=8, 2 seeds) gives the first seed-SD estimate. Then set n for k=1 and k=8
   to detect 2 pts at 80% power, capped at 5 seeds each; k=2 and k=4 stay at 3. If budget binds, cut order: R, then I2 to
   1 seed, then k=2, then extra seeds. Reason: 3 seeds cannot resolve the expected effect; endpoints carry the contrast.

D4 KL predictors. Log forward KL(pi_1||pi) on BOTH math prompts (primary H2, RL's Razor analogue) and IF prompts
   (secondary, RL Forgets! analogue) at every 16-update eval. Pre-register the head-to-head: which one has lower
   leave-one-k-out RMSE. (Sent to engineering 12/12.)

D5 LR. Keep stage-2 LR fixed at 1e-5 across k (practitioner setting; staleness at fixed hyperparameters). The P1 k=8 arm is
   the stability gate. If k=8 collapses, record it as a result under the v2.1 collapse rule; do not tune LR per arm.
   State the S·eta coupling (2607.01083) as a limitation.

D6 No-forgetting outcome. If k=1 shows no IFEval drop, keep the stage pair; report the CI-bounded effect of k plus the toy.
   Do not switch to the RM-RL fallback for this reason alone. Reason: a tight bound on a 1.7B cascade is informative and
   the Cascade 8B data predict little forgetting; switching costs days we do not have.

D7 Clipping. Keep symmetric eps=0.2 (no clip-higher) for all k. Mu-GRPO (2605.17570) reports relaxed clipping is needed at
   high staleness; our k≤8 clip fraction is expected <1%. Report clip fraction per arm. Full read of Mu-GRPO required to
   confirm it does not measure prior-stage retention.

D8 Wording. Call the k mapping "TRL buffer mapping with a custom colocated vLLM rollout and truncated IS (C=3)", not "exact
   TRL mapping". Throughput stays a measured column; remove it from the abstract (single GPU, no generation/training overlap).

D9 Math filter. Keep the base-model pass-rate filter. Report the zero-variance-group fraction under pi_1 from the training
   logs at no extra cost.

D10 Toy mechanism ablations (CPU, Codex): (a) clipping off, (b) LR scaled 1/k, (c) k=16,32, (d) a second S1 seed and a
   second task pair. Purpose: test whether the toy reversal comes from clipping-bounded drift, and whether it is robust.

## Requests to the reviewer
Accept, reject or modify D1–D10 with reasons. Flag anything that changes the I1 budget beyond the 286 A100-hour account
balance or the 12/22 deadline. Check D2/D3 statistics (paired t with small n vs bootstrap; equivalence band).
