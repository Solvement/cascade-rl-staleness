# Project3 plan v2.3: the retention cost of rollout staleness in cascaded RL

Status: v2.3, 2026-12-12. Canonical spec. Freeze before P1 launch. Due 2026-12-22 23:59 (8-page report + reproducible repo).
v2.3 is an owner-approved amendment (2026-12-12) of v2.2 (`history/PLAN-v2.2.md`). Amended text is marked **[v2.3 amendment]**. Pre-registered v2.2 text is kept where it records what was pre-registered.
v2.2 merges, later winning: PLAN v2 (f5f43d8) < PLAN v2.1 (`history/PLAN-v2.1.md`) < launch contract (`history/launch-contract.md`) < v2.2 amendment (`history/plan-v2.2-amendment.md`) as modified by the Google review (`../reviews/plan-v2.2-review.md`, 890f9ca) < research-lead decisions P1-P7 on the Codex cross-review (`history/xreview-decisions.md`; `../reviews/REVIEW-codex.md`, report-draft b7e3742). No empirical outcome is claimed. G0 is open. **[v2.3 amendment]** The G0 MATH-filter outcome is recorded (§2.2 Data, §5.2): the pre-registered gate failed.
Background: `docs/research/`. Changes: `docs/plan/CHANGELOG.md`.

## Superseded documents

This file replaces all of the following. Where any of them disagrees with this file, this file wins. They are kept for audit only.

| Document | Location | Status |
|---|---|---|
| PLAN v2.2 | `docs/plan/history/PLAN-v2.2.md` (main 9c8c4f2) | Superseded by the v2.3 amendment |
| PLAN v2 | `docs/plan/PLAN.md` at f5f43d8 | Superseded |
| Protocol amendment v2.1 | `docs/plan/history/PLAN-v2.1.md` (review-plan-rl d197fb2) | Superseded |
| Launch decisions | `docs/plan/history/launch-contract.md` (cascade-analysis 4f16661) | Superseded |
| v2.2 amendment draft | `docs/plan/history/plan-v2.2-amendment.md` | Superseded; D1-D10 applied below as reviewed |
| Google review of v2.2 | `docs/reviews/plan-v2.2-review.md` (890f9ca) | Applied; D10 gating overridden by the research lead; D2/D3 statistics partly overridden by P1-P6 |
| Codex cross-review | `docs/reviews/REVIEW-codex.md` (report-draft b7e3742) | C2, HIGH-1..6, M6, M7 applied via P1-P7; C1, HIGH-4, M1-M5, M8, L1-L2 are report work (P8) |
| Research-lead decisions on the Codex review | `docs/plan/history/xreview-decisions.md` | Applied (P1-P7); P8 report-only |

## Changes in v2.3 (amendment, 2026-12-12, owner-approved)

These win over the v2.2 list below where they conflict.
1. **MATH pool (A).** The pre-registered G0 gate (>= 3,000 eligible) failed: 1,922 eligible. Reason for the amendment: the owner chose to proceed with the eligible pool instead of re-filtering or expanding it. b_S2 = 8 is frozen. Each 144-update run draws 1,152 prompts without replacement (§2.2, §5.2).
2. **Balanced I1 (B).** Reason: the owner authorized the remaining course compute, quality first. I1 = k in {1, 2, 4, 8} x seeds 1-5 = 20 runs. H2 core = all 20 runs. The trend uses all four k with 5 seeds each (§4.2, §4.3, §5.1).
3. **No compute-saving reductions (B).** The n = 4 fallback and the small A100-h caps that only saved compute are removed. Safety items stay: provisioning-failure breaker, checkpoints every 8 updates, 6 h job caps (§3, §6, §7). **[v2.3 amendment, 2026-12-13]** "6 h job caps" is kept as a historical record only. e390 checked the partition, course association and QOS. These checks did not show a uniform six-hour limit. Per-job time limits from measured wall clock replace it; the breaker becomes the 20 A100-h failed-allocation review line (§6).
4. **Quality bar (C).** The target is a result publishable at a top venue (§1).
5. **S1 76343 failure and replacement rule (D).** Reason: the first production S1 (job 76343) failed at process exit (item 6 comment e362). The replacement rule was pre-fixed at e0-rl-stack 4a35b35 before any diagnostic score and audited by the Google review at review-plan-rl 6a5899b. 76343 is recorded as FAILED; a replacement S1 is defined; P1 stays paused (§5.2).
6. **Continuous-run rule, candidate A (E) [2026-12-13].** Reason: resume check 76564 failed strict trajectory reproduction, and two uninterrupted runs also diverged. The owner approved candidate A on 2026-12-13 (item 6 e401). Formal training accepts only runs completed continuously from the specified start. G3 claims statistical, not bitwise, reproducibility. Engineering investigation and final admission are still pending (§5.2).

## Changes from v2.1 (v2.2; superseded where v2.3 conflicts)

1. One canonical spec (D1). Commit to main before P1 launch, not before S1. Protocol-code parity gate added before I1 analysis (§5, G2).
2. H1 is a two-sided estimate (D2). Seed-level CI is paired t only. Classification, sign and trend as amended by P2, P3 and P5 (item 9).
3. Seeds (D3). k = 1 and k = 8 default to n = 5 seeds (n = 4 if G0 capacity binds), set from G0 capacity, not from P1 variance. k = 2 and k = 4 stay at 3. Power table uses exact noncentral t. New cut order.
4. KL (D4). Forward KL on math prompts (primary H2) and IF prompts (secondary) at every 16-update eval, with a G0 timing gate on IF-prompt KL and a pre-registered head-to-head rule.
5. LR (D5). Stage-2 LR 1e-5, identical across k. A P1 collapse or stall changes the single shared LR and reruns P1; after I1 launch the LR is frozen.
6. No-forgetting outcome (D6): keep the stage pair; RM-RL is an unused contingency. Clipping (D7): symmetric 0.2, upper and lower clip fractions logged. Wording (D8): "TRL buffer mapping with a custom colocated vLLM rollout and truncated IS (C = 3)"; throughput out of the abstract. Math filter (D9): base-model filter kept; pi_1 zero-variance-group fraction logged.
7. Toy ablations (D10) run in a separate CPU Codex session, not gated behind G0. k = 32 uses STEPS = 160. The LR/k arm must pass a matched-gain check.
8. Budget re-estimated against the 286 A100-hour balance; b_S2 preferred in {8, 16}.
9. Codex cross-review decisions (these win over the Google review where they conflict):
   - P1 gain grid: primary grid fixed after P1 from G_P1, before I1; the v2.1 minimum-of-maxima grid is a labeled sensitivity only (§4.1).
   - P2 sign: D_s = retention(k = 8) - retention(k = 1); positive favors k = 8 (§4.2).
   - P3 margin: conservative 95% CI rule; bounded effect only if the CI lies strictly inside (-3, +3); direction reported separately; replaces the Google classification labels (§4.2).
   - P4 seeds: n = 5 endpoint pairs frozen before I1 (4 only if G0 timing/concurrency misses 12/18); no outcome-driven change; P1 never resizes n (§4.5, §7).
   - P5 trend: per-seed slope on seeds 1-3 (df = 2) is the exploratory trend; seed-fixed-effects OLS is a sensitivity (§4.2).
   - P6 H2: balanced 3x4 core (seeds 1-3) only, fixed grid, "predict" not "explain" (§4.3).
   - P7 reference: pi_1 is the reloaded merged model ID, asserted in every run (§2.2, §5.2).
   - M6 operational definitions of collapse, clip fraction and throughput (§3); M7 exact run matrix (§5.1).

## 1. Research question

Nemotron-Cascade (NeurIPS 2026 Best Paper) trains one policy through domain stages with GRPO, strictly on-policy: one optimizer step per generation batch, so the importance ratio is 1 and clipping is inert. Off-policy and async RL systems let several optimizer steps consume one generation batch. ScaleRL (2510.13786) found PPO-off-policy-k and PipelineRL-k with k up to 8 cost nothing on the trained domain. mu-GRPO (2605.17570) studies reusing completions several times. RL's Razor (2509.04259) found forward KL predicts forgetting, for on-policy RL only. Retaining by Doing (2510.18874) shows approximately on-policy data keeps much of RL's retention benefit, without a staleness sweep. RL Forgets! (2607.04364) shows multi-stage RL forgets and current-task KL penalties mismatch the goal. Staleness papers (2510.01161, 2609.36830, 2607.01083, 2606.22570, AReaL) study stability and trained-task cost, not retention. In the studies reviewed (16 papers), we found no controlled sweep of disjoint rollout refresh intervals measuring retention of an earlier RL-trained skill at matched new-task gain.

**Q.** In a two-stage cascade (stage 1: instruction following, stage 2: math), how does policy staleness k change forgetting of the stage-1 skill at matched stage-2 gain? Does forward KL from the stage-1 policy predict that forgetting across k?

**Quality bar [v2.3 amendment].** The target is a result publishable at a top venue. Completeness of the 20 I1 runs, the full eval panel, logs and reproducibility take priority over saving compute.

**Prior evidence (not results of this study).**
- CPU toy (toy-model f6e87cb; 11k-param GRU, 48 paired seeds per arm, PPO-off-policy-k, clip 0.2): the H1 direction reversed. At matched stage-2 gain, k = 8 retained +0.63 pp more stage-1 skill than k = 1 (95% CI +0.47 to +0.80); k = 2 +0.34, k = 4 +0.60. Clip fraction at k = 8: 0.95%. Prior-task KL R² = 0.36 < 0.60.
- Literature: trained-task staleness cost is small (AReaL <= 2 pts at staleness 1-2; 2606.22570 about 2.7 pts from 2 to 16 updates). GRPO at k = 1 forgets about 0.5-0.9% (Retaining by Doing). Cascade 8B IFEval went 90.4 -> 92.1 after Math-RL.
- Expected k = 1 vs k = 8 gap: 0-2 IFEval points. A null is the most likely outcome.

**Hypotheses.**
- **H1 (two-sided estimate):** D_s = retention(k = 8, s) - retention(k = 1, s) at matched math gain, in pp; positive favors k = 8. Report the 95% paired-t CI; direction and magnitude are judged separately against the ±3-point margin (§4.2). Exploratory: trend over log2(k) (§4.2).
- **H2:** on the balanced 4x5 core (all 20 I1 runs; v2.2: 3x4) **[v2.3 amendment]**, run-level matched loss L̄ is predicted by forward KL(pi_1 || pi) on math prompts; adding log2(k) does not reduce leave-one-k-out RMSE by more than 10%. Secondary: the same check with forward KL on IF prompts, and a pre-registered head-to-head (§4.3).
- **H0** (reportable): no material k effect at matched gain. Then strict on-policy buys no retention at this scale and only costs throughput.

## 2. Fixed setup

### 2.1 What the comparison identifies

I1 changes the interval between policy refreshes on one GPU. It does not reproduce streaming PipelineRL. It does not prove that reuse saves compute. Call the k mapping "TRL buffer mapping with a custom colocated vLLM rollout and truncated IS (C = 3)", not "exact TRL mapping". Document the provenance of C = 3 (published default or pinned project choice).

At fixed optimizer batch b prompts, 8 completions per prompt and N updates, each arm consumes 8bN generated completions. Generate kb groups. Process k disjoint sets of b groups, one update each. Samples need not be identical across policies. Keep group IDs intact: each group of 8 responses stays inside one optimizer update, with no per-response shuffle across groups. Use identical ordered prompt streams per seed, cycling deterministic shuffled epochs if needed. **[v2.3 amendment]** No cycling: each run draws its prompts without replacement from the 1,922-prompt pool (§2.2 Data). Distinguish new sample IDs from repeated prompt text. Log actual tokens, wall time, active groups, truncation and KL.

### 2.2 Decisions

| Choice | Decision |
|---|---|
| Model | Qwen3-1.7B non-thinking; fallback Qwen2.5-1.5B-Instruct |
| Update form | LoRA rank 64. Full-parameter is out of scope on 40 GB with colocated vLLM |
| Framework | TRL GRPOTrainer (0.18.1, subclassed), vLLM colocate with sleep mode, micro-batch 2-4, chunked/Liger log-probs; verl fallback |
| k (primary) | PPO-off-policy-k: `num_iterations = 1`, `steps_per_generation = k * gradient_accumulation_steps`; k in {1, 2, 4, 8}. k = 1 parity: `steps_per_generation == gradient_accumulation_steps` |
| Repetition control R (optional) | k = 1 generation batch size, 8 iterations per batch, 18 fresh batches, 144 updates, seeds 1 and 2. One eighth the new completions of I1, all optimizer work kept. Compare with I1 endpoints at the same steps; any difference is a joint effect of repetition and reduced fresh coverage. If R is cut, make no claim about repeated-example reuse. Resolve in the mu-GRPO full read whether mu-GRPO studies disjoint staleness or sample repetition, so R is not misattributed |
| Loss | `loss_type="dapo"` (token normalization per optimizer update), group reward scaling (`scale_rewards=True`), beta 0 except I2, PPO clip eps 0.2 symmetric for all k (no clip-higher) |
| LR | S1: 1e-5. Stage 2: 1e-5, identical across k; linear warmup over 10 updates then constant, independent of the final stop. Shared-LR rule at P1 in §5. Never tune LR per arm |
| Sampling | temperature 1.0, top_p 1.0, top_k -1, repetition_penalty 1.0; truncated IS correction (C = 3); log vLLM-vs-trainer log-prob gap at k = 1 as the noise floor |
| Stage boundary | Merge S1 LoRA into a standalone model; save and reload. **pi_1 (= pi_stage1) is defined by the reloaded merged model ID.** Use that ID for the S1 gate, step-zero scores, every stage-2 start, the reference model and both KL banks; assert it in every run (a missing stage-2 model argument must fail, never fall back to Qwen). Record premerge-to-reload drift. Stage 2 trains a fresh LoRA. One pi_1 shared by all arms; inference is conditional on it. Reference test in §5 G0 |
| S1 run | k = 1, 96 updates, seed 100, r64, 8 completions per prompt, 2,048 new tokens. Predeclare the single merged endpoint; no checkpoint selection on test scores. Confirm time and stability on diagnostics before locking these provisional values. **[v2.3 amendment]** Attempt 76343 FAILED; pi_1 comes only from the valid replacement S1 (§5.2) |
| Batch b | Chosen at G0 as the largest of {8, 16, 32} that meets both k endpoints on one A100 with 10% VRAM headroom, passes the group trace and fits the projected total budget. Prefer b_S2 in {8, 16}; take 32 only if measured s/step keeps the §6 total inside the balance. None passes: redesign. Freeze realized b before S1. **[v2.3 amendment]** b_S2 = 8, frozen. This deviates from the "largest feasible b" rule. Reasons: pool capacity (b = 16 needs 2,304 prompts > 1,922) and the 12/18 I1 wall-clock target |
| Updates | P1: 48. I1, I2, R: 144. Checkpoint every 8 updates at complete wave boundaries, no partial waves. Evaluate at 0 and every 16 updates through the endpoint. **[v2.3 amendment, 2026-12-13]** Checkpoints serve verification and evaluation only; formal runs never resume from them (§5.2 continuous-run rule) |
| Seeds | **[v2.3 amendment]** P1: 101, 102 (feasibility only). I1: fresh paired seeds 1-5 for every k in {1, 2, 4, 8} (20 runs), frozen before I1. No n = 4 fallback. No outcome-driven extension. I2 and R: seeds 1, 2. (v2.2 text: k = 1 and k = 8 seeds 1-5, or 1-4 if G0 timing/concurrency binds; k = 2 and k = 4 seeds 1-3) |
| Data | IF: AllenAI RLVR-IFeval with IFEvalG verifier. Math: MATH train with math-verify. Before training and filtering, reserve 200 validation and 256 KL prompts per domain; do not qualify them by outcome. Base-model filter on MATH train only: pass rate in (0, 1) on 4 samples; report counts passing 1, 2, 3 of 4; require >= 3,000 eligible. Exact and near-duplicate dedup against IFEval (541), IFBench (300), MATH-500 (500); record IDs, rule, exclusions and counts. Log the pi_1 zero-variance-group fraction from `active_groups` at no extra cost.<br>**[v2.3 amendment] Outcome.** Filter job 76348 covered 6,947 prompts and 27,788 verdicts. Hit counts 0/1/2/3/4 of 4: 1,214 / 552 / 566 / 804 / 3,811. Eligible: 1,922 (27.67%). The pre-registered >= 3,000 gate FAILED. Engineering verified hashes, held-out disjointness and the ledger.<br>**Owner decision.** Proceed with the 1,922 eligible prompts. b_S2 = 8 (frozen). Each 144-update run draws 1,152 prompts without replacement. All four k arms within a seed get the identical ordered prompt stream. P1 uses the same rule. No unfiltered prompts, no re-filtering, no pool expansion.<br>**Post-hoc margin.** Any margin statement (for example 1,922 / 1,152 = 1.67, or ">= 1.25 x b_S2 x 144") was proposed after the count was seen. It only documents that sampling without replacement holds. It does NOT replace the pre-registered gate.<br>**Report disclosures.** The gate failure; the G0 b-rule deviation (Batch b row); cross-seed prompt overlap (expected pairwise about 1,152² / 1,922 ≈ 690 prompts, about 60%); the per-run zero-variance-group fraction under pi_1 from `active_groups` |
| Stage order | IF-RL then Math-RL (Cascade order) |

## 3. Metrics and evaluation

- **IFEval scorer, keys 1122 and 1129 [v2.3 amendment, owner decision 2026-12-13; item 6 e432; Google review review-plan-rl c3f431e].** In the pinned Google checker (4f8b1d34), keys 1122 (`#`) and 1129 (`!`) replace the punctuation with a random letter at each scoring. The original letters and random state were not saved and cannot be restored. Decision record: `history/ifeval-letters-twin-decision.md`.
  - **One frozen checker.** Keep the Google checker files unchanged. The letter for keys 1122 and 1129 is set by a pre-registered, result-independent fixed random input. Write that input into the scoring config and hash it.
  - **Rescore all models on their original responses** with this config: B0, base 76450, S1/pi_1 and all later Qwen runs. The two 76564 checkpoint-16 twins (Full-1, Full-2) go through the same scorer version as diagnostics, isolated from formal results (non-formal eval path, separate output). Keep the original exports and first verdicts unchanged.
  - **Diagnostics.** (a) All 26 x 26 letter combinations, with each key sharing one letter across models; recompute paired differences and gate flips for every combination. (b) A literal-punctuation diagnostic (count `#` and `!` literally). Both are disclosed; neither replaces the fixed-input score.
  - **Never:** resample outputs, drop prompts, or select among scores.
  - **Seed formula and draws [2026-12-13; e432 rule, e440 owner approval, e443; Google review review-plan-rl 463aad7].** Input per key = the full lowercase Google commit hash `4f8b1d34ffe4f6440b4ed5a14af16b22699e8546`, one ASCII `|`, then the decimal key (45 ASCII bytes, no newline). Seed = the 32 SHA-256 digest bytes of that input read as an unsigned big-endian integer. With a fresh, isolated Python random state per key seeded this way, take the first `choice` from `list(string.ascii_letters)`, then `lower()`. Draws: key 1122 (prompt 20, instruction 2) = `t`; key 1129 (prompt 23, instruction 1) = `V`, lowercased to `v`. Input digests: 1122 a79b6f3121155483a6e5ffde4d84352990a0d75856f252ee6faa407982e016ae; 1129 3312a0b697ae7bc6a3d075b010769d93dfb1167688416ca56ba382a7f642d65f. Each letter is shared across all models, stages, seeds, repeated samples and shards. The 26 x 26 = 676 combinations are confirmed as the diagnostic set (463aad7).
  - **Sealed digests.** Rule document `ifeval-letters-pending.md` (e432): SHA-256 e4ca5ed25d2b69d2568be3a3746f48d328ceab14fd76da7a7a5131df583f8af8. Draw record `ifeval-e440-draws.json`: SHA-256 ee72239b9c2178ec7df32f87d6d1d5e1bf1100d3609addceb4d5842f1ec58686. Both files are sealed on the research side (research notes, outside engineering and outside this repo). Local recomputation on CPython 3.11.9 and 3.14.3 agrees.
  - **Still open (engineering measurements; not passed).** Verify the production scoring runtime, the frozen checker bytes and both draws on site before formal rescoring; write the scoring-config hash into the eval contract; the rescoring of base 76450 and all other records.
  - **Bounds.** One prompt = 1/541 = 0.185 pp. At most 0.370 pp per model (two keys). At most 0.739 pp on a two-model difference. Sharing the letter across models removes independent-draw variance. It does not guarantee no bias and no gate flip at a boundary.
- **Gain** = current minus pi_1 MATH-500 accuracy (greedy). **Loss** = pi_1 minus current IFEval strict prompt accuracy (official checker). **Retention** = -Loss. All in percentage points (fractions x 100).
- Every 16 updates: MATH-500, IFEval, forward KL on math prompts, forward KL on IF prompts (IF-prompt cadence subject to the G0 timing gate below).
- Endpoints and matched-gain checkpoints: full panel (IFEval, IFBench, MATH-500, GSM8K, MMLU-Redux subset; mean and worst drop). IFBench and GSM8K are secondary confirmation, read only after decisions are locked. Treat pilot public benchmarks as development-exposed. Never tune hyperparameters on test examples.
- **KL estimator:** sample M = 4 responses per prompt from pi_1 (reloaded merged ID) at T = 1.0, top_p 1.0, once, on the 256 held-out KL prompts of each domain; cache them. For each checkpoint, exact per-token forward KL sum_t sum_v pi_1 log(pi_1 / pi) by chunked full-vocab softmax (prefill only). Record the KL sum and active token count; H2 uses their ratio.
- **IF-prompt KL timing gate:** at G0/S1, time the IF-KL bank build and one checkpoint pass. If full-cadence IF KL exceeds about 8 A100-h across I1, or breaches the 12/18 wall-clock budget, restrict it to updates {0, 48, 96, 144} plus matched-gain checkpoints. **[v2.3 amendment]** The 8 A100-h cap is removed (it only saved compute). Restrict IF KL only if full cadence breaches the 12/18 wall-clock target. Math-prompt KL keeps the full 16-update cadence.
- **Systems (M6):** generation throughput = sum of fresh generated tokens / sum of generate() seconds (timer excludes wake, weight sync and sleep), reported separately from end-to-end tokens/s, wall time and A100-hours. State the timing boundaries. Report actual per-arm costs. Throughput is a measured column only, not an abstract claim (single GPU, no generation/training overlap).
- **Health:** entropy, response length, reward, IS-ratio mean and capped fraction.
- **Clip fraction (M6):** token-weighted active clip fraction, counting only advantage-sensitive clipping (ratio > 1.2 with A > 0, or ratio < 0.8 with A < 0), reported by side and by lag; plus the token-weighted IS cap fraction (w = 3) by lag. This differs from the toy's count of all ratios outside the window; do not project the toy's 0.95% onto I1.
- **Collapse (math RL, M6):** computed downstream from logs. r_t = reward_sum_t / reward_count_t, the raw binary math reward per update before normalization, including R reuses. m_t = trailing 8-update mean, starting at the first full window (t = 8). Count consecutive updates with m_j strictly below half the previous positive peak max(m_8, ..., m_{j-1}); the count resets on recovery; the peak never resets. Collapse at the first update where the count reaches 20 (first eligible j is 9). An all-zero run fails the gain check but is not a collapse. Crash without recovery, nonfinite state or missing required data is a separate failure. Deduplicate exact resumed steps; reject conflicting duplicates. Report failure, collapse and insufficient gain separately. R repeats count at their actual updates.

## 4. Analysis contract

### 4.1 Matched gain

Keep raw checkpoint trajectories, including failures, and step zero.

**Primary grid (fixed before I1, chosen without I1 outcomes).** G_P1 = the smallest mean MATH-500 gain at update 48 across the P1 arms (mean over seeds 101-102), rounded down to 0.1 pp. Freeze G_P1 in this file after P1 and before I1 launch. Levels: 20, 40, 60, 80 and 100% of G_P1. Every designated I1 run (§5.1 matrix) must complete without collapse and reach all five levels. Otherwise the matched analysis is unavailable: tabulate failures, gains and times by arm, and report the update-144 fixed-step comparison with denominators. A reduced design must be declared before outcomes. Matching compares retention at comparable observed progress, possibly after different step counts.

**Sensitivity only (labeled).** The v2.1 grid: 0 to G* = the smallest observed maximum gain over complete I1 runs, width >= 3, five levels at 20-100% of G*; intervals and CV on it are descriptive.

**Crossings (both grids).** At each level use the first chronological upward crossing, interpolating loss and KL with the same weight. Report bracketing steps and values. Never sort by gain, extrapolate, or call an interpolation a saved checkpoint. For qualitative outputs use the nearer bracketing checkpoint, earlier on ties. Label any complete-case subset exploratory.

### 4.2 H1

- **Sign (P2).** Per seed s: D_s = retention(k = 8, s) - retention(k = 1, s) = L̄(1, s) - L̄(8, s), where L̄ is the mean matched loss over the five levels. Positive favors k = 8. Use this convention in every table, figure and text. H2 keeps L̄ as its response.
- Report every D_s, the mean, the SD, the two-sided 95% paired-t CI (df = n - 1) and the exact two-sided p-value. n = 5 endpoint pairs (frozen, §2.2).
- Seed-level inference uses paired t only. No seed-level bootstrap (percentile coverage at n = 3/4/5 is 74.4/80.9/84.0%). No seed sign-flip test (minimum p = 0.25 at n = 3).
- **Margin rule (P3, conservative), CI = [lo, hi]:** report two separate readings.
  - Direction: `favors k = 8` if lo > 0; `favors k = 1` if hi < 0; otherwise undetermined.
  - Magnitude: `bounded` (|effect| < 3 pp established) only if -3 < lo and hi < 3; `beyond 3` only if the whole CI lies beyond a margin (lo > 3 or hi < -3); otherwise unresolved. A point estimate beyond 3 does not establish magnitude beyond 3.
  - Failing to reject zero establishes no bound. No IFEval loss at k = 1 establishes no bound.
  - The 95% CI strictly inside (-3, +3) is chosen over 90%-CI TOST; it is equivalence at alpha 0.025 per tail.
- **Margin justification (stated before data):** ±3 pp is about the Cascade 8B Math-RL IFEval change (+1.7 pp) plus the published stage-to-stage IFEval swings.
- Prompt uncertainty, conditional on realized trajectories and the single pi_1: hold MATH-derived matching weights fixed, resample the 541 common IFEval prompt IDs synchronously within seed (10,000 replicates, seed 20261211, percentile 95% interval). Report it separately. Never replicate seeds from prompts or time steps.
- Sensitivity: gain matching at the final step; first vs last upward crossing.
- **Trend (P5, exploratory only; [v2.3 amendment] seeds 1-5).** For each of seeds 1-5 (common to all four arms), with R_k = matched retention: slope = (-3 R_1 - R_2 + R_4 + 3 R_8) / 10 pp per doubling of k. Report all five slopes and their mean with a two-sided 95% t interval (df = 4, SE = SD of slopes / sqrt(5)). Sensitivity: seed-fixed-effects OLS L_{k,s} = alpha_s + beta log2(k) + e_{k,s} over all 20 runs (residual df = 14). (v2.2 text: seeds 1-3, df = 2; OLS over 16 runs, df = 10.) Linearity check: k = 4 vs k = 8 (the toy plateaued there). A linear contrast does not test monotonicity. If k = 2 is cut, omit the trend. The trend never replaces the endpoint contrast.
- Do not pre-label the outcome as "tight" or "CI-bounded"; report the observed CI.

### 4.3 H2

- **Data (P6; [v2.3 amendment]):** the balanced 4x5 core (k in {1, 2, 4, 8} x seeds 1-5, all 20 I1 runs, 20 rows), on the fixed P1 grid. Use "predict", not "explain". (v2.2 text: balanced 3x4 core, seeds 1-3, 12 rows; seeds 4-5 excluded.)
- One row per core run. y = the five-level mean loss L̄. x = mean forward KL at the same levels (KL sum / active tokens), on cached S1 samples with full-vocab conditionals.
- Primary x = math-prompt KL. Secondary x = IF-prompt KL. Run the same `h2()` suite on each: OLS with intercept for x alone and for x + log2(k), against a training-fold mean predictor; pool squared errors over the four leave-one-k-out folds before taking roots; in-sample R²; leave-one-run-out RMSE; relative reduction from log2(k); `outside_kl` extrapolation counts.
- Intercept models, training-fold means and fits only; improvement = 100 (1 - RMSE_aug / RMSE_KL).
- Descriptive criteria for H2 on a predictor: R² >= 0.60 for x alone, held-out RMSE below the mean predictor, and at most 10% relative reduction from adding log2(k). The 10% cutoff cannot establish absence of a k effect. If KL-only error is 0, compare absolute errors and report the ratio as undefined. Undefined variance, deficient rank or missing arms make H2 inconclusive.
- Head-to-head: a predictor is superior only if it has strictly lower leave-one-k-out RMSE and also beats the training-fold mean. If neither beats the mean or reaches R² >= 0.60, report both as predictive failures; pick no winner. Compare both predictors on identical rows and folds.
- Report fold errors, slope sign, test points outside the training KL range and unavoidable log2(k) extrapolation at the endpoint folds. Where arms lack KL overlap (`outside_kl > 0` across whole arms), withhold any "one curve at fixed KL" interpretation. If k = 2 is cut, omit the four-fold verdict.
- This is a small descriptive predictive check. It cannot show that KL is a causal mediator.

### 4.4 I2

Pairs seeds 1 and 2 with I1 k = 8. beta 0.05 vs 0, fresh stage-2 adapter, frozen pi_1 (reloaded merged ID), group reward scaling, `use_bias_correction_kl=True` or a tested equivalent. Report per-seed paired differences. This current-task reverse-KL penalty differs from the forward-KL predictor. Report fixed-step math and IF changes even if matched gain fails.

### 4.5 Power (exact noncentral t, two-sided alpha 0.05, 80% power)

| n pairs | df | t_0.975 | ncp | MDE / s_diff | MDE / sigma_arm (rho = 0) | Max s_diff to detect 2.0 pts |
|---:|---:|---:|---:|---:|---:|---:|
| 2 (P1) | 1 | 12.706 | 10.356 | 7.323 | 10.356 | 0.27 |
| 3 | 2 | 4.303 | 5.653 | 3.264 | 4.616 | 0.61 |
| 4 | 3 | 3.182 | 4.256 | 2.128 | 3.009 | 0.94 |
| 5 | 4 | 2.776 | 3.761 | 1.682 | 2.379 | 1.19 |
| 6 | 5 | 2.571 | 3.514 | 1.435 | 2.029 | 1.39 |
| 9 | 8 | 2.306 | 3.201 | 1.067 | 1.509 | 1.87 |

- At s_diff = 1.0-1.5 pts, n = 3 detects only 3.26-4.90 pts (4.62-6.92 if rho = 0 with sigma_arm = 1.0-1.5). This replaces the amendment's 2.3-3.4 estimate, which used normal quantiles and an unpaired sqrt(2).
- At n = 5, 2.0 pts is detectable only if s_diff <= 1.19.
- **Achieved power to disclose (P4; n = 5 frozen):** power to detect 2 pp is 90.9% at sigma_D = 1.0 and 61.4% at sigma_D = 1.5 (n = 4: 75.5% / 44.9%; n = 3: 47.1% / 26.8%). sigma_D² = sigma_8² + sigma_1² - 2 r sigma_8 sigma_1; a per-arm SD alone cannot supply it.
- Equivalence power under a true null, P(CI_95 within [-3, +3]):

| n (df) | s_diff = 1.0 | s_diff = 1.5 | s_diff = 2.0 |
|---|---:|---:|---:|
| 3 (2) | 64.2% | 32.4% | 17.2% |
| 4 (3) | 93.9% | 60.4% | 32.1% |
| 5 (4) | 99.5% | 82.8% | 50.8% |

- P1 (n = 2, df = 1) cannot size n: s_hat / sigma ~ sqrt(chi²_1), median 0.674, 25th percentile 0.319 (95% limits for sigma_D 0.446-31.91x the observed SD), and P1 stops at update 48 while matched-gain variance peaks late. P1 is used for feasibility and paired sensitivity scenarios only.

## 5. Experiments and gates

### 5.1 Experiments

| ID | What | Runs |
|---|---|---|
| B0 | Released Nemotron-Cascade 8B SFT / RLHF / IFRL / MathRL, non-thinking. Primary: strict prompt accuracy avg@8; greedy on 541 prompts is a diagnostic. Reference 70.8 / 50.1 / 90.4 / 92.1; report absolute and paired per-prompt deviations, flag > 2 pts. Protocol below | inference |
| S1 | Stage 1 IF-RL, k = 1, 96 updates, seed 100; merged and reloaded as pi_1 | 1 |
| P1 | From pi_1: endpoints k = 1 and k = 8, seeds 101-102, 48 updates | 4 |
| I1 | **[v2.3 amendment]** From pi_1: k in {1, 2, 4, 8} x seeds 1-5; 144 updates; b_S2 = 8; 1,152 prompts per run without replacement (v2.2: 16 runs, 14 under the G0 rule) | 20 |
| I2 | From pi_1: k = 8, beta 0.05, seeds 1-2, 144 updates (beta 0 pair from I1) | 2 |
| R | Optional, from pi_1: k = 1 batch, 8 reuses per batch, 144 updates, seeds 1-2, unless cut (§2.2) | 2 |
| E | Evaluations at the §3 cadence | - |
| Toy | D10 ablations, separate CPU Codex session (§5.3) | CPU |

B0 protocol: pin the NVIDIA evaluation `inference.py` and `run.sh` at revision 276a779. Raw IFEval prompts as single user messages, no system message; checkpoint tokenizer, `add_generation_prompt=True`, `enable_thinking=False`; verify rendered prefix and special tokens. T 0.6, top_p 0.95, top-k off, no custom stop strings, native EOS, 32,768 context including prompt. Mirror NVIDIA end-marker and closing-think handling; save raw outputs. Identical settings for all stages; 8 sample passes with seeds 1101-1108, averaged per prompt. Do not switch configs to reduce disagreement. Record stage revisions and tokenizer hashes. Report as an approximate protocol replication. Time a 32-prompt subset first (ascending SHA-256 of the UTF-8 decimal prompt key); do not reuse timing samples. A greedy-only result is partial. B0 k3 KL is out of the main budget (separately approved forensics only).

Run matrix (M7): b, memory headroom, the S1 gate, P1 stability, the runs themselves, author checks and reproduction are **planned until verified**; LEDGER entries record each verification. The fixed LR and the no-automatic-switch rule for a null result hold. Cite this dated frozen protocol and list deviations in the report.

Failure analysis: lost IFEval instruction types; length and entropy shifts; collapsed runs; paired qualitative examples (same prompt, pi_1 vs k = 1 vs k = 8).

### 5.2 Gates

- **G0 (open):** on one A100 40GB:
  - fit with 10% VRAM headroom; peak memory through sleep/wake; s/update at k = 1 and k = 8; b frozen per §2.2;
  - rewards correct on 50 hand-checked samples per verifier, plus an audit of invalid and incorrect responses;
  - MATH filter >= 3,000 eligible (a filter pilot may estimate cost but cannot certify this); held-out prompts reserved; dedup done; **[v2.3 amendment] FAILED:** 1,922 eligible (job 76348). The owner proceeds with the 1,922 prompts under the §2.2 Data rule; the post-hoc margin does not replace this gate;
  - DAPO invariance: identical fixed unequal-length first minibatch with frozen old log-probs, other seven minibatches varied; first loss and gradient match the k = 1 computation and a direct token-weighted reference within the measured repeatability floor; include a nonzero-gradient case. Test rollout-engine IS ratios and behavior-to-current ratios at lag 0 and lag 7;
  - two complete waves traced on realized traces: group integrity, sample identities, restart with no duplicate or lost updates; **G0 wave trace under candidate A [research-lead decision, 2026-12-13; follows the owner-approved candidate A and aae0c99 §5.2 item 3].** The trace runs on k = 8 within one continuous run. It keeps group integrity, sample identities, and no duplicate or lost updates across wave boundaries. The restart part is dropped: formal runs never resume, so a resume test would be a circular gate. It is replaced by a negative check: the stage-2 trainer and cascade-analysis reject any formal run whose events contain a resume or more than one launch after .batch start. Only a Slurm REQUEUED before .batch start is allowed. Test this check once with a synthetic event log;
  - S1 reference: merged, saved, reloaded; record the reloaded model ID as pi_1 and assert it in every later run. 8 fixed teacher-forced examples, identical masks/backend/dtype/batching, dropout off. Compare the reloaded reference with fresh disabled-adapter paths at init and after a nonzero update. Require unchanged reference weights and max abs token log-prob error <= max(0.001, 3x the largest repeat difference on the identical frozen path); investigate if noise alone exceeds 0.001. Report pre-merge vs reloaded drift separately;
  - IF-KL timing (§3), B0 avg@8 VRAM and runtime, sacct balance, provisioning retries, available slots. No S1 launch until capacity, data yield and total budget reconcile.
- **S1 gate:** pi_1 (the reloaded merged ID) gains >= 5 strict IFEval points over the original Qwen/Qwen3-1.7B snapshot. **[v2.3 amendment, 2026-12-13]** On the same 541 prompts under the same scorer version (§3, letters t/v): a net gain of at least 28 prompts (28/541 = 5.176 pp; 27/541 = 4.991 pp fails).
- **S1 failure record and replacement rule [v2.3 amendment, 2026-12-12].** Sources: item 6 comment e362; rule pre-fixed at e0-rl-stack 4a35b35 (`docs/g0/production.md`) before any diagnostic score; Google review at review-plan-rl 6a5899b (`docs/reviews/s1-e362-replacement-review.md`). Decision record: `history/s1-76343-decision.md`.
  - **Failure record (keep; never delete).** S1 job 76343 wrote step 96 on 2026-12-12 at 23:06:42 ET. It then raised raw_delete and SIGABRT while freeing CUDA memory at process exit. OOD shows FAILED / NonZeroExitCode. The program's own complete marker does not change that. All 96 steps had finite values; active groups 191/768; reward sum 3,440. Status: FAILED. Not merged. Not scored for acceptance. The ledger keeps 76343 and every later failed attempt.
  - **Diagnostic only.** Failed artifacts and the original first-eight-step 49/50 blind review are diagnostic only. They never become a formal model. They are never used for model selection, rerun selection or tuning. No score, high or low, promotes them. They never enter a formal eval, KL bank, P1, stage-2 run or acceptance statistic. Formal consumers must reject failed-run artifacts (6a5899b §3).
  - **Valid replacement S1.** The FIRST attempt that trains from the repaired, original pinned base model with the same S1 configuration (§2.2 S1 run), from scratch and fully (96 updates). Its process, its Slurm job and its .batch step must all exit normally. The application complete marker alone is not proof of exit. Keep that first valid run; do not rerun a valid S1 to seek a better score. Before launch, isolated runs show clean teardown with the same algorithm and precision (4a35b35).
  - **Checks on the replacement.** Re-run the first-eight-step check and a new blind review on the replacement's own samples; the 76343 49/50 review does not carry over. The three-way strict resume check is accepted separately. Twin drift between the two uninterrupted runs means stop and judge: do not proceed, and do not change tolerances.
  - **Original requirements stay.** pi_1 = the reloaded merged model ID of the replacement; strict IFEval +5 gate (if a valid replacement fails +5, pause for diagnosis; do not repeat seed 100 to seek a pass); the reference check; dual-domain KL banks bound to the new pi_1.
  - **Downstream.** P1 stays paused until the replacement S1 passes. The 8B baseline B0 continues.
- **Continuous-run rule, candidate A [v2.3 amendment, 2026-12-13; owner-approved, admission pending].** Sources: proposal `resume-76564-pending.md` (research notes, candidate A); Google review at review-plan-rl aae0c99 (`docs/reviews/resume-76564-triad-audit-review.md`, audited against e0-rl-stack 6b0d017); item 6 e400-e402. Decision record: `history/continuous-run-decision.md`.
  - **Continuous runs only.** Formal training accepts only runs completed continuously from the specified start. No mid-run resume. No splicing. No make-up steps across attempts. Keep the start point, the actual step sequence and the Slurm evidence. A requeue before training starts is allowed.
  - **Technical failure [aligned with e401 record, 2026-12-13; item 6 e404].** Source: `continuous-training-e401.md` (SHA-256 196a0a8d...6316, attached to e404). Scope: stage-2 training not yet launched. S1 keeps its replacement order (e362, e363, §5.2 S1 block).
    - **Pre-registration.** Before any result of a condition is seen, lock stage, k, seed, model source, prompt pool, training definition and eval plan. Before each submission, register the attempt number and a new empty output directory. After allocation, append the job, .batch step and per-GPU process IDs. A requeue under the same job ID before the first .batch start belongs to the same attempt; keep all allocation records.
    - **Scheduler or infrastructure failure** (allocation failure, node failure, reclaim or preemption, hardware failure, job reaching the scheduler time limit): confirm the actual stop from scheduler records and logs; keep the end state, resources used and the last complete step. Find the cause; fix time-limit or resource problems. If the run definition needs no change, rerun the whole run from its start under the original conditions in a new directory.
    - **Runtime or engineering error with evidence** (abnormal process exit, GPU memory allocation failure, file-system interruption, process cleanup failure after the save): preserve the failure evidence, then locate and fix it. Allow only fixes that do not change the experiment definition. Record the code version, the diff and a targeted verification. An abnormal exit never becomes valid, even if the last checkpoint exists.
    - **Never technical failures:** low scores, insufficient gain, zero-variance groups, numerical divergence and algorithmic collapse under the predefined rule. Record them as results, failures or stops. They are never a reason to resample, change seed or retrain. If the process exits on purpose for these conditions, the exit code alone is not a technical failure.
    - **Unknown cause** (contradictory sources, missing end state, overlapping jobs for one condition, engineering error not separable from algorithmic collapse): check the raw records first and keep the status pending. Do not presume success. Do not rerun as a technical failure. Any change to precision, training algorithm, data or eval definition goes through the research change process.
    - **Independent eval failure after valid training:** keep the training. Redo only the missing eval content under the original protocol, without duplicates. Never retrain because of eval results.
    - **Before every resubmission:** check the original attempt's end state, resource release, in-flight jobs, reusable results and the actual course balance. Classify the failure from raw evidence before choosing the next attempt; never infer the class from results. For two GPUs in one job, record each GPU's process plus the shared parent job and .batch end state. Stop blind retries and report on grouped timeouts, repeated failures of one kind, or any need to change research conditions.
    - **Selection.** Take the first result that meets the execution rules, in pre-registered order. Keep every technical-failure record. Never replace an algorithmic outcome because it is unfavorable.
    - **Disclosure.** By stage, k and seed: submissions, pre-start requeues, technical failures with causes, whole reruns and final inclusion status. Report cross-arm asymmetric missingness separately and handle incomplete pairs per plan. Conversion, statistics and figures keep evidence traceable to the attempt.
  - **Resume evidence (76564; keep this record).** All three runs exited normally. Resolved 2026-12-13: sacct confirms 76564, 76564.batch and 76564.extern COMPLETED 0:0, 04:25:31-05:21:27 UTC, 3,356 s each (parent counted once; e0-rl-stack 6b0d017 `docs/plan/LEDGER.md` line 147). The three child processes each returned 0. Strict trajectory reproduction still FAILED. After resume, the 10 pre-sampling state items matched. Strict trajectory reproduction FAILED. Saved-state strict equality stays a hard gate. The two uninterrupted runs already diverged (step-4 grad norm 0.3127823770046234 vs 0.3127928674221039; step-5 reward sum 38 vs 39). No numerical tolerance is set from this pair. No statistical equivalence is claimed.
  - **Status.** Candidate A is approved. Engineering investigation and final admission are NOT finished. The review lists open blocks (aae0c99 §5.1): a fixed-microbatch gradient determinism check, removal of the stage-2 resume path in code and analysis, completion of the replacement S1, and this written amendment. The G0 restart check is decided (2026-12-13, research lead): continuous k = 8 wave trace plus a negative resume/relaunch check (§5.2 G0). The 76564 clean exits are confirmed from sacct (resolved).
  - **Twin evaluation [owner decision, 2026-12-13; replaces the e402 pending note].** The owner approved evaluating 76564 Full-1 vs Full-2 at step 96 (e401). Both runs ended at step 16; only steps 8 and 16 were saved, so step 96 cannot be evaluated. Decision: evaluate the existing step-16 checkpoints of Full-1 and Full-2 instead. Both checkpoint-16 twins are scored with the same frozen scorer version as the formal records (§3, letters t/v), through the non-formal diagnostic path, isolated from formal results. Report early divergence only; do not infer endpoint noise. Diagnostic only: never used in formal comparison, model selection or tuning. No new or continued training. Decision record: `history/ifeval-letters-twin-decision.md`.
  - P1 stays paused.
- **G1 (P1, update 48):** advance to I1 when both arms have mean MATH-500 gain >= 3 over S1 across seeds 101-102, all four runs complete without collapse, and the budget permits. IF loss is descriptive only; a small loss does not cancel the study. Report the k = 8 minus k = 1 loss gap and paired prompt uncertainty as feasibility data, not hypothesis tests.
  - If k = 8 collapses, or either arm gains < 3: pause before I1, change the single shared stage-2 LR for all arms (for example 5e-6 on a k = 8 collapse; 2e-5 only if both arms stall below +3 with healthy entropy and ratios) and rerun P1.
  - After the shared LR passes P1 and I1 launches, freeze it for all I1 and I2 runs. A collapse inside I1 is a finding under the §3 rule; report it with fixed-step and incomplete views and note the S·eta coupling (2607.01083).
  - On passing G1: compute G_P1 (§4.1), round down to 0.1 pp, and freeze it in this file before I1 launch.
  - P1 s_diff > 2.5 pts is an alarm to inspect prompt/decoding noise. It never changes n (n = 5 frozen; P4).
  - If math fails to learn: diagnose reward, truncation and learning signal. No automatic fallback.
- **No-forgetting outcome:** if k = 1 shows no IFEval drop, keep the stage pair and report the observed CI of the k effect plus the toy. Do not switch to RM-RL for this reason. RM-RL (Skywork/Skywork-Reward-V2-Qwen3-0.6B on deduplicated HuggingFaceH4/ultrafeedback_binarized train_prefs; 200 validation and 256 KL prompts reserved; matched gain = mean paired frozen reward change on disjoint test_prefs, normalized by the S1 score SD; length and reward-hacking audits; fit check and immutable revisions first) stays an unused contingency, reachable only if P1 fails math learning, and only under a new protocol with separate results.
- **Spec freeze:** this file on main before P1 launch; the D4 eval-logging schema frozen before P1/I1 evals.
- **G2 (I1 complete, target 12/18) and parity gate:** before I1 analysis or G3, `cascade-analysis` matches this spec: fixed G_P1 grid with the v2.1 grid as sensitivity (§4.1); D_s sign and P3 margin readings in `paired_t` (§4.2); records accepting 20 runs (4x5) with n = 5 endpoint pairs; per-seed trend slope on seeds 1-5 plus fixed-effects sensitivity; `h2()` on the 20-run balanced core with math and IF KL (**[v2.3 amendment]**; v2.2: 16 runs, 12-run core); M6 collapse and clip definitions; pi_1 ID assertion.
- **G3 (12/20):** clean-checkout rerun of one main result; report draft complete.
  - **Reproducibility scope [v2.3 amendment, 2026-12-13].** Seeds fix the data stream and the initialization, not the full trajectory. Claims are statistical reproducibility: configs, seeds, prompt order, logs, checkpoints, eval scripts and measured run-to-run variation. They are not bitwise. Re-scoring saved checkpoints and the analysis exports stay exact checks (aae0c99 §5.3).

### 5.3 Toy mechanism ablations (D10)

Separate CPU Codex session, not gated behind G0, S1, P1 or I1; it must not draw engineering time or GPU from the HPC path. On toy-model f6e87cb:
- (a) clipping off (clamp disabled);
- (b) Adam LR scaled 1/k; compare retention only at matched Task-B gain, after confirming max gain >= 3 pp per arm (1/k LR cuts cumulative optimization 8x at k = 8);
- (c) k = 16 at STEPS = 144; k = 32 only in a separate sweep with STEPS = 160 (144 % 32 != 0 trips the assertion);
- (d) a second S1 seed and a second task pair.
Purpose: test whether the reversal comes from clipping-bounded drift, and whether it is robust. Report coverage stays about 1/3-1/2 page.

## 6. Budget (balance 16,364 of 18,000 GPU-minutes, about 272.7 A100-h, 12/13 17:35:48 UTC; v2.3 text: about 286 A100-h, 12/12 07:04 UTC)

**[v2.3 amendment]** The owner authorized using the remaining course compute, quality first. The v2.2 table is in `history/PLAN-v2.2.md` (total about 113-209 A100-h for 16 I1 runs at b_S2 in {8, 16}).

| Item | Est. A100-h |
|---|---:|
| G0 + MATH filter overrun | 5-10 |
| B0 greedy + avg@8 (17,312 completions; 32-prompt timing took 544.78 s at 37,108 MiB) **[v2.3 amendment, 2026-12-13]**: avg@8 runtime still to be measured (77128); greedy run time is not used as an avg@8 observation | 5-15 |
| S1 (96 updates; 68.58 s/update at b = 8) | 2-8 |
| P1 (+ about 6 if the shared LR reruns P1) | 6-12 |
| I1, 20 runs at b_S2 = 8, about 3.5 A100-h/run including evals | about 70 |
| I2, 2 runs including evals | about 7 |
| Dual-domain KL banks + panel brackets beyond per-run evals | 5-10 |
| G3 rerun + provisioning reserve (v2.3 text: 20 A100-h failed-provisioning breaker). **[v2.3 amendment, 2026-12-13]** The 20 A100-h failed-allocation review line is counted separately and is not part of this budget (below) | 10-20 |
| **Total without R** | **about 110-150** |

The total is about 110-150 of about 286 A100-h remaining (v2.3 text, 12/12). **[v2.3 amendment, 2026-12-13]** Current balance: 1,636 of 18,000 GPU-minutes used, 16,364 left (about 272.7 A100-h) at 17:35:48 UTC; TRESRunMins 97 listed separately (reservation, not consumption). R adds about 7-10. Do not assume 8x GPU speedup for R. Toy ablations use CPU only. Wall clock is the tighter limit: I1 + I2 (about 77 GPU-h) inside 12/14-12/18 needs >= 2 concurrent A100 jobs.

**Job time limits [v2.3 amendment, 2026-12-13].**
- "6 h job caps" ("Changes in v2.3" item 3, §11) is a historical record only. e390 (05:07 UTC) checked the course single- and dual-A100 partitions (MaxTime UNLIMITED), the course association and the normal QOS (empty MaxWall). These checks did not show a uniform six-hour limit. Actual requested limits: S1 76595 10 h, 76564 3 h, B0 76368 20 h, missing avg@8 sampling 77128 48 h. This is not proof that jobs cannot be preempted. It does not replace measured wall clock.
- Rule: per job, estimate the wall clock of one complete run with the same method within a stage: measured s/step x steps + evaluation, KL, startup and merge overhead, plus a margin. Arms within a stage use the same method, each from its own measurement. About 1.5x is only a forward-looking starting point. Set the stage upper bound from measurements and the concurrently usable balance.
- Time limits and reservations (TRESRunMins) are not charge commitments; Slurm charges actual elapsed time. Record the requested limit and the actual elapsed time per job.
- In-flight jobs are not changed.

**20 A100-h failed-allocation review line [v2.3 amendment, 2026-12-13].** A review line, not a budget cap.
- Scope: counts from job 74159 on. Separate from the G3 rerun budget.
- Count: per distinct allocation DBIndex, parent-row ElapsedRaw x GPU count from AllocTRES. .batch and .extern rows are never added. If AllocTRES is missing, use the requested or partition GPU count as a separately listed conservative upper bound. Zero-GPU jobs are excluded. A job missing its .batch row is checked against logs and events; it is not treated as a proven failure.
- Never-allocated zero-second jobs are listed separately. Jobs that failed after entering .batch are counted under the e401 technical-failure rule (§5.2), not here.
- On crossing: in-flight work continues; only new submissions pause; immediate review by the other model group and Google; no design change.
- Accounting at 17:35:48 UTC: full 275-row check against 61 historical items. Closed parent allocations of this project: 54,431 GPU-seconds. Conservative review total (engineering-confirmed formula): 9,171 s = 8,992 + 61 + 118, about 2.55 A100-h, far below 20.
  - 8,992 s: 83 positive-duration REQUEUED parent allocations with no .batch seen.
  - 61 s: job 74159, a separate parent row cancelled during configuration.
  - 118 s: job 74419, the historical gap between the observed configuration time and its 0 s parent row; a conservative estimate only.
  - The 1 s .batch of 74419 is a child step of the same DBIndex (parent ElapsedRaw 0) and is not added. Anomaly noted: parent 0 s with a 1 s .batch. 74419 is not counted as an 84th proven pre-batch failure.
  - 9,171 s serves the conservative review only. The closed-ledger 54,431 GPU-seconds include the 8,992 s and 61 s, not the 118 s and not the 1 s .batch. This replaces the Google review's estimate (about 2.1-2.2 A100-h, ctx_c15224bb0caa).
- Keep actual consumption, parent rows, time limits and reservations as separate quantities.

## 7. Cut order

All cuts are declared before the affected outcomes are seen. Once I1 launches, the I1 matrix is frozen.
**[v2.3 amendment]** Compute cost is no longer a reason to cut. Cuts apply only if the 12/22 deadline is at risk on wall clock. The v2.2 item "Endpoint seeds 5 -> 4" is removed; I1 stays 4x5.
1. R.
2. I2 to 1 seed.
3. k = 2 arm (last resort: breaks the balanced H2 core; omit the trend and the four-fold H2 verdict).
4. Only under severe wall-time pressure: B0 avg@8 to greedy diagnostic only, reported as partial.

## 8. Schedule

| Date | Engineering (Codex, gpt-6.3-astra) | Research (Claude) |
|---|---|---|
| 12/12-13 | E0 and G0; B0 timing; IF-KL timing | Spec freeze on main; parity work in cascade-analysis |
| 12/13-14 | S1, merge, P1 (G1) | Verify G1; shared-LR decision if needed |
| 12/14-18 | I1, I2, (R) | Running analysis; mu-GRPO full read |
| any time | Toy ablations (separate CPU Codex session) | Review toy results |
| 12/18-19 | Final evals | Analysis, failure analysis, qualitative examples |
| 12/19-21 | Clean rerun (G3), README | Report and figures |
| 12/22 | Submit | Submit |

## 9. Roles

- **Claude (Researcher):** research lead. Hypotheses, design, analysis, statistics, report; independently verifies every engineering result before it enters the report.
- **Codex (gpt-6.3-astra xhigh):** engineering lead. HPC environment, training and eval code, Slurm runs, logging, `docs/plan/LEDGER.md`. A separate CPU Codex session runs the toy ablations.
- **Google (Antigravity):** reviews the plan and each sub-plan before execution.
- Disagreements: settled by data or a short written decision in `docs/plan/DECISIONS.md`.

## 10. Report requirements (from project3.pdf)

Repo URL on page 1; individual contributions; acknowledgment of coding LLMs and external code (TRL, open-instruct IFEvalG, math-verify); 8 pages including references. Remove the throughput `\todo` from the abstract (`report/main.tex`). Justify `scale_rewards=True` briefly in Method. Disclose the S·eta coupling and single-pi_1 conditioning as limitations.

Report-only items from the Codex cross-review (P8; see `docs/reviews/REVIEW-codex.md`): replace Eq. 1 with the C1 equation and call it "custom DAPO-style token normalization with symmetric PPO clipping" (stock TRL 0.18.1 has no dapo loss; the subclass implements it); describe I2 as a tokenwise reverse-KL surrogate on stale samples; HIGH-4 gap-claim wording; M1-M8 text fixes; L1 toy section.

## 11. Risks

| Risk | Mitigation |
|---|---|
| No forgetting at k = 1 (Cascade 8B: 90.4 -> 92.1) | Keep the stage pair; report the observed CI; H0 is reportable; toy as mechanism evidence |
| Effect smaller than MDE (expected 0-2 pts) | n = 5 endpoints; two-sided estimate with equivalence band; exact power table disclosed |
| k = 8 collapse at LR 1e-5 | P1 gate with shared-LR rerun; frozen LR in I1; collapse is a reportable finding |
| OOM on one A100 40GB | LoRA, sleep mode, micro-batch 2-4, chunked log-probs, 10% headroom at G0, 1.5B fallback |
| Burst provisioning failures (51 prior attempts) and 6 h job caps (v2.3 text; **[v2.3 amendment, 2026-12-13]** e390 checks did not show a uniform six-hour limit; historical only) | Provisioning reserve and 20 A100-h failed-allocation review line (§6); per-job time limits from measured wall clock plus margin (§6); sbatch only; checkpoints every 8 updates (verification only); a technical failure reruns the whole run from its start (§5.2, v2.3) |
| Wall clock (G0 open, 10 days left) | b_S2 = 8 (v2.3); >= 2 concurrent jobs; cut order §7; toy off the HPC path |
| Small MATH pool (1,922 < 3,000 gate; v2.3) | Sampling without replacement per run; identical streams across k within a seed; disclose gate failure, cross-seed overlap (about 60%) and zero-variance-group fraction |
| IF-prompt KL cost | G0 timing gate with reduced cadence |
| Protocol-code drift | One canonical spec; parity gate before I1 analysis |
| Staleness confounded with repetition | Primary k is PPO-off-policy-k; optional R isolates repetition |
| Reward checker bugs | 50 hand-checked samples per verifier plus invalid/incorrect audit at G0 |
