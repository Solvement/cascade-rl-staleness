# Does stale GRPO forget a learned suffix rule?

**The GRU result went against the predicted loss (H1).** At matched copy-task gain, k=8 retained
**0.635 pp more** of the suffix skill than k=1 (paired 95% CI +0.470 to
+0.797). **H2 missed its threshold.** Forward KL predicted some forgetting
across k but explained only 36% of run-level variation.

## Results

Protocol commit `d7a10d0` preceded all final runs. All 288 runs completed
in 206.44 seconds of CPU-machine wall time from S1 preparation through
the last run, excluding Python startup. Zero failures, collapses or runs
below 3 pp maximum gain. A and B test rewards went from 33.68% and
87.39% after supervised training to 81.11% and 77.93% after 37 A updates.
Stage 2 therefore began with a strong suffix skill and limited headroom
on copying. Every lag-zero token ratio equaled one.

Each row averages 48 seeds. Matched A loss averages five B gains
(4.29, 8.57, 12.86, 17.14 and 21.43 pp). Positive retention differences
favor the listed arm. The ratio column counts tokens outside [0.8, 1.2] over all updates, regardless of advantage sign. The final two columns use update 144.

| Arm | Matched A loss (pp) | A retention vs k=1 (pp, 95% CI) | Outside window (%) | Final A loss (pp) | Final B gain (pp) |
|---|---:|---:|---:|---:|---:|
| k=1 | 7.77 | baseline | 0.00 | 28.86 | 21.61 |
| k=2 | 7.43 | +0.34 [+0.19, +0.48] | 0.09 | 28.56 | 21.63 |
| k=4 | 7.16 | +0.60 [+0.44, +0.77] | 0.39 | 28.43 | 21.63 |
| k=8 | 7.13 | +0.63 [+0.47, +0.80] | 0.95 | 28.09 | 21.59 |
| k=8, β=0.05 | — | — | 0.95 | 27.06 | 21.58 |
| Repeat ×8 | — | — | 3.23 | 29.67 | 20.22 |

![Mean Task A retention at matched B gains and paired k=8 minus k=1 differences with pointwise 95% intervals](retention.png)

The retention advantage appeared in 41 of 48 pairs. It persisted at the
last upward crossings (+0.57 pp [0.37, 0.76]) and at step 144 (+0.77 pp
[0.12, 1.40]). At that step k=8 gained 0.029 pp less on B. The largest
losses of A occurred near saturation of B, where small changes in B can
span many updates. The average advantage is small relative to the
roughly 28 pp endpoint loss both arms experienced.

At step 144, relative to ordinary k=8, the KL penalty retained an extra
1.03 pp [0.43, 1.65] with a B gain difference of −0.003 pp [−0.028, 0.029].
Repetition retained 1.58 pp less [0.51, 2.74] and gained 1.36 pp less
on B [1.18, 1.58]. These contrasts confound any difference in learning
progress with retention. Repetition also used one eighth as many fresh samples.

![One point per primary run, mean matched A loss versus forward KL, with pooled OLS fit](kl.png)

**H2.** Each additional 0.01 nat/token of A forward KL was associated
with 0.41 pp more forgetting [0.31, 0.51]. In the two-predictor fit,
doubling k at fixed KL predicted 0.14 pp less forgetting [0.10, 0.18].
Leave-one-k-out RMSE was **0.730 pp** for the training mean,
**0.575** for KL and **0.553** for KL plus log₂(k). KL beat the mean
and adding k reduced error by only 3.81%, but KL-only R² was 0.360
against the 0.60 requirement. Leave-one-run-out RMSEs were 0.698,
0.562 and 0.543 pp. Holding out k=1 or 8 extrapolates in log₂(k) for
all 48 test rows in each fold. One test row each at k=1 and 4 was
outside the training KL range. Fold MSEs are in the summary.

**Implication for the 1.7B study.** This provides a counterexample to a
universal retention cost of slower policy refresh. It also shows why
sample repetition needs a separate arm. The tasks share a short digit
payload, the policy changes all its weights and fewer than 1% of tokens
fall outside the clip window even at k=8. A long-form language model with
LoRA, different reward sparsity and a math-prefix KL predictor may behave
differently. Neither the sign nor the effect size transfers directly.
The paired intervals measure stage-2 seed variation alone. The regression
cannot establish that KL causes forgetting.

## Mechanism

**PPO clipping increased the matched k=8 advantage.** All 600
follow-up runs completed without collapse (24 fresh seeds per arm).
Disabling PPO clipping preserved the importance ratio. Every k=1
trajectory was identical with and without clipping. Entries below are
matched A retention at k=8 minus k=1, in pp with paired 95% CIs.

| Setup | Clipped | Unclipped | Clipped minus unclipped |
|---|---:|---:|---:|
| Original | +0.65 [0.38, 0.93] | +0.06 [−0.09, 0.22] | +0.59 [0.33, 0.84] |
| New S1 | +0.48 [0.25, 0.70] | −0.07 [−0.26, 0.12] | +0.55 [0.35, 0.75] |
| Higher conflict | +0.69 [0.46, 0.94] | −0.14 [−0.29, 0.02] | +0.83 [0.61, 1.06] |

No unclipped CI fit inside ±0.20 pp or established reversal, so complete
removal remains unproven. Clipping changed matched A KL at k=8 by
−0.0034 [−0.0071, +0.0008] nats/token on the original setup, −0.0083
[−0.0117, −0.0048] on the new S1 and −0.0103 [−0.0122, −0.0085] under
higher conflict. Drift reduction is plausible but inconsistent. Original
k=8 stale steps were **larger** than corresponding k=1 steps by 0.00077
[0.00013, 0.00140] in L2 norm. Mean absolute log ratio rose from 0 to
0.00920. Under higher conflict this difference reversed to −0.00435 [−0.00481, −0.00388]. See [step sizes and ratios by k](diagnostics.md).

**Zero reward variation.** A post hoc check of `mechanism.jsonl.gz` selected `setup=original` and `arm=k8`. In the 24 × 144 = 3,456 history entries, 799 had `active == 0` and all 799 had `delta > 0`. The current group advantages can all be zero while Adam still moves the parameters. Counts of mixed groups alone cannot identify the size of an update.

**LR/k.** Mean maximum B gains at k=2,4,8 were 21.03, 19.74 and 17.38 pp.
The least successful seed reached 17.217 pp, above the 3 pp gate. On
that shared range, LR/k retained +0.98 [0.84, 1.12], +1.30 [1.09, 1.52]
and +1.49 [1.27, 1.73] pp more than fixed LR at the same k. This gain
in retention came with slower B learning.

**Larger k.** At 144 updates k=16 retained +0.69 [0.47, 0.90] pp versus
k=1 and −0.01 [−0.21, 0.17] versus k=8. At 160 updates k=32 retained
+0.01 [−0.31, 0.35] pp versus its own k=1 and −0.48 [−0.75, −0.20]
versus its own k=8. The advantage did not grow monotonically.

![Paired retention differences at matched gain across clipping, LR and staleness experiments with 95% intervals](mechanism.png)

<details>
<summary>Follow-up protocol, amendment and reproduction</summary>

**Follow-up rules for seeds 201–224.** The longer-interval comparison was amended during the sweep. Use 24 fresh
paired seeds per arm. Pilot seed 101 passed the 3 pp B-gain screen in
all 23 arms. Keep the original protocol, including paired bootstrap and
five first upward crossings, separately within each comparison below.
Each grid uses the minimum peak gain of every included arm and seed.
Withhold a comparison on any failed or collapsed run or overlap below
3 pp. Report pointwise intervals without multiplicity adjustment.

- For each setup run k=1,2,4,8 and repeat k=1,8 with PPO ε=∞,
  retaining the importance ratio and optimizer gradient norm cap.
  On this six-arm grid let D be k=8 minus k=1 matched A retention.
  Clipping contributes if the paired CI for D(clipped) − D(unclipped)
  is positive. Call the advantage removed if clipped D is positive
  and unclipped D reverses or its CI lies within ±0.20 pp (less than
  a third of the original effect). Require interval support for signs.
  A nonsignificant D alone is inconclusive. For a drift explanation
  also check whether clipping lowers matched A KL at k=8.
- Repeat this comparison with a fresh S1 (seed 200 instead of 100),
  and separately with seed 100 and a harder pair. A must end with
  (x+1) mod 6 and B must emit y,x. This raises ending disagreement
  from 5/6 to 6/6 while keeping all payloads. Ending with y against
  reverse copy would retain the original disagreement rate.
- Original setup only. Compare LR 0.003/k at k=2,4,8 to k=1 and
  fixed-LR k=2,4,8 on one seven-arm grid at 144 updates. Compare each
  arm with k=1 and each intervention with its fixed-LR counterpart.
  Report the maximum B gain per seed first. Mark an arm “not matched”
  if any seed is below 3 pp and withhold the seven-arm comparison.
- **Longer-interval amendment** during the sweep, before inspecting final outcomes or training the replacement arms.
  Supersede the planned 128-update extension in cad255f. Exclude those
  128-step trajectories. Run k=16 for the original 144 updates and
  match with k=1,2,4,8 on one five-arm grid. Because 144 is not divisible
  by 32, run a separate 160-update sweep with k=1,8,32 and a new grid.
  In both comparisons estimate differences against k=1 and k=8.
  Each sweep has its own paired prompt and uniform streams.
- Measure every update's L2 parameter change after Adam, L2 distance
  from S1 and mean absolute current minus behavior log probability
  over consumed tokens before updating. Report means over steps
  and diagnose stale steps against k=1 at the same update indices
  (lag > 0), separately from the matched-gain contrasts.

Run all examples below from `code/toy-model/`. Use a fresh `runs/` directory. The first Python command reads saved logs. The next two train new trajectories and the last analyzes them.

Protocol commits `cad255f` and `18bb11e`. The original sweep was already
running when the correction arrived. All 48 superseded short trajectories
were excluded regardless of outcome. The two replacement jobs ran during
the first sweep (about seven minutes elapsed on CPU). The corrected logs
contain [528 runs at 144 steps](mechanism.jsonl.gz) and [72 paired
runs at 160 steps](extension.jsonl.gz). [Full results](mechanism.json)
include peak gains in seed order, each matching grid, intervals in
`[mean, lower, upper]` order and the rule checks. The original, new S1
and higher-conflict setups started B at 77.93%, 80.87% and 25.49%.
Task difficulty changes along with conflict, so only compare k within setup.

```sh
mkdir -p runs
python -m toy.analyze_mechanism docs/toy/mechanism.jsonl.gz docs/toy/extension.jsonl.gz runs/check
python -m toy.mechanism --sweep runs/main.jsonl.gz
python -m toy.mechanism --extended --sweep runs/long.jsonl.gz
python -m toy.analyze_mechanism runs/main.jsonl.gz runs/long.jsonl.gz runs/new
```

</details>

## Original protocol frozen before final seeds

The GRU tests the retention prediction independently of the Qwen3 pilot. Pilot seeds
101 and 102 were inspected before freezing. At update 48 mean B gain
exceeded 19 percentage points in both k=1 and k=8. These pilots are excluded.

**H1 decision.** Retention is A reward, forgetting is S1 minus current A
reward, and gain is current B reward minus S1. Report changes in percentage
points (pp). In each of 48 paired stage-2 seeds (1–48), average the five
matched retention values, then subtract k=1 from k=8. H1 holds in this
toy only if the two-sided 95% percentile bootstrap CI for the mean
paired difference lies strictly below zero. Resample whole seeds with
replacement 10,000 times (NumPy default_rng, seed 20261211), keeping the
observed gain grid fixed. This tests direction without the main study's
3 pp materiality condition. The other contrasts are descriptive. The second S1 needed 18 updates and the higher-conflict setup needed 24.

**Matching.** Across all 192 primary runs take the smallest maximum
observed B gain, requiring at least 3 pp. At 20%, 40%, 60%, 80% and
100% of it, interpolate A and KL linearly on the same first upward
crossing in chronological order. No extrapolation. Repeat with last
upward crossings and separately compare actual step 144 endpoints.
Withhold primary matching for any missing, failed or collapsed primary
run. Use the v2.1 collapse rule on raw consumed reward (20 consecutive
trailing eight-update means strictly below half the previous positive
peak). Secondary controls use fixed steps and do not determine the grid.

**H2 decision.** One row per primary run, averaging matched A forgetting
and forward KL over the same five levels. Compare intercept OLS on KL
and on KL plus log₂(k) with the training-fold mean, pooling squared
errors across four leave-one-k-out folds. Support requires KL alone to
reach in-sample R² ≥ 0.60, beat the mean in held-out RMSE, and lose
at most 10% of its RMSE when adding log₂(k). Undefined fits are
inconclusive. Also check leave-one-run-out. KL here
is on A prompts, whereas the main v2.1 predictor used stage-2 prompts by design.

## Experiment

- A shared one-layer CPU GRU (11,142 parameters) has 24-dimensional embeddings, 48 hidden
  units and six output symbols. Prompt `[tag,d,x,y]` uses digits 0–5
  after a task tag. Generate two digits at temperature 1. A rewards
  any answer ending in x. B rewards copying x,y exactly. The two goals
  often call for different endings but can both be solved using the tag.
  The distractor d lets us reserve distinct prompts while balancing every
  payload. For each tag, (d−x−y) mod 6 equal to 0 defines the 36 test
  prompts, 1 defines 36 validation prompts and the other 144 train.
- Seed 100, 60 supervised Adam updates (batch 64, LR 0.006) on both
  tasks, with uniform random first digit for A. Then k=1 GRPO on A
  until validation A first reaches 80% (cap 128). Freeze that exact
  policy as S1. Full weights make adapter merging unnecessary. Every
  stage-2 run starts from a deep copy with a fresh optimizer. Inference
  is conditional on this one S1, fixed test prompts and shared KL bank.
- Both RL stages use Adam at constant LR 0.003 without warmup,
  gradient norm cap 1, 16 prompts × 8 completions per update,
  within-group advantage (binary reward minus group mean, divided by
  sample SD + 0.0001), DAPO mean over all 256 response tokens, PPO
  token ratio against frozen generation log probabilities, clip ε=0.2,
  β=0 except the penalty control. No masking, truncation or separate
  inference backend. All groups remain intact.
- For k=1,2,4,8, sample 128k completions at once, consume k disjoint
  slices in order, then refresh. Each run uses 144 updates and 18,432
  fresh completions. Shuffled prompt epochs and sampling uniforms are
  paired by seed and position. The β=0.05 control uses k=8 and adds
  a B-token reverse KL penalty to S1 via current/behavior ratio times
  `exp(δ) − δ − 1`, δ = log S1 − log current, with gradients through
  the ratio. The repetition control reuses just the first slice of each
  wave eight times (2,304 fresh completions). This also reduces coverage.
- Log every update's behavior lag, starting sample ID, reward, count of
  nonconstant groups, fraction of ratios outside [0.8,1.2] and ratio
  statistics. Evaluate at step zero, every step through 16 (fast pilot
  gains), then every four steps. Use exact expected reward at temperature
  1 by summing the valid two-token probabilities to avoid decoding noise.
  Cache 64 S1 samples per held-out A prompt (seed 901). At each response
  position sum S1 probability times log(S1/current) over the vocabulary
  at the sampled prefix. Divide the total by 4,608 active tokens. Scoring
  identical prefixes once with multiplicity preserves the sampled estimate.

## Reproduce

Run from `code/toy-model/` with PyTorch, NumPy and Matplotlib installed.
Local versions were Python 3.14.3, torch 2.12.0+cu130 (CPU tensors only,
one intra-op thread), NumPy 2.3.4 and Matplotlib 3.10.7. No downloads,
external data, model weights or other branches are needed.

```sh
mkdir -p runs
python -m unittest toy.test_toy -v
python -m toy.analyze docs/toy/runs.jsonl.gz runs/from-log
python -m toy.train
python -m toy.train --sweep runs/fresh.jsonl.gz
python -m toy.analyze runs/fresh.jsonl.gz runs/from-scratch
```

The analysis of `runs.jsonl.gz` recomputes the report from the committed logs and
creates the output directory. Running `toy.train` without arguments runs the four pilot checks.
The sweep requires a new output file and an existing parent directory.
Different math libraries may change sampled trajectories.

The original analysis helper assumed 541 binary IF outcomes, 500 MATH
outcomes and three seeds. The toy uses expected reward and 48 seeds.
[`shared.py`](../../toy/shared.py) contains five unmodified functions
from the analysis source at `d4b6be0` for collapse, crossing and predictive
validation. [`analyze.py`](../../toy/analyze.py) adapts the logs, pairs seeds
and applies the decision rules. This exercises the numerical core on
learned trajectories without testing the main experiment's record ingestion.

- [Runs](runs.jsonl.gz) contains one metadata line followed by a JSON
  object per (arm, seed) with update history and evaluation points.
- [Matching audit](crossings.json.gz) gives first and last brackets,
  weights, and one H2 row (x = KL, y = loss) per primary run.
- [Summary](summary.json) gives means and paired intervals as
  `[estimate, lower, upper]` for differences. Coefficients are in order
  intercept, KL, then log₂(k) if included. Their percentile intervals
  use the same whole-seed draws, retaining all four k values.
