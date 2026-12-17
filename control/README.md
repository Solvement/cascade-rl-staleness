# Does forgetting also occur with supervised updates?

**Yes, in this two-stage experiment.** With directly supervised cross-entropy (CE) in both stages, the classifier lost 62.18% of its newly successful account cases when the product was visible and 63.81% when it was hidden. The corresponding policy-gradient (PG) runs lost 52.46% and 62.75%. Changing the first loss also changes which cases qualify as acquired. The clean comparison below holds the first checkpoint fixed and changes only the second loss.

This is an exploratory CPU rerun on the same held-out panel used in the main study. We added it after seeing those results. It supplies a direct-label control and does not constitute independent confirmation. We trained the readout only. Both conditions reuse the previously extracted Qwen3.5-2B features.

## What changed

The first stage fits a four-action readout to account complaints (A). Each second stage starts from exactly the same first-stage weights within its pair and fits card complaints (B). Both objectives use the same two-view score function, class-balanced batches, data order, optimizer and input examples. No branch uses replay, gating or a teacher model. Each condition fits six first-stage readouts and twelve continuations.

- **PG** uses the reference implementation in [head.py](../train/head.py) and [bandit.py](../train/bandit.py). Each view draws 32 actions from the current policy, receiving one or zero according to whether the action matches the recorded issue. The update uses a leave-one-out baseline. The reference sampler uses seed + 11 for A and seed + 37 for B.
- **CE** minimizes the mean negative log probability of the recorded queue. It reads the correct action directly. It draws no actions and makes no verifier calls.
- Both objectives use softmax temperature 2 and subtract 0.02 times the mean policy entropy from the minimized loss. Both use the recorded classes to balance training batches. Matching input exposures and updates leaves different supervision, gradient variance, loss scales and compute costs. No extra labels were collected.

## Results

A row names the first loss followed by the second. Accuracy requires the unique correct winner on both prompt views. Each task has 800 held-out complaints. A case is in G if neither frozen view was strictly correct and both were correct after A. A loss is a member of G failing on at least one view after B. Ties count as failures. Percentages are means of three seed-specific rates. The final column gives counts in seed order 101, 202, 303. [Saved results](results.json) include all per-seed numerators, with accuracy counts out of 800.

| Product | A then B | A after A | B after A | A after B | B after B | G loss | Lost / G per seed |
|---|---|---:|---:|---:|---:|---:|---|
| Visible | PG → PG | 55.67% | 21.67% | 33.08% | 59.75% | 52.46% | 183/291, 117/264, 137/273 |
| Visible | PG → CE | 55.67% | 21.67% | 32.00% | 69.79% | 52.17% | 153/291, 138/264, 141/273 |
| Visible | CE → PG | 55.12% | 19.75% | 29.46% | 60.29% | 61.58% | 171/278, 179/284, 168/279 |
| Visible | CE → CE | 55.12% | 19.75% | 28.04% | 71.96% | 62.18% | 172/278, 180/284, 171/279 |
| Hidden | PG → PG | 57.04% | 21.33% | 29.29% | 68.46% | 62.75% | 175/280, 169/272, 173/272 |
| Hidden | PG → CE | 57.04% | 21.33% | 33.33% | 68.96% | 51.44% | 148/280, 139/272, 137/272 |
| Hidden | CE → PG | 55.33% | 18.58% | 26.46% | 69.62% | 72.59% | 196/276, 205/280, 203/276 |
| Hidden | CE → CE | 55.33% | 18.58% | 29.42% | 71.50% | 63.81% | 176/276, 184/280, 171/276 |

### Change only the second-stage loss

The entries below are CE minus PG in percentage points. Lower loss of G is better. Each comparison shares the exact first-stage weights and acquired cohort. We used [paired resampling](../scores/paired.py) with 20,000 draws of complaints within task, applying the same multiplicities to all seeds. Intervals condition on the three fitted seeds. They are descriptive, with no multiplicity correction or allowance for new training seeds.

| Product | A loss | Change in final A | Change in final B | Change in G loss |
|---|---|---:|---:|---:|
| Visible | PG | −1.08 [−2.79, +0.63] | +10.04 [+7.96, +12.17] | −0.30 [−3.81, +3.19] |
| Visible | CE | −1.42 [−3.25, +0.38] | +11.67 [+8.38, +14.96] | +0.60 [−2.68, +3.96] |
| Hidden | PG | +4.04 [+2.25, +5.88] | +0.50 [−1.17, +2.17] | −11.30 [−14.72, −8.13] |
| Hidden | CE | +2.96 [+1.21, +4.75] | +1.88 [+0.12, +3.63] | −8.78 [−12.18, −5.70] |

With the product visible, direct labels improved B substantially while the loss of G stayed similar on average. With the product hidden, every fitted seed lost fewer acquired A decisions with a CE continuation. Even that continuation lost over half the acquired decisions. The original NYU GPU runs and the CPU PG comparator use different random streams on their respective backends. Keep these estimates separate from the GPU comparison. For example, the visible CPU PG → PG card scores span 51.00% to 69.38%, so checkpoint variability matters.

## Reproduce

Run commands from the repository root. The first command needs only Python and NumPy and checks the saved rates and [intervals](intervals.json).

```sh
python -B control/analyze.py
python -B control/crosscheck.py
python -B -m unittest discover -s control
```

[Anonymous outcomes](outcomes.npz) contain four Boolean arrays, one per product condition and task. Each array has shape (7, 3, 800). The channels are neither frozen view correct, A success under PG, A success under CE, then terminal success under PG → PG, PG → CE, CE → PG and CE → CE. Here A success means success at the first checkpoint on the specified task. Columns are sorted independently for each task and condition by their 21 binary outcomes. This preserves all within-task pairs across seeds and losses while dropping source order, text, labels and identifiers. The unit tests additionally use PyTorch.

To retrain, first create both sets of frozen features with [the training workflow](../train/replay.py). The CPU control consumes the same data and features directories as that workflow. It requires train.json, confirm.json and confirm_truth.json plus features.pt, visible.pt and hidden.pt. It opens the held-out answer file only after all predictions have been computed.

```sh
python -B control/compare.py --verify
python -B control/crosscheck.py --refit
```

The public cross-check compares joint correctness and cohort eligibility across CPU scripts using the sorted anonymous patterns. With the local caches, the stronger check also compares each individual template decision against the separate [CPU replay](../train/cpu). All 44,800 decisions agreed in our rerun. Each product condition covers 1,600 complaints times two templates times seven endpoints, counting the frozen policy once and each trained checkpoint for three seeds. This check covers PG → PG only. Both workflows call the same underlying PG optimizer.

The default work folder is acquired-routing-work under the home directory. Override with `--data DIR --features DIR --out DIR` as needed. The default output is the control subdirectory of out. Repeating the run with identical caches, Python 3.14.3 and PyTorch 2.12.0 on a single CPU thread reproduced all binary outcome patterns. The saved torch version includes the build suffix. No GPU is used by this script. Other library versions or feature extractions may change scores. To study a new run, omit `--verify`, then use `python -B control/analyze.py --directory DIR --save` with the chosen output directory.

The A-training views alone set feature means and standard deviations. After standardization, each feature row is normalized to unit length and gets a bias coordinate. Four linear rows take 8,193 inputs each. We add 0.1 times the centered frozen action scores. The initial weight matrix is zero. Each stage uses four passes over 384 complaints, 96 updates with 16 cases and two views each, fresh AdamW with learning rate 0.06, zero weight decay and a gradient norm limit of 1. The two continuations use the same shuffled B batches. A PG stage draws 98,304 actions across 3,072 views. A CE stage observes a class target on the same 3,072 views. All comparisons use the final step.
