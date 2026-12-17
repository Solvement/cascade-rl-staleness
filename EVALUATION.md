# Recomputing the complaint routing results

The saved evidence runs on a CPU. It contains logits for 23 policies, the four gate outputs used by the main comparisons, and the local four-way target for each complaint. Each condition has 1,600 held-out cases, split evenly between accounts (A) and cards (B). The two conditions use the same cases. The visible model receives the product name. In the hidden setting both training and scoring use a generic product description.

## Run the analysis

From the repository root with Python and NumPy installed, run

```sh
python -B -m unittest test_evaluate
python -B evaluate.py --verify
```

The verification command recomputes both JSON summaries and the full threshold curves, then compares their exact bytes with the checked-in files. The generated summaries were written using NumPy 2.3.4. For a separate output directory, use

```sh
python -B evaluate.py --output recomputed
```

A fresh run that produced its own `visible.npz` or `hidden.npz` can be analyzed with `python -B evaluate.py --condition hidden --input new_scores --output recomputed`. The default output directory is `scores`. Always use a separate output folder for new experiments. The reference tests and byte verification describe the saved runs. Float rounding, random number generators and the evaluation library version can affect exact values.

## What is stored

- [visible.npz](scores/visible.npz) and [hidden.npz](scores/hidden.npz) contain only numerical arrays. There are no narratives, complaint IDs, dates, query strings, model weights or path fields. Rows are aligned within each task and across seeds and methods. These arrays let readers audit the scoring logic independently of feature extraction and training.
- The key `y` is an integer vector of length 1,600. Positions 0–799 are accounts. Positions 800–1,599 are cards. Each task contains 200 examples of each local label 0–3. The same letter in the two products may designate different issues. Scoring measures recovery of the correct local code. Independently verifying the product is a stricter task.
- Each name in [ARMS](scores/export.py) identifies a float32 logit tensor of shape (3, 1600, 2, 4), in order of seed (101, 202, 303), complaint, prompt view, and action. The frozen model is repeated across seeds for alignment. `a` and `b` are the first-stage and B-only runs. `plain` continues from A on B. The gate comparisons use the same A and Plain endpoints.
- `gate_line`, `gate_binary`, `gate_hard` and `gate_shield` have shape (3, 1600, 2). These record how much of the displacement from A to Plain is applied to each view. Line stores the clipped ridge score. Binary chooses Plain at scores of at least 0.5. Hard chooses Plain exactly when Shield uses its full displacement. Oracle reads product metadata explicitly, including in the hidden reference.
- [visible.json](scores/visible.json) and [hidden.json](scores/hidden.json) store raw proportions in [0,1] and signed differences in units of 1. Multiply by 100 to obtain percentages or percentage points. Keys ending in `_pp` already use percentage points. Each threshold CSV has one row per distinct switching decision and the header `threshold,A,B,G_loss,A_drop_pp,B_drop_pp`.

The export function `scores.export.from_records(records, truth)` checks the aligned case sets, orders the rows within each product, and keeps only the allowed fields. It accepts a mapping from (method, integer seed) to a prediction record, and a local answer map with task and target. The optional ZIP importer reads score JSON entries only. The exporter never writes the original keys to the numerical arrays. Keep evaluation labels separate from training throughout model fitting.

## Define success before computing averages

1. Subtract the largest competing logit from the gold logit on each view. The decision succeeds only if both resulting margins are positive. A top tie involving the gold action counts as a failure.
2. Within each seed, G contains account cases for which the frozen model had no strictly correct view and A succeeded on both views. The strict sensitivity check requires the gold action to be strictly below the best competitor on both frozen views. A tie among incorrect competitors still qualifies if the gold action was lower.
3. Report the fraction of each G cohort that loses at least one correct view after the B update. Average the three fractions with equal seed weights. No complaints from this final test panel were used in the training memories. The same complaints appear in different seed cohorts, so the counts do not describe independent subjects across seeds.
4. In [evaluate.py](evaluate.py), `arms[name].old` and `.new` summarize A and B. `.G` and `.strict` contain lost counts, denominators, and mean rates. `.measures` contains intervals, seed-specific values and mean effects. `.strict_B_gains` counts card cases strictly wrong on both views after A and correct on both after the final update.

The study requires at least 60 gained A cases and 15 percentage points of A improvement in every seed. The A checkpoint and the final B result must each exceed 40% in every seed. The interval lower bounds must exceed 10 points for improvement on B over A, and −3 points for each of the A change from A and the B change from Plain. The upper bound for G loss must be below 10%. These are study tolerances. They have no established connection to financial service costs.

## Uncertainty and paired comparisons

[paired.py](scores/paired.py) resamples 800 complaint indices with replacement within each task for 20,000 draws. The same multiplicity weights apply to both models and all three seeds for a given complaint. Both views always stay together. Each conditional rate uses its resampled denominator. Percentile limits are the 2.5th and 97.5th percentiles. The intervals condition on the fitted seeds. Resampling a panel with zero observed errors cannot reveal the risk of an unobserved failure.

For each condition, the nine Shield comparisons use two-sided sign flips of complaint-level contrasts with the seed weights fixed. This test assumes symmetry of the corresponding contrasts under the null and is conditional on the fitted models. Small distributions are summed exactly. Larger ones use 100,000 random sign draws. Holm adjustment applies only to the nine G-loss comparisons within that condition. A positive G-loss difference means Shield lost more. These statistics are descriptive for comparisons where the policies are ordered by construction.

## Why the hard gate is an important control

Every input in G has a correct A decision on both views. If the interpolation coefficient is one, Hard and Shield both select Plain. At a smaller coefficient, Hard selects the correct A decision on that view. Consequently, a case in G that survives Shield must survive Hard. Hard can still give up gains on B, and Shield might repair cases A missed. The key comparison concerns the whole trade-off.

For the archived fits the Hard gate is at least the Binary gate on every observed view, so Binary also preserves every G decision that Hard preserves. This second ordering depends on the fitted gates. The `dominance` section checks these relations directly and records gained and lost decisions separately. The direction `shield_vs_binary` means changing from Binary to Shield. In the visible condition this switch loses 21 previously correct account decisions and repairs 15 across the three runs. The net change of −0.25 points conceals 11 lost G decisions. All of these counts refer to seed–complaint pairs.

## Threshold diagnostic

[frontier.py](scores/frontier.py) enumerates the clipped scores, switching each view to Plain when its score is at least the threshold. The minimum observed threshold selects Plain everywhere. A sentinel threshold of 2 selects A everywhere. Tied scores change together. Because the decisions stay constant between observed values, this includes every possible switch under the rule. The two accuracy limits use integer counts and the conditional loss comparison uses a common integer denominator across seeds.

The [hidden curve](scores/hidden_frontier.csv) contains 7,337 choices. The minimum sum of the two endpoint drops is 8.25 points, exceeding the combined tolerance of 6. Even separate thresholds for the three seeds give a minimum of 7.92 points. These are test-set bounds for this fixed score and this switch family. The search uses the test labels after scoring, so its minimizing threshold is unsuitable for deployment. The [visible curve](scores/visible_frontier.csv) instead permits both endpoints to be recovered. Neither curve establishes an impossibility result for other scores, training procedures or interpolation policies.
