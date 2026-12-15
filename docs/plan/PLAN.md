# Study design and changes

This is a retrospective public account of the research decisions. Times are UTC. The rules changed as evidence accumulated. It is not a prospective registration of every analysis. The [report](../../report/main.pdf) separates the completed GRU interventions from the language-model protocols.

## From the original question to two GRU experiments

The original prediction was that generating data less frequently would reduce prior-task retention at the same new-task gain. Forward KL was a candidate predictor. The separate GRU implementation makes both questions testable on CPU. Its old-task expected reward and old-domain KL differ from strict IFEval and a new-domain KL predictor.

1. After exploratory seeds 101 and 102, the primary rule (source `d7a10d0`) specified 48 paired second-stage seeds and required the upper endpoint of the k=8 minus k=1 retention interval to be negative. The observed estimate was positive. KL-only regression missed its minimum R² of 0.60. Neither criterion was changed.
2. The clipping question followed that result. The follow-up (`cad255f`) used seeds 201–224. The interaction subtracts the PPO-off contrast from the PPO-on contrast on the **same** six-arm grid per setup. Removal requires a positive clipped contrast and an off interval entirely negative or entirely within ±0.20 pp. It was not established. The three setups reuse seeds.
3. During the follow-up, the longer-interval design changed (`18bb11e`). Discard all 48 superseded 128-update records, compare k=16 with 1, 2, 4 and 8 at 144 updates and use a separate k=1, 8, 32 sweep at 160. The correction preceded the replacement runs. The [GRU protocol](../../code/toy-model/docs/toy/README.md) gives matching, bootstrap, holdouts and controls. The common grid is conditional on observed progress. It is never shared across unrelated panels.

## Language-model timeline

| When | Evidence and decision |
|---|---|
| Before the smaller pilot | Screen MATH with four 1.7B draws per question. The 0–4 success counts were 1,214 / 552 / 566 / 804 / 3,811. The original 3,000-row minimum failed. Retain 1,922 rows with one to three successes by exception, without changing the screen. |
| Historical baselines | The first 8B run failed in greedy scorer replay before sampling. Fix the two random letter substitutions using independent seeds based on source revision and key. The later sampling attempt supplied no verifiable avg@8. A failed 1.7B S1 and the replacement 96-update run are distinct. No merged S1 evaluation is verified. The 1.7B plan of four intervals by five seeds, progress-matched inference and reproducibility gate did not run. |
| 13 December 2026 | Adopt a separate 0.6B descriptive pilot with fixed endpoint steps. Require ≥28 additional passes out of 541 after S1. Retain k=4 then k=1 within each pair and check affordability per arm. The first A40's full three- and two-pair forecasts exceeded USD 17. Stop before a formal baseline. Add a sparse two-pair fallback for the revised attempt. |
| Next attempt | A 3090 transfer failed before any probe. Subsequent transfers used chunk verification. A5000 selected three full pairs at 01:27 on 14 December. Its base scored 316/541. The cumulative ceiling changed from USD 18 to 19.50, with a conditional fourth pair discussed for that design only. |
| 14 December, around 03:00 | A5000 S1 completed and merged. Reference-bank creation failed on an input longer than 4,096 tokens. Change the reference context and its check alone to 8,192. The 512-input offline length check passed. No completed replacement bank or S1 evaluation followed. |
| 03:15–06:21 | With no capacity for recovery, define a replacement rule after the earlier base and training records existed. Require a repeat of the base before any new formal S1 and use that repeat for the acquisition gate if consistent. Retire the old S1 after the wait. Its conditional fourth pair lapsed. |
| 06:37–15:31 | Introduce a final alternative with USD 17.50 selection and 19.50 cumulative limit. Open the alternative window early. Choose among full three, full two and sparse two in that order using new timings. The earlier baseline and failed bank were already known. |
| 15:49–16:08 | Clarify the schedule contrast, per-prompt strata, conditional discordance scale, signed math gains, per-arm cost checks and the two-pair power calculation. The old measurement existed. No repeat score, S1 evaluation or paired result existed. |
| 2026-12-14 16:32:11.866750538 UTC | The protocol froze after three eight-update probes. It selected two pairs with sparse evaluation. |
| 2026-12-14 16:32:14.207 UTC | The freeze receipt arrived. Only base remeasurement was admitted. |
| 16:40:49–16:40:50 | The repeat failed the prior limit. A stop was requested. Zero formal S1 or math runs on this instance. |
| 16:43 balance observation | Approximately USD 2.0334 cumulative change, with storage still accruing. This is separate from projections, controller estimates and any final settlement. |
| 16:44:52.834 | A proposal to continue as a separate exploratory deviation followed the stop request. |
| 16:46:11.038 | The first proposal was withdrawn. The original decision stands in [the pre-D1 snapshot](https://github.com/Solvement/cascade-rl-staleness/tree/f90d1538aa908484888276b9c2c0192956765af1). |

## Exploratory continuation D1

D1 was authorized on 14 December at 20:46 UTC, **after** the failed repeat and **before** the new training. This exception allowed the existing A40 base to anchor a separate acquisition test. The old repeat flag remained false throughout. Neither a new baseline draw nor reuse of the earlier S1 was allowed. The sparse two-pair design, evaluation panels, scoring and required gain were unchanged. See [D1 outcomes and replay](../../results/pilot-0.6B/D1.md).

| UTC | Recovery history and decisions |
|---|---|
| 14–15 December | Attempts 1–3 received request errors. Attempt 4 stopped during verification. Attempt 5 reported a bad descriptor. Attempt 6 stopped during inspection after matching 167 files. Its record admits several explanations. Attempt 7 localized an unexpected empty IFBench search directory. Offline import reproduced the directory without proving its live origin. Later checks bound this single directory, its identity and emptiness separately from the file inventory. |
| Before training | Attempts 8 and 9 had installation starts without terminal evidence. Attempt 10 finished verification but a checkpoint size query timed out. Attempt 11 timed out before handover. None produced D1 training steps. A timeout cannot establish disk exhaustion or remote failure. |
| 15 December 03:00 UTC | Add a joint k=4 and k=1 cost check before each pair starts, alongside per-arm checks. Budget for 1.25 times the relevant work, count the shared 9,000 seconds of close-out and 300 seconds of stopping once, and keep a USD 0.05 allowance. The cumulative limit was USD 19.50 out of USD 20 prepaid. |
| 03:42–03:47 | Attempt 12 verified earlier evidence, completed a clean installation and checked storage. The projected cumulative cost at S1 admission was USD 16.52 if both pairs ran at the estimated speed. No pair was guaranteed. |
| 03:47–05:09 | New S1 completed 96 updates. The subsequent merge and reference bank succeeded by 05:16:39. |
| 05:16–05:28 | Acquisition reached 322 against 310. Required 338. Stop before math training, with zero arms and zero pairs. |
| 05:39–06:14 | GPU stop confirmed, complete archive checked independently, allocation and attached storage released once. Three checks showed zero remaining resources and hourly charges. The balance change at 06:13:58 was USD 4.0286 across attempts, subject to settlement. |

## Analysis rules and limits

- **Base repeat.** For each panel require absolute net change ≤ max(2, ceil(5n/541)). For the four panels other than IFEval also require 541 times the absolute signed sum ≤ 5 × 2,419. The MMLU-Redux format failure remains in the denominator. These rules constrain margins, not the number of discordant pairs. The reference on the replacement path was the earlier base, never the retired S1.
- **Acquisition and panels.** If the repeat passed, compare one new merged S1 to that repeat. Require a net gain of at least 28/541. Score all five tasks at base, S1 and math step 144. Save every eight steps. Full evaluation adds steps 16, 32, …, 128. Sparse adds step 16 alone. Intermediates score IFEval and MATH-500. Both KL domains start at S1 and recur at each scheduled math measurement. No interpolation of sparse endpoints.
- **Retention.** Within seed, let X be k=1, Y be k=4. Tabulate 00, 01, 10 and 11 by X/Y endpoint correctness. Difference in loss is 100(n10−n01)/N pp over all prompts (N=541) and separately within each base/S1 stratum (N=stratum size). A positive value means more loss at k=4. For base/S1 strata 01 and 11 report retention and loss. In 00 and 10 report only endpoint passes, with loss rates unavailable. All empty-stratum rates are unavailable. The scale 100√(n01+n10)/N applies only under independent, equiprobable directions given the discordance count. It cannot measure variability across training seeds.
- **Progress.** Report signed MATH-500 endpoint minus S1 per arm. There is no 2 pp math gate. Do not infer a gain/retention trade-off if either arm fails to improve, or causal exchange even if both improve. Box rates, lenient scoring and matched-KL comparisons would be post hoc. No arm or pair was measured.
- **Selection.** Per-operation admission counted prior spend, 1.25 times the next duration and one close-out reserve. Fixed order can selectively censor the second arm. D1 also required the joint check described above, using estimates available before admission. No formal k=4 admission occurred. Preserve earlier complete pairs in principle and exclude half pairs. The frozen analyzer can suppress prior pairs after a later failure. A separately verified earlier prefix in the companion is diagnostic only. No actual pair is available to recover.
- **Precision.** Under independent identically distributed normal seed differences, two-sided α=.05 and 80% power with two pairs correspond to 11.550 population standard deviations. The earlier value 7.323 yields about 58.35% power. See [the numerical check](../../results/check_design.py). The design cannot estimate variation over S1 starts. The fraction 1,152/1,922 describes one scheduled arm's pool coverage, not observed between-seed dependence.
