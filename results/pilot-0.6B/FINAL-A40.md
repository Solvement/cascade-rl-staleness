# Final A40 timing and cross-GPU base check

The last A40 passed the cost screen for **two pairs with sparse evaluation**. The base comparison then required a stop before S1. The three eight-update runs below measured timing only. There were no formal training admissions or paired training outcomes in this record.

## Reproduce on CPU

Run these commands in the public results directory with Python 3.11 or newer. They use the standard library, read local JSON, and never load weights, generate answers or rescore text.

```sh
python -B recompute_final_a40.py --summary timing-final-a40.json
python -B -m unittest discover -s . -p test_final_a40.py -v
python -B recompute_final_a40.py --cross-gpu cross-gpu-base.json
```

The first command returns 0. All 13 tests run when the existing public cross-GPU table is present. Without it, one integration test skips. The last command **returns 1** with valid JSON and `passed=false` for the published counts. A passing comparison returns 0. Invalid input returns 2 without a result. The cross-GPU reader uses only `tasks` and never copies input metadata into the result.

## Eight-update measurements

| Probe | Mean s | Median s | Peak allocated GiB | Mixed groups | Steps with a mixed group | Directional clip hits / active tokens | Length stops / responses |
|---|---:|---:|---:|---:|---:|---:|---:|
| S1 | 41.7886 | 42.6988 | 15.3556 | 21/64 | 7/8 | 0/91,834 | 3/512 |
| I1 k=1 | 72.8013 | 72.0429 | 15.3979 | 39/64 | 8/8 | 0/412,981 | 24/512 |
| I1 k=4 | 55.9039 | 26.7184 | 15.4188 | 39/64 | 8/8 | 102/405,799 | 13/512 |

Array positions in `training` identify updates 1 through 8. The replay checks consistency across fields at the same index. It cannot establish the original order or authenticity of the updates. The input and output list all eight `step_elapsed_seconds` per probe. The peak uses the maximum allocator reading in bytes divided by 2³⁰. Each update has eight groups of eight responses. A mixed group has nonconstant reward. Every response contributes at least one token, and each length stop consumes 2,048. Counts violating this lower bound fail validation.

For these binary rewards, zero mixed groups means every reward equals its group mean. All advantages in that update are zero, so both directional clip counts must be zero. Ratios can still fall outside the bounds, importance corrections can reach the cap and responses can reach the length limit. An update with mixed groups can also have zero directional hits.

Directional clipping requires a ratio above 1.2 with positive advantage or below 0.8 with negative advantage. At k=4 the two counts were 58 and 44. Ignoring the sign gives 567 out-of-range tokens. The exact directional fraction is 102/405,799, about 0.02514%. This uses integer sums across steps and can differ from the historical floating-point mean. Length stops use responses as the denominator. Importance correction reaching its cap of 3 had zero hits on all three probes. The separate strict-excess statistic weights the logged fraction above log(3) by active tokens. These counts do not measure gradient quality.

## Forecast and the only recorded admission

| Candidate in selection order | Intermediate panels per arm | Hours from meter start | Projected cumulative USD |
|---|---:|---:|---:|
| Full, three pairs | 8 | 51.6240 | 33.63 |
| Full, two pairs | 8 | 36.7229 | 24.31 |
| Sparse, two pairs | 1 | 23.2319 | 15.87 |

The hourly rate is 0.59 + 240 × 0.10 / 672 = 0.625714286 USD including storage. The meter carried forward 1.329366219 USD. The one-hour forecast checks consistency with this historical input. Both values come from the same meter. The later design decision used 1.955080845 USD already counted. Subtracting history and dividing by the hourly rate gives an initial interval of about 3,600.001958 seconds. The first candidate at or below 17.50 USD wins.

For N updates (96 for S1 and 144 per I1 arm), training costs N times the measured step mean plus any excess of the longer terminal or observed duration over eight steps. Each timed evaluation sample covers 16 items. The five task times scale to 541, 500, 300, 1,319 and 300 prompts. Only IFEval and MATH-500 recur at intermediate steps. The bank and KL each scale to 1,024 responses per domain. Elapsed time outside the timed blocks is charged once per evaluation or bank invocation. Both base and S1 receive a five-task panel. KL runs at the shared S1 point and every retained I1 point.

For p pairs, close-out reserves the larger of 9,000 seconds and the timed transfer multiplied by (15 + 36p) × 1.1 / 3. Selection includes the base export and binding allowances of 300 and 90 seconds in addition to the remaining plan. The JSON output separates the components and uses unrounded numbers.

The sole recorded admission covered base remeasurement. Its duration estimate was 2,917.311192 + 300 seconds. The rule requires current spend below 19.50 USD and spend plus the cost of **1.25 × duration + one close-out reserve** at or below 19.50 USD. It applied to each prospective action. The recorded buffered total was 4.222664262017724 USD. The replay infers decision-time spend from the logged remaining-plan total less projected remaining cost, excluding the two selection-only allowances. It checks the buffered amount within 10⁻⁹ USD and reports the subsequent log reading separately. No later training decision is simulated. Actual charges require independent billing evidence.

## Cross-GPU comparison

The first bit records an A5000 pass and the second an A40 pass. Each four-cell table must sum to the task size. Cells 10 + 11 and 01 + 11 must reproduce the old and new margins. Gains minus losses equal the signed change, and gains plus losses count flips.

| Task | A5000 | A40 | Gains | Losses | Change | Allowed absolute change |
|---|---:|---:|---:|---:|---:|---:|
| IFEval strict | 316 | 310 | 12 | 18 | −6 | 5 |
| MATH-500 | 271 | 267 | 32 | 36 | −4 | 5 |
| IFBench | 52 | 52 | 3 | 3 | 0 | 3 |
| GSM8K | 137 | 139 | 38 | 36 | +2 | 13 |
| MMLU-Redux, invalid format | 0 | 0 | 0 | 0 | 0 | 3 |

The individual limit is max(2, ceil(5n/541)). The other four signed changes sum to −2 across 2,419 prompts. The combined test uses the absolute value of this signed sum. It requires `abs(net) * 541 <= 5 * 2419`, allowing at most 22. MMLU-Redux remains in the frozen arithmetic despite its format mismatch. Its zeros cannot establish capability. IFEval alone failed. A **synthetic** 311 passes at the boundary with the other margins fixed. A **synthetic** pooled +23 fails even when all individual changes pass.

The frozen comparison consumes five new counts. This reader additionally checks the reference counts, cell integrity, sizes, margins, deltas and limits. Development checks against the frozen comparison agreed on the published table and all 3,125 synthetic combinations in the test grid. The public tests use fixed numerical expectations and do not require the original implementation.

## Evidence limits

The public arrays expose only numerical step measurements. During preparation, all three sets of timing and metric bytes matched their terminal inventories. The training summaries agreed with the separate aggregate record. Integer length-stop counts come from the exact logged fractions times 64. Evaluation times, transfers, the meter, design and admission are aggregate evidence. The public package cannot independently verify raw logs, the original scoring, individual prompt matches, or a coordinated change preserving all supplied totals. The base comparison establishes the required decision. The local record separately reports interruption and a stop request. These public materials alone cannot establish actual shutdown or final settlement.
