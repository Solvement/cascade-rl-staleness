# Rollout refresh and skill retention in cascaded reinforcement learning

**Kevin Yang** · [Eight-page report](report/main.pdf) · [Study design and changes](docs/plan/PLAN.md) · [Code and data sources](code/PROVENANCE.md)

At the same gain on a copy task, does generating for more updates at once hurt a GRU's previously learned suffix rule? In a follow-up, does PPO ratio clipping change that difference? Here **k** counts disjoint mini-batches served by a generation policy. Each sampled response is consumed once in the main comparison. A separate repetition control changes sample coverage.

**New exploratory result** · [Qwen3-0.6B instruction training](results/pilot-0.6B/D1.md) raised strict IFEval from 310 to 322 of 541 on the same A40. The model gained 53 prompts and lost 41. The net gain of 12 fell short of 28, so neither math pair ran. The language-model refresh effect remains unknown.

| Report | What the evidence shows | Public verification |
|---|---|---|
| Table 1 and Figure 1 · 8B checkpoint baseline | SFT, RLHF, IF-RL and Math-RL passed 353, 336, 492 and 497 of 541 IFEval prompts greedily. The last transition gained eight and lost three. Paper avg@8 was unavailable locally. | Redraw from fixed aggregate counts. The first transition also changed all input templates. |
| Table 2 and Figure 2 · Fixed-rate refresh sweep | Across 48 paired second-stage seeds, k=8 minus 1 retained **+0.635 pp [0.470, 0.797]** of A at matched B gain. Both lost over 28 pp at step 144. | Recompute the grid, paired intervals, controls and KL fits from 288 GRU trajectories. |
| Figure 3 · GRU interventions | Across 24 new paired seeds the original setup's PPO-on minus PPO-off retention contrast was **+0.592 pp [0.329, 0.836]**. With PPO clipping off, +0.061 [−0.093, 0.215] failed the removal criterion. Parameter step differences reversed under higher conflict. | Recompute from 528 trajectories at 144 updates and 72 at 160. |
| Table 3 · Qwen3-0.6B base repeat | A5000 to final A40, 316 → 310 strict passes, 18 losses and 12 gains. Net −6 exceeded the absolute limit of five by one. | Check the five paired count tables and stop decision. The public four-cell file derives from an earlier report. |
| Table 4 · Timing probes and schedule selection | Three sets of eight-step probes on two GPU models. The final forecast selected two sparse pairs. | Recalculate means and forecasts from aggregate and step-level inputs. |
| Table 5 and Figure 4 · Exploratory S1 | The failed base repeat remains on record. A separate run acquired fewer strict passes than required. GSM8K fell by 89 before math RL, with 74 net losses on prompts whose answer extraction status changed. | Recompute the five paired tables, length and formatting diagnostics, S1 gate and 96-update curve. |

The GRU intervals are pointwise paired 95% bootstrap intervals in percentage points (pp). Both main GRU contrasts use 144 updates per arm, 16 groups of eight responses, Adam at 0.003 and the same starting policy within setup. They answer different questions on separate grids. Equal total budgets allow the same B gain to occur at different steps. See [task generation, fair comparisons and retraining](code/toy-model/docs/toy/README.md).

**No language-model schedule effect can be estimated.** The 1.7B replacement S1 trained without a verified merged evaluation. The earlier 0.6B A5000 S1 trained for 96 steps, merged and was retired unevaluated after the reference bank failed. The original A40 protocol stopped at the repeat. After observing its failure, I authorized D1 as a separate deviation. It reused the measured A40 base and trained one fresh S1 with seed 100. Its acquisition gate also failed. The two base measurements alone cannot isolate hardware effects. GRU results cannot resolve the language-model hypothesis.

## Verify the files

Start in a clean repository root. Preserve LF and binary bytes. For a Git checkout on Windows, use `git -c core.autocrlf=false clone https://github.com/Solvement/cascade-rl-staleness.git`. From an existing revision, `git -c core.autocrlf=false archive --format=tar --output=../source.tar HEAD` exports tracked files without Git history. Extract in a new empty directory and run the following there. The manifest covers public files. See [release differences](code/PROVENANCE.md) for the training checker, historical identities and private operations omitted here.

```sh
python -B results/verify_files.py
python -B results/verify_checker.py
python -B results/check_design.py
python -B results/pilot-0.6B/recompute_d1.py
python -B -m unittest discover -s results/pilot-0.6B -p test_d1.py
```

These Python 3.11+ standard-library checks compare file hashes, reconstruct the 8B margins, call the frozen baseline rule, check the [D1 tables and 96 steps](results/pilot-0.6B/D1.md), and integrate the hypothetical two-pair power curve. The 80% point is 11.550 times the assumed population SD of paired differences. There is no empirical power estimate.

## Recompute the GRU experiments and figures on CPU

The tested analysis environment used Python 3.14.3, NumPy 2.3.4, Matplotlib 3.10.7, PyTorch 2.12.0+cu130 (CPU tensors only) and pytest 9.0.2. A matching CPU build of PyTorch can be used for analysis. Installation requires a package source. Once dependencies are present, the analyses below work offline. Shell examples use POSIX syntax. Start at repository root, use a new `runs/` output directory and leave saved results intact.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install numpy==2.3.4 matplotlib==3.10.7 torch==2.12.0 pytest==9.0.2
mkdir -p runs
cd code/toy-model
python -B -m toy.analyze docs/toy/runs.jsonl.gz ../../runs/main
python -B -m toy.analyze_mechanism docs/toy/mechanism.jsonl.gz docs/toy/extension.jsonl.gz ../../runs/followup
cd ../..
python -B report/figs/make_b0_transitions.py results/b0/b0-greedy-transitions.json runs/b0-transitions.png
python -B report/figs/make_gru.py runs/main/summary.json runs/followup/mechanism.json runs
python -B report/figs/make_d1.py results/pilot-0.6B/d1-steps.csv runs/d1-training.png
```

The first analysis recomputes `summary.json`, `crossings.json.gz` and the original retention and KL figures. The second produces `mechanism.json`, `lags.csv`, diagnostics and the original mechanism figure. Compare with [saved outputs](code/toy-model/docs/toy/). The print figures in `runs/` correspond to [report/figs](report/figs/). Different renderers or line endings can change bytes. To train a new GRU from scratch, use the separate [GRU commands](code/toy-model/docs/toy/README.md) from `code/toy-model/`. No external datasets or checkpoints are required for that experiment.

## Replay the original timing and base stop decision

Start at repository root. These commands use only Python 3.11+ and the standard library. The last command intentionally returns **1** with `passed=false`. Valid passing counts return 0. Invalid input returns 2. Run it separately if your shell stops on nonzero status.

```sh
cd results/pilot-0.6B
python -B recompute_timing.py --summary timing.json
python -B recompute_a5000.py --summary timing-a5000.json
python -B recompute_final_a40.py --summary timing-final-a40.json
python -B -m unittest discover -s . -p test_final_a40.py -v
python -B recompute_final_a40.py --cross-gpu cross-gpu-base.json
```

All 13 final replay tests use the public distribution. In Table 3, panel limits in order are 5, 5, 3, 13, 3. Each limits absolute net change to max(2, ceil(5n/541)). The other four panels also require 541 × absolute signed sum ≤ 5 × 2,419, allowing 22. Their total changed from 460 to 458. The invalid MMLU-Redux extractor matched 0/300 responses on each run and stays in the calculation.

[First A40](results/pilot-0.6B/README.md) and [A5000](results/pilot-0.6B/A5000.md) used a USD 17 selection line. The [final A40](results/pilot-0.6B/FINAL-A40.md) GPU quote was USD 0.59/h, or 0.623/h quoted with disk. Conservative projections use GPU price + 240 × 0.10 / 672 USD/h, giving 0.625714 on A40 and 0.305714 on A5000. Final full-three, full-two and sparse-two forecasts were USD 33.63, 24.31 and 15.87 against USD 17.50 selection and 19.50 cumulative cap. The forecast preceded the failed repeat. It differs from the observed prepaid balance change of approximately USD 4.03 across attempts after release on 15 December 2026. This is a balance reading subject to billing reconciliation. See [the timeline](docs/plan/PLAN.md).

## Additional tests, model environment and PDF

From the root, run the portable subset below. This excludes tests that exercise model steps, asset-dependent replay, probing and device checks. The optional private-input check skips on a clean tree. Synthetic tests validate software behavior only.

```sh
cd code
python -B -m pytest -q -p no:cacheprovider pilot06_fresh pilot06_ops pilot06_recovery pilot06_tier pilot06_analysis pilot06_companion pilot06/test_pilot.py -k "not cpu_steps_and_merge and not bank_and_self_kl and not independent_ifeval_replay_cpu and not probe and not device_allowlist"
```

The [language-model instructions](code/pilot06/README.md) cover the separate Linux GPU stack, training splits, math filter, benchmark assets, checker sources, pinned models, pilot commands and 8B evaluation. The public snapshot excludes original language-model weights, filtered draw ledger, raw answers, detailed receipts and billing records. Exact historical replay, independent scoring of those answers and proof of resource shutdown are unavailable.

To build the PDF from `report/` use `tectonic main.tex` (tested with Tectonic 0.17.0 and cached resources via `--only-cached`). Build in a disposable copy to keep the distributed PDF and checksums intact. The eight pages include all figures, tables and references. The archived build used `SOURCE_DATE_EPOCH=1797314400 tectonic --only-cached main.tex`. This sets a reproducible timestamp for the PDF metadata. A different TeX bundle can change pagination or file bytes. Kevin Yang is the sole author. Claude, GPT/Codex and Gemini assisted with coding, writing and verification across the project. GPT/Codex prepared the final integration. External contributions and terms are in [provenance](code/PROVENANCE.md).
