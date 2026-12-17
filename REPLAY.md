# Rebuilding the two-stage routing experiment

From the repository root, `python evaluate.py --verify` checks the report's numerical comparison using the two anonymous arrays in [scores](scores/). It needs NumPy and no model, credentials, or network access. This guide covers the longer route, from public text to fresh policy training. It targets the frozen Qwen experiment and its 23 reported policy variants. The preliminary LoRA pilot and other historical project branches are outside this replay.

## Environment

Use Python 3.11 on Linux for a fresh GPU run. The NYU Burst jobs used PyTorch 2.6.0+cu124, Transformers 5.3.0, BF16 and SDPA. Each job requested a single generic GPU. Our feature jobs ran on A100 40 GB devices. A CUDA GPU with native BF16 support is needed to extract features with this script. The policy training and evaluation can run on CPU if the features are already available. Use a private working directory outside the checkout. Keep model weights, text, labels, derived identifiers and activations out of Git.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install transformers==5.3.0 requests numpy
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest discover -s train
```

The tests create small synthetic representations to check sampling, reward reconstruction, comparison budgets, anchor selection, gate limits, ridge leave-one-out predictions, and null-space projection. No public data is required. Use Python with assertions enabled throughout.

## From public archives to predictions

```sh
WORK="$HOME/acquired-routing-work"
python -B train/replay.py build
hf download Qwen/Qwen3.5-2B --local-dir "$WORK/model"
python -B train/replay.py run --model "$WORK/model"
python -B train/replay.py score
python -B evaluate.py --input "$WORK/out/scores" --output "$WORK/check"
```

The default directory is `~/acquired-routing-work`. Use `--data` on each command if you change the panel directory. Use `--features` on `run` for a different cache directory. Use the same `--out` on `run` and `score` to select another output directory. Choose an empty data directory for a new build and an unused output directory for each new training run. To run just one condition, pass `--condition visible` or `--condition hidden` to `run`, `score` and `evaluate.py`.

The [CFPB archive](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/) supplies volumes 2, 3 and 4. The builder requests about 409 MB in total. It checks the byte lengths and SHA-256 fingerprints in [expected.json](train/expected.json) before opening each ZIP. For offline use, place the original ZIPs in one directory with the filenames in that manifest, then run `python -B train/replay.py build --archives /path/to/archives`. The [Qwen3.5-2B snapshot](https://huggingface.co/Qwen/Qwen3.5-2B) must include its fast tokenizer, chat template and safetensors. You can use a pre-downloaded local directory in place of the `hf download` step. The extractor checks the model configuration hash. A different upstream snapshot may have different weights or tokenizer files even with the same configuration. Keep the snapshot used for any new comparison.

| Step | Output under the working directory | Sanity check |
|---|---|---|
| `build` | `data/` with panels and separate local answer keys | SHA-256 checked for all eight prepared files |
| `run` | `features/` with cached tensors, `out/{visible,hidden}/` with training traces, states and predictions | 67 blind JSON predictions per condition |
| `score` | `out/scores/{visible,hidden}.npz` | 23 score arrays, four gate arrays and one anonymous label vector per condition |
| `evaluate.py` | Report summaries and threshold sweeps under `check/` | Data checks, uncertainty intervals and per-seed diagnostics |

### What enters each stage

1. [The source reader](train/prior/cfpb.py) cleans short public complaint narratives. The source product and consumer-selected issue define the supervised verifier. We use four issues per product and reuse letters A through D in alphabetical issue order. These letters simulate local queue codes. [The original split](train/split.py) produces 768 labeled training complaints from 2018–2019 plus 1,632 held-out complaints from 2020–2021. It also exports the issue catalog.
2. [The bridge panel](train/prior/later.py) adds 800 complaints from January through October 2022. [The final panel](train/confirm_split.py) selects 1,600 from November 2022 through August 2023, 200 per issue within each product. Greedy filtering excludes input overlap with the preceding 3,200 cases and removes normalized character five-gram Jaccard similarities at or above 0.65. The selection order and the three stages of deduplication affect the final examples. The eight split fingerprints are checked after the complete build.
3. [The extractor](train/features.py) reads the two [prompt templates](train/bandit.py), sorted by token count and packed in groups of 20. It uses the next-token logits for A through D, two mean-pooled complaint vectors and two final-position vectors. The visible condition preserves the original two extraction batches, historical inputs in `features.pt` and confirmation inputs in `visible.pt`. The hidden condition replaces the product with the same generic phrase in both templates and re-extracts training and confirmation inputs together in `hidden.pt`. Hiding the product affects training as well as testing. Product identity remains available for organizing training stages, grouping results and the explicit Oracle comparator.
4. [The head trainer](train/head.py) computes feature scaling from A training inputs only. It uses one shared 4 by 8,193 linear readout plus a frozen residual equal to 0.1 times the centered four-token logits. The A-only and B-only runs start at zero. All continuation branches start from the same final A matrix within seed, with a fresh optimizer. Each stage has 96 updates and four balanced passes over 384 complaints. Each step samples 32 actions for each of 16 complaints and both templates. This gives 98,304 draws per stage. A correct sampled action earns one. The leave-one-out REINFORCE estimator uses temperature 2 and entropy weight 0.02. AdamW uses learning rate 0.06, zero decay and gradient norm clipping at 1. Slow halves the B learning rate. Seeds are 101, 202 and 303.
5. Random and gain-ranked replay sample 12,288 extra actions over 384 old canonical input visits. The pure KL and margin controls use stored scores. [Gain and margin formulas](train/earned.py) are finite-action adaptations. The projection variants factor the two views of at most 96 stored inputs. Cross preferentially selects rewarded wins with a reversal in both views. The [gates](train/envelope.py) use the same final A and ordinary continuation endpoints. Shield constrains their interpolation using old gaps, Hard takes only full steps or zero steps at the same cuts, Binary applies a 0.5 threshold, and Line clips the fitted score. Squash fits a single linear readout. The Oracle reads the known product directly.
6. The training and prediction command reads no held-out answer file. It uses only the training labels, input panels, and the explicitly documented product metadata. The separate scoring command joins the saved predictions to `confirm_truth.json` and calls [the same exporter](scores/export.py) as the archived results. The NPZ copies contain no text or individual identifiers. Never substitute new output for the archived arrays when checking the original report.

### Reusing features

```sh
python -B train/replay.py run --device cpu --out "$WORK/second"
python -B train/replay.py score --out "$WORK/second"
python -B evaluate.py --input "$WORK/second/scores" --output "$WORK/second/check"
```

A cache hit skips extraction. The loader checks case keys and tensor dimensions. Use only trusted caches from the intended model and prompt conditions. To change either, choose a new feature directory.

## Checking the CPU replay

We retrained the policy heads on the original frozen representations using Python 3.14.3, PyTorch 2.12.0+cu130 on CPU, NumPy 2.3.4 and one computation thread. The two [CPU archives](train/cpu/) contain the resulting 134 sets of blind predictions, joined to the answer key and converted to the same anonymous format as the NYU scores. Numerical kernels and random streams differ across devices. This replay tests portability on the same complaints. The NYU GPU runs remain the source of the main comparison.

```sh
python -B train/cpu_summary.py --verify
python -B control/crosscheck.py
python -B evaluate.py --input train/cpu --output "$WORK/cpu-check"
```

The first command recomputes [the compact table](train/cpu/summary.json). A and B are the fractions correct on both templates. The loss columns are fractions of acquired A cases subsequently missed on at least one template, averaged across seeds. The strict variant excludes frozen ties. The pass field is null for single-stage references. To summarize a new run, use `python -B train/cpu_summary.py --input "$WORK/second/scores"`.

The second command checks joint correctness patterns against the separate policy-gradient control. With the original local panels and features, `python -B control/crosscheck.py --refit` also compares individual template choices. The control replay agreed on all 22,400 decisions per condition across the frozen model, the three A policies and their three ordinary continuations. The last command regenerates the full statistics and threshold tables.

Ordinary continuation lost 52.46% of G with the product and 62.75% without it. Binary lost 0% and 19.78%, respectively. With the product masked, none of 7,328 distinct shared thresholds met both accuracy limits.
