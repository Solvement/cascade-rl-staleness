# Language-model experiments and input contracts

For a public CPU reproduction use the [root instructions](../../README.md). This page documents how to run a **new** experiment with suitable resources. The original 0.6B protocol stopped at the base repeat. A later [exploratory run](../../results/pilot-0.6B/D1.md) on that A40 trained a new S1 and stopped at acquisition. The earlier A5000 S1 is retired. No historical run can be resumed here. [Distribution changes](../PROVENANCE.md) affect source identities. The private 1.7B source, twin and scheduler operations are unavailable.

## Separate model environment

Start all commands on this page in `code/`. Use a private Linux x86-64 environment with one visible BF16 GPU, a CUDA 12.4 capable driver and enough storage for all inputs, outputs and checkpoints. The pilot checks actual device names and usable memory in [inputs.py](inputs.py). A5000 (24 GB) and A40 (48 GB) were measured. The 8B evaluation separately needs enough KV cache for a 32,768-token context.

```sh
umask 077
bash pilot06/install.sh
py=.venv-pilot06/bin/python
"$py" -B -m pilot06 --help
```

The installer needs network access and a clean environment. It checks or builds CPython 3.11.18, installs PyTorch 2.6.0+cu124, vLLM 0.8.5, Transformers 4.52.4, TRL 0.18.1, PEFT 0.15.2, Accelerate 1.7.0, Math-Verify 0.9.0 and other pinned packages, then records the resolved environment. Inspect [install.sh](install.sh), [core](../requirements-core.txt), [data](../requirements-data.txt) and [evaluation](../requirements-eval.txt) requirements. A different interpreter or platform can change the scoring identity. The Dockerfile also expects `code/` as its context.

## Benchmarks and splits

The following networked steps are distinct from training. Use an empty private `artifacts/raw` directory under `code/`. Set `raw` and `py` in the current shell. Respect upstream terms for each asset.

```sh
raw=artifacts/raw
"$py" -B -m cascade.evaluate prepare --skip-model --assets-dir "$raw/eval"
"$py" -B -m cascade.data --assets-dir "$raw/eval" --out "$raw/data"
(cd "$raw" && sha256sum -c ../../hpc/data.sha256)
```

[eval_assets.py](../cascade/eval_assets.py) prepares `ifeval.jsonl`, `ifbench.jsonl`, `math500.jsonl`, `gsm8k.jsonl` and `mmlu_redux.jsonl`, the two scorer trees and licenses under `scorers/`, `manifest.json` with source revisions and benchmark hashes, and `nltk_data/` (punkt, punkt_tab, stopwords, averaged_perceptron_tagger_eng). NLTK downloads can change independently. Compare the full inventory with the original if available. The [panel contract](../cascade/formal_panel.json) pins the five rosters, scorer bytes and greedy settings. MMLU-Redux uses the original 30-subject release, ten eligible rows per subject, seed 20261211. The extractor failed on all answers in both repeats.

[data.py](../cascade/data.py) downloads pinned [RLVR-IFeval](https://huggingface.co/datasets/allenai/RLVR-IFeval/tree/47c03c73621c4aab2b824b7818681117d662770e) and [MATH](https://huggingface.co/datasets/EleutherAI/hendrycks_math/tree/21a5633873b6a120296cce3e2df9d5550074f4a3) training shards. It normalizes prompts, removes duplicates, conflicts and matches to IFEval, IFBench and MATH-500, sorts by hash and sets aside 256 holdout and 200 validation prompts per domain. The [six split checksums](../hpc/data.sha256) cover both domains and all three splits, including 14,514 IF and 6,947 math training prompts. Raw rows and processed splits are excluded from this distribution.

## Math screening requires a separate model

Use a local copy of [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e) matching [qwen3.json](../cascade/qwen3.json). Set `MODEL17` to that directory, including the pinned weights. This is a GPU generation job.

```sh
mkdir -p "$raw/pool"
"$py" -B -m cascade.filter_math --model "$MODEL17" --data "$raw/data/math_train.jsonl" --output "$raw/pool/math_filtered.jsonl"
```

Four answers per prompt at temperature 1 yielded 1,922 rows with one to three successes. The frozen pilot needs the exact filtered file, `math_filtered.decisions.jsonl` and `math_filtered.summary.json`. [math_pool.py](../cascade/math_pool.py) and [inputs.py](inputs.py) check their identities, all 27,788 draws, counts and order. This command documents the method. Different samples, paths and timing metadata can change hashes. The original three files are private. There is no guarantee that fresh generation will produce accepted inputs. Do not substitute a different pool or edit hashes to pass verification.

## 0.6B interface with verified inputs only

The following commands require all nine original split and pool files, the panel assets above and a new private run root. `prepare` downloads [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) unless `--model-dir` supplies the seven pinned files. It records input fingerprints, tokenizer checks and scoring identity. Only run the next phase after verifying the preceding one.

```sh
root="$raw/new-pilot"
"$py" -B -m pilot06 --root "$root" prepare --data-dir "$raw/data" --pool-dir "$raw/pool" --assets-dir "$raw/eval"
"$py" -B -m pilot06 --root "$root" check
```

Append one operation below to `"$py" -B -m pilot06 --root "$root"`. The CLI runs a foreground operation. The historical budget, receipt checks and replacement gate were external to this CLI.

| Phase | Arguments and meaning |
|---|---|
| Timing | `smoke --stage S1`, `smoke --stage I1 --k 1`, `smoke --stage I1 --k 4`, then `smoke --stage eval`. Training probes run eight updates each from the base. |
| Plan and baseline | `freeze --pairs 2 --schedule sparse` selects steps 0, 16, 144. `evaluate --stage base` produces the five panels. On the replacement path compare with [criteria.compare](../pilot06_fresh/criteria.py) before any formal S1. **The original repeat failed here.** |
| Conditional acquisition | `train --stage S1`, `merge`, `bank`, `evaluate --stage S1`. Seed 100, 96 steps at k=1. The ordinary `bank` command still enforces the 4,096-token guard that failed on A5000. D1 used the separate [8,192-token reference path](../pilot06_recovery/reference.py) with private run receipts. The [public D1 replay](../../results/pilot-0.6B/D1.md) checks grouped scores and numerical diagnostics. S1 gained 12/541 and stopped under the +28 rule even though evaluation exited 0. |
| Conditional math | After a passing acquisition, `probe` diagnoses mixed groups. `train --stage I1 --k 4 --seed 1` illustrates the first arm. `evaluate --stage I1 --k 4 --seed 1 --step 16` evaluates its first retained checkpoint. Score every scheduled nonzero step before the next arm. Both seeds use k=4 then 1. No arm was admitted. |

See [training.py](training.py) and [train.py](../cascade/train.py). Both stages use rank-64 all-linear LoRA, BF16, LR 1e-5, ten warm-up steps, microbatch 2, 8 prompts × 8 answers per update. Training retains the last 1,024 prompt tokens and generates at most 2,048 new tokens per response. Each math arm would take 144 updates, saving every eight. The shared S1 point and endpoints include five tests, intermediate points two. Both KL domains use 256 S1 prompts × 4 responses per domain. Greedy base evaluation and reward sampling use different temperatures. GPU allocation targets for vLLM are 0.30 in training and 0.85 in evaluation.

## Independent 8B checkpoint baseline

Use the same prepared evaluation assets. `prepare` below retrieves the pinned [NVIDIA evaluation files](https://huggingface.co/nvidia/Nemotron-Cascade-8B/tree/276a779fe0c1fe2d63a68fd573fec7b4b0a1907e/evaluation) and small metadata files. Stage the authorized [intermediate checkpoint](https://huggingface.co/nvidia/Nemotron-Cascade-8B-Intermediate-ckpts/tree/9b379bd8f8ecb1feb19825efefe319bd30d8a223) shards separately. The layout is `artifacts/raw/b0-scored/models/<revision>/<folder>/`, with folder names, sizes and digests in [b0_pins.json](../cascade/b0_pins.json). The preparer and dry run cannot attest to weights. Live inference checks them.

```sh
"$py" -B -m cascade.b0_production prepare
"$py" -B -m cascade.b0_production dry-run
```

With the four sets of weights and sufficient GPU memory, run each stage once with a shared fresh work directory. This uses the current fixed-letter scorer. The raw historical batches are unavailable here.

```sh
for stage in SFT RLHF IFRL MathRL; do
  "$py" -B -m cascade.b0_production run --stage "$stage" --mode greedy --work-dir "$raw/new-b0" || exit 1
done
```

This produces new per-batch greedy decisions, `protocol.json` and `runtime.json` in the work directory. Keep these private. The export command accepts only synthetic campaigns, and the separate historical replay checks the original protocol and runtime digests. Fresh outputs cannot replace the saved [Figure 1 aggregate](../../results/b0/b0-greedy-transitions.json), validate the historical responses or recreate the paper's avg@8.

## Tests

See [CPU checks](../../README.md) for the portable subset. The full `python -B -m pytest -q pilot06/test_pilot.py` includes model operations, synthetic optimization and optional private checks. In particular, `test_independent_ifeval_replay_cpu` expects `code/artifacts/raw/eval`, and `test_private_pins_if_present` requires historical inputs outside this snapshot. Under `artifacts/raw/` its fixture paths are `screening/` (filter files and math training split), `e0-v2-data/`, `eval/` and `base/ifeval_protocol.json`. These are different from the 13 public timing and decision tests.
