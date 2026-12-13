# E0 checkpoint evaluation

Greedy traces retain verbatim generation in `response` and the scoring text in `answer`. For a closing `</think>` marker, scoring uses the trimmed suffix after the last closing marker. Untagged text and unclosed opening tags remain unchanged. The separately pinned B0 timing protocol keeps its own NVIDIA-style preprocessing.

Run commands from the checkout root with Python 3.11. On a networked CPU host, install the data and verifier dependencies and prepare a portable bundle.

```sh
python -m pip install -r requirements-data.txt emoji==2.15.0 syllapy==0.7.2 setuptools==80.9.0
python -m cascade.evaluate prepare --assets-dir artifacts/raw/eval --skip-model
```

Preparation downloads benchmark inputs, upstream strict scorers, and the NLTK resources they use. Omit `--skip-model` to also bundle the pinned initial Qwen3-1.7B snapshot. `--model REPO --revision COMMIT` can bundle a different model, and `--tokenizer-only` is enough to check its chat template on CPU. Copy the bundle to the GPU host. The benchmark download cache in `hub-cache/` can be omitted from the transfer.

On the Linux GPU host, use the pinned environment from `requirements-eval.txt`. If the host has no internet access, install from a wheelhouse staged for Python 3.11 on the same Linux platform.

```sh
python -m pip install -r requirements-eval.txt
# PI1_ID is the model_id recorded at the signed-off S1 merge.
python -m cascade.evaluate run --formal --stage1-id "$PI1_ID" --step 0 --model runs/stage1/merged --output-dir runs/eval/stage1
python -m cascade.evaluate run --formal --stage1-id "$PI1_ID" --step 16 --model runs/stage1/merged \
  --adapter runs/stage2/checkpoint-16 --benchmarks math500 ifeval \
  --baseline-summary runs/eval/stage1/summary.json --output-dir runs/eval/stage2-step16
```

Pass the initial Qwen snapshot to measure pre-S1 accuracy, the standalone merged S1 model to evaluate S1, and the same merged S1 model with a fresh stage-2 adapter to evaluate stage 2. The example evaluates the two benchmarks required at step zero and every 16 updates under the v2.1 cadence. Omit `--benchmarks` for the full panel at the planned checkpoints. Use new output directories. Use `--limit 5 --max-new-tokens 128` for a short GPU smoke test. For models whose templates need different thinking controls, provide a local non-thinking Jinja template through `--chat-template`.

## Accuracy protocol

Every completion uses one user message, the model's chat template with `enable_thinking=False`, temperature zero, and up to 2,048 new tokens. The native Qwen3 template inserts an empty thinking block into the prefix. vLLM stops at the model's EOS token IDs.

| Benchmark | Rows | Scoring |
| --- | ---: | --- |
| IFEval | 541 | Official Google prompt-level strict accuracy with raw benchmark prompts. |
| IFBench | 300 | Official AllenAI prompt-level strict accuracy with raw benchmark prompts. |
| MATH-500 | 500 | Symbolic comparison through `cascade.rewards.score_math` on the final boxed answer. |
| GSM8K | 1,319 | Exact numeric equality with the official main test split's answer. The response must contain a `#### <number>` line. |
| MMLU-Redux | 300 | Exact choice accuracy on ten items annotated `ok` per subject. The subset uses the pinned source order, sorted subject names, and Python 3.11 sampling with seed 20261211. |

`traces.jsonl` records IDs, prompts, responses, scoring targets or instruction metadata, token counts, stop reasons, and per-instruction decisions for IFEval and IFBench. `summary.json` includes accuracy and sample counts, as well as instruction-level strict accuracy for the two IF benchmarks. The panel averages the selected benchmarks equally. With a matching `--baseline-summary`, it reports per-benchmark baseline-minus-current drops and their mean and worst values as fractions.

## Forward KL

Freeze the content ID in the reload report after the S1 merge. Keep the report, both drift measures, adapter identity, step-zero evaluation and base files together. The same frozen ID is required for all downstream checkpoints. A diagnostic invocation without `--formal` cannot stand in for a formal panel.

```sh
python -m cascade.kl sample --formal --stage1-id "$PI1_ID" --model runs/stage1/merged \
  --domains math if --output-dir runs/kl/reference
python -m cascade.kl score --formal --stage1-id "$PI1_ID" --reference-dir runs/kl/reference \
  --step 0 --domains math if --output-dir runs/kl/step0
python -m cascade.kl score --formal --stage1-id "$PI1_ID" --reference-dir runs/kl/reference \
  --step 16 --current-adapter runs/stage2/checkpoint-16 --domains math if --output-dir runs/kl/step16
```

The v3 bank contains 256 fixed unique prompts per domain and four samples per prompt at T=1, top_p=1, top_k=-1. It pins both holdout file hashes, all token IDs, row identity and per-prompt request seeds. Preserve the two source files at their recorded paths. Formal scoring checks all 2,048 responses and the checkpoint join even if only one domain will be scored. A legacy or truncated bank can only be diagnostic.

Score math (primary) and IF (secondary) every 16 steps. For I1 only, if incremental IF cost exceeds 8 A100 hours or threatens December 18, a registered `--if-savings decision.json` permits explicit `--domains math` at nonessential steps. Record stage I1, stage1_id, extra_if_hours or deadline_risk, and matched_steps covering both brackets of all gain crossings. Step 0, 48, 96, 144 and all matched_steps always require both. Keep every grid checkpoint for exact backfill after gains become known. Log the decision hash and distinguish i1_savings from dual. Keep diagnostics separate.

Each phase reports seconds, active tokens, PyTorch peak allocated and reserved bytes, and used device memory at phase end. Shared loading is separate. Use external device sampling for non-PyTorch peaks. The bank has up to 2,097,152 generated tokens per domain. Estimate incremental I1 IF seconds as measured IF build time plus IF seconds per score times the scored checkpoints, counting shared step zero only once. For 16 runs there are 144 downstream panels plus one reference. At 14 runs there are 126 plus one. No IF cost was measured in the IF8 training allocation.

Transformers loads one merged stage-1 model and evaluates it with the stage-2 adapter disabled and enabled. It teacher-forces the cached token sequence in one prefill per policy, excludes prompt positions, and projects response positions in chunks of 128 by default. Each position uses both full-vocabulary distributions in float32. The primary H2 metric, `forward_kl_nats_per_active_token`, is the sum of forward KL across all generated response positions divided by their total count, separately for each domain. A sampled EOS contributes one active position. A length-limited response contributes the tokens generated before the limit. The summary also reports `forward_kl_nats_per_response`, using the same sum divided by response count. Traces carry the individual token values and response sums.

For an identity check, run the scoring command with no current adapter. Both policies then use the merged stage‑1 model and every exact KL should be zero.

The CPU tests cover identity, a positive analytic KL, both KL aggregations on unequal response lengths, and a local Qwen3 checkpoint with a real PEFT adapter. To also test the official benchmark bundle and an existing Qwen3 tokenizer, pass both local paths through the environment.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0
python -m pip install pytest transformers==4.52.4 jinja2==3.1.6 peft==0.15.2 accelerate==1.7.0
CASCADE_EVAL_TEST_ASSETS=artifacts/raw/eval CASCADE_EVAL_TEST_MODEL=/path/to/local/qwen3 \
  python -m pytest -q tests/test_eval.py tests/test_eval_kl.py tests/test_kl_formal.py
```
