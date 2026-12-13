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
# After source and recovery approval, check the single-task S1 gate first.
python -m cascade.evaluate run --formal --stage1-id "$PI1_ID" --step 0 --model runs/stage1/merged \
  --panel-role s1_gate --benchmarks ifeval --output-dir runs/eval/gate
# Only after passing the gate, reuse its verified responses in the complete step-zero panel.
python -m cascade.evaluate run --formal --stage1-id "$PI1_ID" --step 0 --model runs/stage1/merged \
  --reuse-panel runs/eval/gate --output-dir runs/eval/stage1
python -m cascade.evaluate run --formal --stage1-id "$PI1_ID" --step 16 --model runs/stage1/merged \
  --adapter runs/stage2/checkpoint-16 --benchmarks math500 ifeval \
  --baseline-summary runs/eval/stage1/summary.json --output-dir runs/eval/stage2-step16
```

The original Qwen snapshot is a separate pre-S1 baseline. For subsequent formal measurements provide `CASCADE_S1_SOURCE_ID_FILE`, `CASCADE_S1_SOURCE_ID` and `CASCADE_S1_RUN` as described in [the production record](g0/production.md). PI1_ID is the reloaded content ID. The source ID binds the specific execution behind those weights. Preserve the entire attempt history before measuring the first valid replacement. Stop at fewer than 400/541 strict passes.

PLAN 6cb8c87 defines the following scopes. The 8B comparison in the launch contract has its own producer and decoding settings.

| Scope in summary.json | Required tasks | Use |
| --- | --- | --- |
| s1_gate | IFEval | Explicit single-task gate at step zero only. Cannot serve as an analysis baseline. |
| core | IFEval and MATH-500 | Interior 16-update grid points. |
| full | All five | Step zero, endpoints (48 for P1, 144 for I1/I2/R) and both brackets of gain crossings. Use `--panel-role matched` for a matched point. |
| partial | A proper subset | Use `--formal --panel-role partial` for disjoint batches of whole benchmarks. The output carries provenance and `formal=false`. |
| diagnostic | Any | Omit `--formal` for smoke tests, limits and alternative templates. |

Only a full panel has `panel_complete=true`. To complete a core or staged evaluation, use a fresh directory with the same model, step and adapter and repeat `--reuse-panel DIR` once per saved subset. The assembler rejects overlap and mixed inputs, checks trace hashes and replays scoring against the pinned roster. Only missing tasks incur inference. Keep the original shard timings separately. Read secondary results only after decisions are locked. `cascade/formal_panel.json` pins the five revisions, byte hashes, counts, official checker files, native template, greedy decoding seed 42, batch 64, 4096 context and 2048 generation cap. The step-zero comparison and all descendants must use the same inputs.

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

Score math (primary) and IF (secondary) every 16 steps. Under v2.3 only a documented December 18 deadline risk permits an I1 `--if-savings decision.json` with explicit `--domains math` at nonessential steps. Record stage I1, stage1_id, deadline_risk set to true and matched_steps covering both brackets of all gain crossings. Step 0, 48, 96, 144 and all matched_steps always require both. Keep every grid checkpoint for exact backfill. Log the decision hash and distinguish i1_savings from dual.

The same independently rechecked `s1_source_id` appears at the top level of eval summary, KL reference and score summary, the math run and the real protocol. It participates in the protocol ID. Historical synthetic records retain their original hash and cannot train. For each domain, `reference.json.domain_banks[domain]` binds domain, model_id, s1_source_id, holdout_sha256, responses, rows_sha256 and token_sha256. Filter the original ordered JSONL by domain and hash the full JSON list for rows_sha256. For token_sha256 project each selected row to [domain, source_row, sample, prompt_token_ids, response_token_ids] first. Compute bank_id from the binding before adding bank_id itself. These digests use SHA-256 of Python JSON with sorted keys, default ASCII escaping and separators comma and colon. The raw shared JSONL keeps its own byte digest. Each scored domain reports its own bank_id, domain and source. Check both bindings before any scoring, including savings mode.

For the optional CPU cross-check, set `CASCADE_ANALYSIS_ROOT` to the parent of a local extraction of `00ca452:analysis` and `CASCADE_ANALYSIS_PYTHON` to a Python with its dependencies. Set `CASCADE_KL_TEST_HOLDOUTS` to the pinned data directory and `CASCADE_EVAL_TEST_ASSETS` to the prepared assets. Run `tests/test_eval_contract.py`, `tests/test_kl_formal.py` and `tests/test_protocol.py`. The consumer checks generated synthetic scores against real rosters and the producer independently verifies each domain binding. No model runs or real scores are involved.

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
