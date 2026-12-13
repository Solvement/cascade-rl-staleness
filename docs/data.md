# E0 data and rewards

Run from the repository root with Python 3.11. On Burst, the setup job installs these pins through `requirements-eval.txt`.

```sh
python -m pip install -r requirements-data.txt
python -m cascade.evaluate prepare --skip-model --assets-dir artifacts/raw/eval
python -m cascade.data --out data --assets-dir artifacts/raw/eval
python -m unittest discover -s tests -p "test_data*.py" -v
```

| File | Rows | Purpose |
| --- | ---: | --- |
| `if_train.jsonl` | 14,514 | Stage 1 instruction-following RL |
| `math_train.jsonl` | 6,947 | Stage 2 candidates before four-sample filtering |
| `if_holdout.jsonl` | 256 | Held-out IF prompts for KL |
| `math_holdout.jsonl` | 256 | Held-out math prompts for KL |
| `if_validation.jsonl` | 200 | Held-out IF prompts for tuning |
| `math_validation.jsonl` | 200 | Held-out math prompts for tuning |

Every row has two string fields, `prompt` and `target`. Apply the model's user-message template at training or evaluation time. The generator strips no content from the IF prompt and appends a final-answer formatting request to each MATH problem.

## Sources and split

- IF uses the single-user prompts from AllenAI's RLVR-IFeval training shard. Its target is a JSON object encoded as a string. Null fields are removed. In the repeat-prompt constraint, the published label contains the instruction to repeat the request, so the generator removes that clause from the label to match the instruction shown to the model. [RLVR-IFeval pinned revision](https://huggingface.co/datasets/allenai/RLVR-IFeval/tree/47c03c73621c4aab2b824b7818681117d662770e)
- Math uses the training splits of all seven Hendrycks MATH subjects. The target is the content of the last boxed expression in the source solution. Four source rows lacked a usable box and 13 additional rows had gold that Math-Verify could not parse. [Hendrycks MATH pinned revision](https://huggingface.co/datasets/EleutherAI/hendrycks_math/tree/21a5633873b6a120296cce3e2df9d5550074f4a3)
- Before splitting either domain, the generator checks all candidate prompts against the prepared 541 IFEval, 300 IFBench, and 500 MATH-500 prompts. It verifies asset counts and hashes against the prepared manifest. [IFEval pinned revision](https://github.com/google-research/google-research/tree/4f8b1d34ffe4f6440b4ed5a14af16b22699e8546/instruction_following_eval) · [IFBench pinned revision](https://github.com/allenai/IFBench/tree/36e538d6c7fd293a810c662db36f2e359f87855d) · [MATH-500 pinned revision](https://huggingface.co/datasets/HuggingFaceH4/MATH-500/tree/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be)

Normalization removes the appended math formatting instruction, applies Unicode NFKC, removes whitespace, and case-folds. Exact normalized copies are excluded at any length. The near-match rule indexes unique five-character shingles. For pairs of at least 32 characters, it requires sharing at least 65% of the smaller shingle set and a sequence similarity ratio of at least 0.90, or exact containment of a normalized string at least 100 characters long. The thresholds detect textual overlap and can miss paraphrases or short edited prompts.

| Public benchmark | IF prompts excluded | Math prompts excluded |
| --- | ---: | ---: |
| IFEval | 0 | 0 |
| IFBench | 0 | 0 |
| MATH-500 | 0 | 77 |

All 77 exclusions were near matches. One math prompt matched two MATH-500 prompts, giving 78 matched pairs. The generator also collapses exact duplicate source prompts and drops conflicting targets. It sorts the remaining prompts by domain-specific SHA-256, reserves the first 256 for KL and the next 200 for validation, then writes the remaining prompts to training. Neither holdout is screened by reward.

The build records normalized SHA-256 prompt IDs in row order in `data/split_ids.json`. It verifies that the IDs are unique within each file and that all 15 cross-file intersections are empty. `data/dedup_report.json` records those intersection counts, benchmark revisions and checksums, every exclusion with its benchmark ID and match score, and split counts. The six JSONL paths and checksums are in [hpc/data.sha256](../hpc/data.sha256).

| Evidence file | SHA-256 |
| --- | --- |
| `split_ids.json` | `9e3453c11e6398742ec9ca241d07920971ccc8828d3cadadb38ac1c0bcc7187b` |
| `dedup_report.json` | `ebcc6c7ab8254281bd8ca2dc615875efae2cebd04731b8ba866472a3084a28e4` |

## Four-sample math filter

Run with the pinned Qwen3-1.7B snapshot in the Python 3.11 training environment with vLLM 0.8.5. Pass its local path as `MODEL_PATH`.

```sh
python -m cascade.filter_math --model "$MODEL_PATH" --data data/math_train.jsonl --output data/math_filtered.jsonl --limit 128
python -m cascade.filter_math --model "$MODEL_PATH" --data data/math_train.jsonl --output data/math_filtered.jsonl
```

The filter uses the non-thinking chat template and four completions per prompt with temperature 1.0, top-p 1.0, top-k disabled, repetition penalty 1.0, and a default budget of 2,048 generated tokens. The request seed is derived from the normalized prompt ID and the run seed. A row is eligible when exactly one, two, or three completions earn a reward. The filtered JSONL keeps eligible rows in input order.

A CPU pass with the pinned tokenizer confirmed that the longest of the 6,947 formatted training prompts has 1,680 tokens. All prompts fit the default 4,096-token context with the full generation budget.

Each completed batch commits to `math_filtered.state.sqlite3`. Rerunning with the same output path, input, model files, and sampling settings skips committed rows. `--limit` is a cumulative prefix, so removing it extends the same pilot. Keep the SQLite state when moving or resuming a run. The CLI can rebuild missing exports from committed state.

`math_filtered.decisions.jsonl` records normalized prompt IDs, input lines, the four rewards, and completion token counts. `math_filtered.summary.json` records the 0–4 pass histogram, eligible count, completion status, output hash, and generation and pipeline throughput. The throughput time covers committed batches and excludes model loading. GPU timing and the G0 threshold of 3,000 eligible rows require a completed GPU run.

## Verifier contracts

- `score_if(text, target)` returns `1.0` for a satisfied recorded constraint and `0.0` otherwise. Compatible constraints delegate to the IFEvalG checker vendored from Open Instruct, with local import paths. The adapter implements RLVR-specific forms such as exact counts, the spaced paragraph divider, multiple-choice options, and the exact repeat prefix. The reward checks the constraint only. A source prompt can combine an underlying request with a constraint that makes a useful answer difficult. English detection is heuristic on short text. [Open Instruct IFEvalG source](https://github.com/allenai/open-instruct/tree/2fb477bcb24267395764bebcaa453521ed1fa437/open_instruct/IFEvalG)
- `score_math(text, target)` compares the last LaTeX box to the unboxed gold using Math-Verify. A missing, empty, malformed, or unparseable final box scores zero. Expressions are limited to 512 characters. The verifier grades final-answer equivalence. Its five-second parse and verification timeouts use POSIX signals on the training process's main thread. The library's Windows timeout implementation is incompatible with process spawning, so the local Windows tests run with the library timeout disabled. [Math-Verify 0.9.0](https://pypi.org/project/math-verify/0.9.0/)

Both functions grade the text after the last closing `</think>` tag when present.

## Hand audit

[IF audit](audit/if_rewards.jsonl) exercises all 24 constraint labels. [Math audit](audit/math_rewards.jsonl) covers all seven MATH subjects, using level-1 problems. Each file records 50 manually authored completions, independent reasoning for the expected award, the observed score, and the dataset revision, shard, and zero-based source row. Each normalized prompt ID, split filename, and one-based split line points to the v2 data.

All 100 positive completions received `1.0`. The [IF controls](audit/if_controls.jsonl) and [math controls](audit/math_controls.jsonl) contain nine additional cases each. All 18 received `0.0`. These checks use manually authored fixtures. Model rollout quality remains to be measured at G0.
