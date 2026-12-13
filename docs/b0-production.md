# B0 strict IFEval producer

**CPU validation only.** This implements section 3 of plan v2.1 at `d197fb2`, the launch contract at `4f16661`, and the B0 input to analysis at `d4b6be0`. It is an approximate protocol replication. The [G0 timing path](b0.md) still times 32 prompts on IFRL and discards verdicts. This producer accepts no imported response files. Every full run generates a new response for every eligible cell, including those 32 prompts.

## Fixed inputs

The [NVIDIA model card](https://huggingface.co/nvidia/Nemotron-Cascade-8B-Intermediate-ckpts) identifies the four stages. The [release tree](https://huggingface.co/nvidia/Nemotron-Cascade-8B-Intermediate-ckpts/tree/9b379bd8f8ecb1feb19825efefe319bd30d8a223) is one repository, `nvidia/Nemotron-Cascade-8B-Intermediate-ckpts`, at one immutable revision, `9b379bd8f8ecb1feb19825efefe319bd30d8a223`. Both the folder and revision identify a stage. The [pinned file map](../cascade/b0_pins.json) records the tokenizer, configuration, index and rendered input hashes, plus every shard size and SHA-256 from [Hub LFS metadata](https://huggingface.co/api/models/nvidia/Nemotron-Cascade-8B-Intermediate-ckpts/revision/9b379bd8f8ecb1feb19825efefe319bd30d8a223?blobs=true). The 14 weight entries are expected hashes only.

| Analysis stage | Exact folder | Shards | Maximum input tokens on 541 keys |
|---|---|---:|---:|
| SFT | Nemotron-Cascade-8B-SFT | 2 | 373 |
| RLHF | Nemotron-Cascade-8B-RLHF | 4 | 386 |
| IFRL | Nemotron-Cascade-8B-IFRL | 4 | 386 |
| MathRL | Nemotron-Cascade-8B-MathRL | 4 | 386 |

The [NVIDIA IFEval file](https://huggingface.co/nvidia/Nemotron-Cascade-8B/blob/276a779fe0c1fe2d63a68fd573fec7b4b0a1907e/evaluation/data/ifeval/input_data.jsonl) matches the ordered keys, prompts, instruction IDs and arguments in the Google bundle. The canonical ordered key list hashes to `608f0f28c87981be16c3808d5aaf2660b784aebe71e20d038f0a9f9576e3d16f`. The scorer checks the pinned [Google strict implementation](https://github.com/google-research/google-research/blob/4f8b1d34ffe4f6440b4ed5a14af16b22699e8546/instruction_following_eval/evaluation_lib.py), related modules and English NLTK data before scoring. Language detection uses seed zero.

## Native template and decoding

Each prompt is a single untouched user message with `add_generation_prompt=True` and `enable_thinking=False`. No caller-supplied system message is added. SFT inserts an empty thinking block after the assistant prefix. The other three templates supply their own default system text and append ` /no_think` to the user turn. The producer checks all 2,164 rendered prompts against the expected native strings and direct template tokenization, then checks the full request hashes. Live generation also verifies the engine tokenizer against these requests.

The [SFT generation file](https://huggingface.co/nvidia/Nemotron-Cascade-8B-Intermediate-ckpts/resolve/9b379bd8f8ecb1feb19825efefe319bd30d8a223/Nemotron-Cascade-8B-SFT/generation_config.json) has EOS 151643 and a 2,048-token default. Its tokenizer and model both use EOS 151645. The producer uses **tokenizer EOS 151645 only** for every stage. The [V0 engine](https://github.com/vllm-project/vllm/blob/v0.8.5/vllm/engine/llm_engine.py) can still [add EOS IDs](https://github.com/vllm-project/vllm/blob/v0.8.5/vllm/sampling_params.py) from the generation file even with `generation_config="vllm"`. The production command sets V0's generation fields to the native EOS, checks the engine preprocessor and checks the effective stop set on cloned parameters. This version-specific step has a CPU double test. Confirm it with real vLLM before relying on it.

- Sample passes use seeds 1101 through 1108 in order, one response per key per pass, temperature 0.6, top-p 0.95 and top-k disabled. These are local choices. The [example launcher](https://huggingface.co/nvidia/Nemotron-Cascade-8B/blob/276a779fe0c1fe2d63a68fd573fec7b4b0a1907e/evaluation/run.sh) does not specify an IFEval-only sampling protocol.
- Greedy uses a null seed, temperature zero, top-p 1 and disabled top-k. It has separate batch files and its own analysis section. The default export contains only sampled cells.
- Each request allows 32,768 tokens minus its own input length. No custom stop strings or IDs are added. Store the complete raw engine text, token IDs, stop and finish reasons, length flag, per-request settings and parsed checker input. Follow the [NVIDIA parser](https://huggingface.co/nvidia/Nemotron-Cascade-8B/blob/276a779fe0c1fe2d63a68fd573fec7b4b0a1907e/evaluation/inference.py) for end markers and the first closing thinking tag. Apply strict checking once to that parsed string. Export replays the checker on the saved input.
- Export one Boolean per instruction and the strict conjunction per prompt. The analysis reader averages eight decisions per key and handles paired comparisons and deviation flags. The producer never thresholds an average or mixes greedy into the sampled denominator.

## CPU preparation and verification

Use Python 3.11, the data requirements, Transformers 4.52.4 and Jinja2 3.1.6. Reuse the E0 eval assets in `artifacts/raw/eval` or prepare them first with `python -m cascade.evaluate prepare --skip-model`. The new producer's default root is `artifacts/raw/b0-scored`. Set `--assets-dir` and `--eval-assets` before the subcommand to override these paths.

```sh
python -m cascade.b0_production prepare
python -m cascade.b0_production dry-run
python -m cascade.b0_production mock --work-dir runs/b0-synthetic
python -m cascade.b0_production export --kind SYNTHETIC --work-dir runs/b0-synthetic --include-greedy --output-dir runs/b0-synthetic-export
```

Only `prepare` accesses the network. It fetches allowlisted small files at the pinned commits. Dry-run loads tokenizers and the strict checker with zero model loads or job submissions. The mock uses deterministic fake engine text and placeholder token IDs to exercise the full batch and scoring path. It has no model performance interpretation.

For the consumer integration test, extract the unmodified analysis reader into an empty local directory. No branch switch is needed.

```sh
mkdir -p artifacts/raw/b0-reader
git -c core.autocrlf=false archive -o artifacts/raw/b0-reader.tar d4b6be0 analysis
tar -xf artifacts/raw/b0-reader.tar -C artifacts/raw/b0-reader
CASCADE_B0_ANALYSIS=artifacts/raw/b0-reader CASCADE_B0_SCORED_ASSETS=artifacts/raw/b0-scored python -m pytest -q tests/test_b0_production.py
```

Local CPU verification passed all 21 producer tests with these assets. The unchanged reader at `d4b6be002297e16b4f74bbfd1bd376b25a35f1cb` accepted both synthetic exports. Sample-only had 17,312 cells and a null greedy section. Combined had 17,312 sampled and 2,164 separate greedy cells. A second mock pass reused all 19,476 cells. Negative tests exercised an interrupted write, mixed revisions and run IDs, duplicate cells, incorrect strict decisions, wrong EOS, partial publication and timing contamination. No weight files, live generations or jobs were used.

## Launch requirements and recovery

1. Obtain campaign approval after the separate 32-prompt G0 timing check and the compute budget review. Include all 17,312 sample and 2,164 greedy generations, startup, scoring, I/O, provisioning, filter and G3 reserve. This CPU work supplies no throughput estimate.
2. Stage each authorized folder under `artifacts/raw/b0-scored/models/9b379bd8f8ecb1feb19825efefe319bd30d8a223/` alongside its prepared small files. All weights total 65,526,067,248 bytes. Staging one stage's weights at a time is supported. Keep the four tokenizers and indices available throughout. Keep free disk for both the working traces and a complete export. The run command verifies each selected shard's size and digest before loading.
3. Use the pinned Linux [evaluation environment](../requirements-eval.txt), V0, one BF16 A100 40 GB model per process, and a filesystem supporting file locks, fsync and same-directory atomic rename. Confirm the 32,768-token KV capacity, effective stop IDs, actual tokenizer and resolved parameters on the real runtime. Real GPU behavior remains unverified.
4. After approval, run one stage at a time in separate processes sharing a fresh campaign directory. For example, the SFT invocation is `python -m cascade.b0_production run --stage SFT --mode both --work-dir runs/b0-live`. Repeat for RLHF, IFRL and MathRL. Separate `sample` and `greedy` invocations also work. There is no scheduler code.
5. Replay and publish using `python -m cascade.b0_production export --kind EXPERIMENT --work-dir runs/b0-live --include-greedy --output-dir runs/b0-export`. From the analysis checkout run `python -m analysis --b0 /absolute/path/to/runs/b0-export/campaign.json --output report.json`.

A single writer holds the campaign lock. The immutable protocol records the roster, stage files, versions and producer source hashes. Runtime settings and a unique run ID bind each cell to the campaign. Batches of at most 32 prompts are written to a pending file, flushed and atomically renamed. Reissue the same command after an interruption. It verifies all committed batches before loading a model and regenerates only missing batches. A failed write may leave one uncommitted batch to regenerate. A damaged committed batch, changed revision, mismatched kind, foreign file, duplicate key or different configuration stops the run. Preserve the original for investigation. Never merge work directories.

Publication requires a new destination outside the workspace of running batches. The exporter writes `campaign.json`, `prompts.json` and `traces.jsonl` into a temporary directory, records file digests and renames only after full requested coverage and strict replay. Sample-only publication ignores any separate greedy batches. Including greedy requires complete coverage. The reader needs the manifest and relative traces path. Keep the prompts and raw traces for audit.

## Greedy-only approval scope

The scheduling and scoring decision for IF8 authorizes offline preparation only.
See [standalone greedy acceptance](b0.md#standalone-greedy-acceptance-after-if8).
On a separately approved live run, retain stdout. Each invocation emits a
shared startup observation and then per-batch generate-and-score observations
with stage, seed, batch, counted tokens, seconds, peak framework allocation
and reservation, and device use at phase end. Reused cells add no generation
time. Keep an external device sampling log alongside these figures before
claiming total VRAM headroom. Synthetic campaigns have no GPU timings.
