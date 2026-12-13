# Launch decisions after v2.1 review d197fb2

2026-12-11. This note resolves the following open choices before observing v2 outcomes. It does not authorize the full training or evaluation campaigns.

## 8B comparison

Pin the [NVIDIA evaluation implementation](https://huggingface.co/nvidia/Nemotron-Cascade-8B/blob/276a779fe0c1fe2d63a68fd573fec7b4b0a1907e/evaluation/inference.py) and [sample launcher](https://huggingface.co/nvidia/Nemotron-Cascade-8B/blob/276a779fe0c1fe2d63a68fd573fec7b4b0a1907e/evaluation/run.sh). The [paper](https://arxiv.org/html/2512.13607v2) reports non-thinking strict-prompt avg@8 on the unified model. Its reasoning-task decoding statement does not uniquely establish IF-specific sampling settings. The sample launcher is also not an IF-specific manifest.

Use raw IFEval prompts as single user messages with no added system message. Use checkpoint tokenizer, add_generation_prompt=True, enable_thinking=False. Verify rendered prefix and special tokens before generating. Set temperature 0.6, top_p 0.95, disabled top-k, no custom stop strings, native EOS, 32,768 context including prompt, max new tokens limited by remaining context. Record truncation and all resolved decoding defaults. Mirror NVIDIA output handling for end markers and closing think tag, save raw outputs for audit. Compare all stages with identical settings, eight independent sample passes with seeds 1101 through 1108, then average per prompt. Do not switch configs to minimize disagreement. Record each stage revision and tokenizer hash. Report as an approximate protocol replication. Time a deterministic 32-prompt subset first, selected by ascending SHA-256 of UTF-8 decimal prompt key. Do not reuse timing samples for scoring. Include all 17,312 generations plus greedy, startup, evaluation, full filter, provisioning and G3 rerun in budget before full launch.

## G0 and pilot

G0 must show two complete waves with each group of eight responses entirely within one optimizer update, with no per-response shuffling across groups. Use realized traces. Verify the v2.1 DAPO invariance and reference tests. Record KL sum and active token count, use their ratio for H2. No S1 launch until measured capacity, data yield and total elapsed budget have been reconciled.

For planning S1 use b chosen by G0 as the largest of 8, 16, 32 meeting both k endpoints on one A100 with 10% VRAM headroom, group trace and projected total budget. If none passes, return for redesign. Freeze the realized b before launching. Proposed S1 uses k=1, 96 updates, seed 100, r64, eight completions per prompt, 2,048 new tokens, LR 1e-5 with linear warmup over ten updates then constant. Confirm time and optimizer stability on diagnostics before locking these provisional values. Score only the merged endpoint for the +5 gate. Do not select an S1 checkpoint on test scores.

At P1 step 48 advance to the planned study when both arms have mean MATH-500 gain at least three points over S1 across seeds 101 and 102, all four runs complete without collapse, and the budget permits. This overrides the earlier positive-gain rule. The IF loss threshold is a descriptive signal only. A small loss does not cancel the main comparison. Otherwise pause for diagnosis. No automatic fallback or claim of equivalence.

## Failure and analysis

For math RL define r_t as the arithmetic mean of raw binary math rewards over all responses consumed at update t, before normalization. Use the trailing eight-update mean m_t starting at t=8. Flag collapse at the first t with 20 consecutive defined values m_j strictly below half their own previous running peak max(m_8,...,m_{j-1}), requiring a positive peak. The first eligible j is 9. Never reset the peak. An all-zero run fails the gain check but is not a peak-based collapse. A crash without recovery, nonfinite training state or missing required data is a separate failure. Deduplicate exact resumed steps and reject conflicting duplicates. Always report failure, collapse and insufficient gain separately. R repeats contribute at their actual updates. I2 uses bias-corrected per-token KL, preferably the native flag, with a tested equivalent required if unsupported. I2 uses paired differences for seeds 1 and 2 only.

For prompt uncertainty hold the MATH-derived matching weights fixed and resample common IF prompt IDs synchronously within seed (10,000 replicates, seed 20261211, percentile 95% interval). Retain paired seed inference separately. Treat unknown bootstrap eligibility, nonfinite values and zero-variance regressions explicitly.
