# Decision record: IFEval letter keys and twin evaluation (2026-12-13)

Status: owner decisions, 2026-12-13. Folded into PLAN v2.3 §3 and §5.2.

## 1. IFEval scorer, keys 1122 and 1129

Sources: item 6 e432, e433, e440, e443; Google reviews review-plan-rl c3f431e (`docs/reviews/ifeval-4f8b1d34-letter-frequency-review.md`) and 463aad7 (`docs/reviews/ifeval-e440-twin-4fd8e59-review.md`).

Fact: in the pinned Google checker 4f8b1d34, keys 1122 (`#`) and 1129 (`!`) swap the punctuation for a random letter at each scoring. The original letters and random state were not saved and cannot be restored.

Decision:
1. Use one frozen Google checker, files unchanged.
2. The letter for keys 1122 and 1129 is set by a pre-registered, result-independent fixed random input. Write it into the scoring config and hash it.
3. Rescore all models on their original responses: B0, base 76450, S1/pi_1 and all later Qwen runs.
4. Keep the original exports and verdicts.
5. Diagnostics: all 26 x 26 letter combinations, with each key sharing one letter across models; recompute paired differences and gate flips. Add a literal-punctuation diagnostic.
6. No resampling of outputs. No dropping prompts. No score selection.

Seed formula (e432 rule, e440 approval, e443; checked in 463aad7):
- Input per key: `4f8b1d34ffe4f6440b4ed5a14af16b22699e8546|<decimal key>`, 45 ASCII bytes, no newline.
- Seed: the 32 SHA-256 digest bytes as an unsigned big-endian integer.
- Draw: fresh, isolated Python random state per key; first `choice` from `list(string.ascii_letters)`; then `lower()`.
- 1122 (prompt 20, instruction 2): digest a79b6f3121155483a6e5ffde4d84352990a0d75856f252ee6faa407982e016ae, letter `t`.
- 1129 (prompt 23, instruction 1): digest 3312a0b697ae7bc6a3d075b010769d93dfb1167688416ca56ba382a7f642d65f, raw `V`, letter `v`.
- Shared across all models, stages, seeds, repeated samples and shards. 676 combinations confirmed for the diagnostics.

Sealed files (research side, outside engineering and this repo):
- `ifeval-letters-pending.md` (e432 rule document): SHA-256 e4ca5ed25d2b69d2568be3a3746f48d328ceab14fd76da7a7a5131df583f8af8.
- `ifeval-e440-draws.json` (draw record): SHA-256 ee72239b9c2178ec7df32f87d6d1d5e1bf1100d3609addceb4d5842f1ec58686.

Scope: B0, base 76450, S1/pi_1, all later Qwen runs, and both 76564 checkpoint-16 twins (same scorer version, diagnostic only, isolated from formal results).

S1 gate: net gain of at least 28 of the same 541 prompts under the same scorer version (28/541 = 5.176 pp).

Open (engineering measurements, not passed): production runtime, frozen checker bytes and both draws verified on site; scoring-config hash in the eval contract; rescoring of base 76450 and all other records.

Bounds: 1/541 = 0.185 pp per prompt; <= 0.370 pp per model; <= 0.739 pp on a two-model difference. Sharing the letter removes independent-draw variance. It does not guarantee no bias or no boundary flip.

## 2. Twin evaluation (76564)

Sources: item 6 e401, e402, e433.

Fact: Full-1 and Full-2 used a 96-step schedule but ended at step 16; only steps 8 and 16 were saved.

Decision: evaluate the existing step-16 checkpoints of Full-1 and Full-2 instead of step 96, both with the same frozen scorer version (letters t/v), through the non-formal diagnostic path, isolated from formal results. Report early divergence only. Diagnostic only. No new training.
