# Decision record: IFEval letter keys and twin evaluation (2026-12-13)

Status: owner decisions, 2026-12-13. Folded into PLAN v2.3 §3 and §5.2.

## 1. IFEval scorer, keys 1122 and 1129

Sources: item 6 e432 and e433; Google review review-plan-rl c3f431e (`docs/reviews/ifeval-4f8b1d34-letter-frequency-review.md`).

Fact: in the pinned Google checker 4f8b1d34, keys 1122 (`#`) and 1129 (`!`) swap the punctuation for a random letter at each scoring. The original letters and random state were not saved and cannot be restored.

Decision:
1. Use one frozen Google checker, files unchanged.
2. The letter for keys 1122 and 1129 is set by a pre-registered, result-independent fixed random input. Write it into the scoring config and hash it.
3. Rescore all models on their original responses: B0, base 76450, S1/pi_1 and all later Qwen runs.
4. Keep the original exports and verdicts.
5. Diagnostics: all 26 x 26 letter combinations, with each key sharing one letter across models; recompute paired differences and gate flips. Add a literal-punctuation diagnostic.
6. No resampling of outputs. No dropping prompts. No score selection.

Bounds: 1/541 = 0.185 pp per prompt; <= 0.370 pp per model; <= 0.739 pp on a two-model difference. Sharing the letter removes independent-draw variance. It does not guarantee no bias or no boundary flip.

## 2. Twin evaluation (76564)

Sources: item 6 e401, e402, e433.

Fact: Full-1 and Full-2 used a 96-step schedule but ended at step 16; only steps 8 and 16 were saved.

Decision: evaluate the existing step-16 checkpoints of Full-1 and Full-2 instead of step 96. Report early divergence only. Diagnostic only. No new training.
