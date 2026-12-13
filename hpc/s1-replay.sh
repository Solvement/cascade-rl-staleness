#!/usr/bin/env bash
# Independent pre-P1 diagnostic. Never append to the production run.
set -euo pipefail
base=$(bash hpc/qwen.sh)
src=runs/v22-S1-k1-s100-b8
dst=runs/diagnostic-s1-76343-resume8
test -s "$src/checkpoint-16/cascade_rollout.pt"
if [[ ! -e $dst ]]; then
    mkdir "$dst"
    cp -r "$src/checkpoint-8" "$dst/"
    cp runs/S1-76343-first8/{metrics,reward_samples}.jsonl "$dst/"
    (cd "$src/checkpoint-8"; sha256sum *.*) > "$dst/source.sha256"
    (cd "$dst/checkpoint-8"; sha256sum -c ../source.sha256)
fi
test -s "$dst/source.sha256"
if [[ ! -s $dst/checkpoint-16/cascade_rollout.pt ]]; then
    torchrun --standalone --nproc_per_node=1 -m cascade.train --data data/if_train.jsonl \
      --domain if --stage S1 --output "$dst" --seed 100 --k 1 --steps 16 --beta 0 \
      --save-steps 8 --batch 8 --microbatch 2 --length 2048 --learning-rate 1e-5 \
      --vllm-memory 0.30 --model "$base" --resume
fi
python -m hpc.check_resume "$src" "$dst"
if [[ ! -e runs/eval-base-ifeval ]]; then
    python -m cascade.evaluate run --model "$base" --benchmarks ifeval --output-dir runs/eval-base-ifeval
fi
test -s runs/eval-base-ifeval/summary.json
