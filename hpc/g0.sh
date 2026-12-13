#!/usr/bin/env bash
# Run both endpoints in one allocation, reusing the read-only container.
set -euo pipefail
model=${1:?Expected a merged diagnostic model}
batch=${BATCH:-8}
[[ $batch =~ ^(8|16|32)$ && -f "$model/merge.json" ]] || exit 2
base=runs/g0-${SLURM_JOB_ID:?}
if [[ $# == 2 ]]; then
    [[ $2 =~ ^(1|8)$ && -d $base && ! -e $base/k$2 ]] || exit 2
    arms=("$2")
else
    mkdir "$base"
    arms=(1 8)
fi
for k in "${arms[@]}"; do
    echo "Begin k=$k $(date -u)"
    torchrun --standalone --nproc_per_node=1 -m cascade.train --data data/math_train.jsonl \
        --domain math --stage G0 --output "$base/k$k" --seed 42 --k "$k" --steps 16 --beta 0 \
        --save-steps 8 --batch "$batch" --microbatch 2 --length 2048 --learning-rate 1e-5 \
        --vllm-memory 0.30 --model "$model"
    echo "End k=$k $(date -u)"
done
if [[ $# == 2 ]]; then exit 0; fi
bash hpc/eval_smoke.sh "$model" "$base/k8/checkpoint-16" "$base/eval-diagnostic"
