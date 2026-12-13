#!/usr/bin/env bash
# One isolated allocation, three fresh processes. No production trace is a source.
set -euo pipefail
dst=runs/twins
base=$(bash hpc/qwen.sh)
mkdir "$dst"
echo "Diagnostic only. 96-step schedule, terminate at 16." > "$dst/DIAGNOSTIC"
# Validate teardown in a fresh process in this same allocation. No samples,
# gradients, or writes to any arm. Never spend 16 updates on a known bad exit.
torchrun --standalone --nproc_per_node=1 -m hpc.v0_lifetime "$base"
echo "$(date -u +%FT%TZ) lifecycle rc=0"
run() {
    local name=$1
    shift
    echo "$(date -u +%FT%TZ) begin $name"
    torchrun --standalone --nproc_per_node=1 -m hpc.resume_probe --data data/if_train.jsonl \
        --domain if --stage S1 --output "$dst/$name" --seed 100 --k 1 --steps 16 --beta 0 \
        --save-steps 8 --batch 8 --microbatch 2 --length 2048 --learning-rate 1e-5 \
        --vllm-memory 0.30 --model "$base" "$@"
    echo "$(date -u +%FT%TZ) rc=0 $name"
    python -m hpc.twin_check "$dst" "$name"
}
run Full-1
run Full-2
mkdir "$dst/Resume-8"
cp -r "$dst/Full-1/checkpoint-8" "$dst/Resume-8/"
(cd "$dst/Resume-8/checkpoint-8"; sha256sum -c ../../Full-1/checkpoint-8.sha256)
head -n 8 "$dst/Full-1/metrics.jsonl" > "$dst/Resume-8/metrics.jsonl"
head -n 512 "$dst/Full-1/reward_samples.jsonl" > "$dst/Resume-8/reward_samples.jsonl"
run Resume-8 --resume
python -m hpc.twin_check "$dst" compare
