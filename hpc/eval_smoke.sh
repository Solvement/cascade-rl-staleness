#!/usr/bin/env bash
# Run inside the GPU container via hpc/gpu.sbatch. Use a diagnostic merged
# policy and a fresh adapter trained on it, never treat these scores as S1.
set -euo pipefail
model=${1:?Standalone merged model}
adapter=${2:?Fresh adapter on that model}
out=${3:?New output directory}
mkdir "$out"
time python -m cascade.evaluate run --model "$model" --adapter "$adapter" --limit 2 \
    --max-new-tokens 128 --output-dir "$out/eval"
time python -m cascade.kl sample --model "$model" --num-prompts 2 \
    --max-new-tokens 128 --output-dir "$out/bank"
time python -m cascade.kl score --reference-dir "$out/bank" --output-dir "$out/self"
time python -m cascade.kl score --reference-dir "$out/bank" --current-adapter "$adapter" \
    --output-dir "$out/current"
