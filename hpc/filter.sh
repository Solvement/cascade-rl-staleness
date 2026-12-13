#!/usr/bin/env bash
# Inside the GPU container. Optional argument: cumulative pilot size.
set -euo pipefail
model=$(bash hpc/qwen.sh)
extra=()
if [[ $# -eq 1 ]]; then extra=(--limit "$1"); fi
python -m cascade.filter_math --model "$model" --data data/math_train.jsonl \
  --output data/math_filtered.jsonl --batch-size 64 "${extra[@]}"
