#!/usr/bin/env bash
# The cache root matches container.sh on both CPU and GPU. Never follow a moving refs/main.
set -eu
revision=$(awk -F'"' '/"revision":/ {print $4}' cascade/qwen3.json)
[[ $revision =~ ^[a-f0-9]{40}$ ]]
printf '%s/.cache/huggingface/hub/models--Qwen--Qwen3-1.7B/snapshots/%s\n' "$(pwd -P)" "$revision"
