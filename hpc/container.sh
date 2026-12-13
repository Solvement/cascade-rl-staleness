#!/usr/bin/env bash
# Usage from the scratch checkout: bash hpc/container.sh setup|cpu|gpu CMD ...
set -euo pipefail
mode=$1
shift
sif=${SIF_IMAGE:-/share/apps/images/cuda12.6.2-cudnn9.5.0-devel-ubuntu24.04.1.sif}
root=$(pwd -P)
export SCRATCH_DIR="$root"
export XDG_CACHE_HOME="$root/.cache" TMPDIR="$root/tmp" NLTK_DATA="$root/nltk_data"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export VLLM_USE_V1=0 HF_HUB_DISABLE_XET=1
export HF_HOME="$XDG_CACHE_HOME/huggingface" TORCH_HOME="$XDG_CACHE_HOME/torch"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
mkdir -p logs runs data "$TMPDIR" "$NLTK_DATA" "$XDG_CACHE_HOME"
options=(--bind "$root" --pwd "$root")
mount=ro
case "$mode" in
  setup)
    [[ $SLURM_JOB_PARTITION == n2c48m24 ]] || exit 2
    mount=rw ;;
  cpu) ;;
  gpu)
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
    options+=(--nv) ;;
  *) exit 2 ;;
esac
exec singularity exec "${options[@]}" --overlay "$root/env.ext3:$mount" "$sif" \
    bash -ec 'source /ext3/env.sh; exec "$@"' bash "$@"
