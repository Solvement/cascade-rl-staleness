#!/usr/bin/env bash
#SBATCH --account=cs_gy_6923-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%j.out
set -euo pipefail
echo "Job $SLURM_JOB_ID $SLURM_JOB_NAME node=$(hostname) restarts=${SLURM_RESTART_COUNT:-0} $(date -u)"
if [[ -n ${CASCADE_ATTEMPT:-} ]]; then
    python3 -m cascade.continuity batch
fi
if [[ $SLURM_JOB_NAME == E0-diagnostics && ${SLURM_RESTART_COUNT:-0} != 0 ]]; then
    echo "Refusing a restarted G0 allocation before device or container startup" >&2
    exit 2
fi
if [[ ${1:-} == segment ]]; then
    [[ $SLURM_JOB_NAME == E0-diagnostics && $# == 1 ]] || exit 2
    limit=$(python3 hpc/g0_segment.py gate)
    [[ $limit =~ ^[0-9]+$ ]] || exit 2
    echo "Verified independent CPU guard. GPU end epoch=$limit"
    set -- bash hpc/g0_segment.sh "$limit"
fi
printf 'Command: %q ' "$1"; printf '%q ' "${@:2}"; echo
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader,nounits \
    -l 1 >> "logs/$SLURM_JOB_ID.gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
export OMP_NUM_THREADS=4 VLLM_NO_USAGE_STATS=1
rc=0
bash hpc/container.sh gpu "$@" || rc=$?
if [[ -n ${CASCADE_ATTEMPT:-} ]]; then
    python3 -m cascade.continuity exit "$rc"
fi
exit "$rc"
