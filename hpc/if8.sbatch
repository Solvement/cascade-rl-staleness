#!/usr/bin/env bash
#SBATCH --account=cs_gy_6923-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --open-mode=append
#SBATCH --output=logs/%j.out
set -euo pipefail
echo "IF8 batch job=$SLURM_JOB_ID node=$(hostname) restart=${SLURM_RESTART_COUNT:-0} $(date -u)"
python3 -u hpc/if8_guard.py gate
export OMP_NUM_THREADS=4 VLLM_NO_USAGE_STATS=1
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
bash hpc/container.sh gpu python -u -m hpc.if8_batch
