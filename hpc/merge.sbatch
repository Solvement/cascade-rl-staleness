#!/usr/bin/env bash
#SBATCH --account=cs_gy_6923-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=12
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=20G
#SBATCH --time=00:40:00
#SBATCH --output=logs/%j.out
set -euo pipefail
export OMP_NUM_THREADS=10 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
source_model=$(bash hpc/qwen.sh)
bash hpc/container.sh cpu python -m cascade.merge --source "$source_model" --adapter "$1" --output "$2"
