#!/usr/bin/env bash
#SBATCH --account=cs_gy_6923-2026fa
#SBATCH --job-name=p3-setup
#SBATCH --partition=n2c48m24
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=18G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%j.out
set -euo pipefail
[[ "$SLURM_JOB_PARTITION" == n2c48m24 ]]
if [[ ! -f env.ext3 ]]; then
    # Never change or mount the original Project2 overlay read-write.
    cp --sparse=always "${SCRATCH:-/scratch/$USER}/overlays/posttrain-env.ext3" "env.$SLURM_JOB_ID.tmp"
    mv -n "env.$SLURM_JOB_ID.tmp" env.ext3
fi
bash hpc/container.sh setup bash -ec '
    python -V
    python -m pip install --disable-pip-version-check -c hpc/burst-py311.lock -r requirements-core.txt -r requirements-eval.txt
    python -m pip check
    python -m pip list --format=freeze > logs/environment.txt
    python -m hpc.cache_model
    python -m nltk.downloader -d "$NLTK_DATA" punkt punkt_tab
    bash hpc/prepare.sh
' bash
