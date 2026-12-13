#!/usr/bin/env bash
# Keep independent diagnostics on a single allocation to limit cloud startup costs.
# Pass one or more of: train timing filter. Only run in a fresh allocation.
set -euo pipefail
[[ $# -gt 0 && ${SLURM_RESTART_COUNT:-0} == 0 ]] || exit 2
for task in "$@"; do
    [[ $task =~ ^(train|timing|filter)$ ]] || exit 2
done
echo "Container entered job=${SLURM_JOB_ID:?} $(date -u)"
# A separate process releases the CUDA context before torchrun or vLLM starts.
python -u hpc/probe_cuda.py
failed=0
for task in "$@"; do
    echo "Start $task $(date -u)"
    rc=0
    case "$task" in
        train)
            BATCH=8 bash hpc/g0.sh runs/diagnostic-merged || rc=$? ;;
        timing)
            timeout --kill-after=30s 15m python -m cascade.b0 time \
                --output-dir "runs/b0-time-$SLURM_JOB_ID" || rc=$? ;;
        filter)
            bash hpc/filter.sh || rc=$? ;;
    esac
    echo "End $task rc=$rc $(date -u)"
    if (( rc )); then failed=1; fi
done
exit "$failed"
