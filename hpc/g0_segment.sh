#!/usr/bin/env bash
# This segment never invokes the full filter, S1 or scored B0.
set -euo pipefail
end=${1:?GPU end epoch}
[[ $end =~ ^[0-9]+$ && ${SLURM_RESTART_COUNT:-0} == 0 ]] || exit 2
base=runs/g0-${SLURM_JOB_ID:?}
model=runs/diagnostic-merged
mkdir "$base"
mark() { echo "$(date -u +%FT%TZ) $* left=$((end-$(date +%s)))" | tee -a "$base/stages.log"; }
trap 'mark "Exit rc=$?"' EXIT
mark "Container entered job=$SLURM_JOB_ID"
python -u hpc/probe_cuda.py
export BATCH=8
failed=0
stage() {
    local name=$1 need=$2 available rc=0
    shift 2
    available=$((end-$(date +%s)-100))
    if (( available < need )); then
        mark "Insufficient time for $name need=$need"
        return 75
    fi
    mark "Begin $name"
    timeout --kill-after=30s "${available}s" "$@" || rc=$?
    mark "End $name rc=$rc"
    return "$rc"
}

need=900
for k in 1 8; do
    started=$(date +%s)
    if ! stage "k$k" "$need" bash hpc/g0.sh "$model" "$k"; then
        failed=1
        break
    fi
    duration=$(($(date +%s)-started))
    if (( duration+120 > need )); then need=$((duration+120)); fi
    peer=()
    if (( k == 8 )); then peer=(--peer "$base/k1/metrics.jsonl"); fi
    run="$base/k$k"
    if [[ $(wc -l < "$run/metrics.jsonl") != 16 || ! -d $run/checkpoint-16 ]] ||
        ! python hpc/summarize.py "$run/metrics.jsonl" --k "$k" --batch 8 \
            --samples "$run/reward_samples.jsonl" "${peer[@]}" > "$run/summary.tmp"; then
        mark "Audit failed k=$k"
        failed=1
        break
    fi
    mv "$run/summary.tmp" "$run/summary.json"
    mark "Audit passed k=$k"
done
if [[ -s $base/k8/summary.json ]]; then
    stage eval 480 bash hpc/eval_smoke.sh "$model" "$base/k8/checkpoint-16" "$base/eval-diagnostic" || failed=1
fi
stage timing 960 timeout --kill-after=30s 15m python -m cascade.b0 time \
    --output-dir "runs/b0-time-$SLURM_JOB_ID" || failed=1
exit "$failed"
