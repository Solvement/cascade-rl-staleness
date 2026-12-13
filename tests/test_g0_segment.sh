#!/usr/bin/env bash
# Test the real two-arm shell path without Slurm, CUDA or model weights.
set -euo pipefail
root=$(pwd -P)
sandbox=$(mktemp -d)
cd "$sandbox"
trap 'cd "$root"; rm -rf -- "$sandbox"' EXIT
mkdir -p runs/diagnostic-merged hpc
cp "$root/hpc/g0.sh" hpc/
touch runs/diagnostic-merged/merge.json
echo 'echo "evaluated $*" >> calls' > hpc/eval_smoke.sh
python() {
    echo "python $*" >> calls
    if [[ $1 == hpc/summarize.py ]]; then echo '{}'; fi
}
torchrun() {
    echo "training $*" >> calls
    [[ $* == *"--batch 8 --microbatch 2 --length 2048"* && $* == *"--steps 16 --beta 0"* ]]
    [[ ${FAIL:-0} == 0 ]] || return 7
    while [[ $1 != --output ]]; do shift; done
    mkdir -p "$2/checkpoint-16"
    seq 16 > "$2/metrics.jsonl"
}
timeout() { shift 2; "$@"; }
export -f python torchrun timeout
run() { bash "$root/hpc/g0_segment.sh" "$(($(date +%s)+$1))"; }
SLURM_JOB_ID=100 run 3600
[[ $(grep -c '^training' calls) == 2 ]]
grep -q -- '--k 1 --steps 16' calls
grep -q -- '--k 8 --steps 16' calls
grep -q -- '--peer runs/g0-100/k1/metrics.jsonl' calls
grep -q 'evaluated .*k8/checkpoint-16' calls
grep -q 'cascade.b0 time --output-dir runs/b0-time-100' calls
! grep -q 'filter' calls
: > calls
if SLURM_JOB_ID=101 run 300; then exit 1; fi
[[ $(wc -l < calls) == 1 ]]
grep -q 'Insufficient time' runs/g0-101/stages.log
: > calls
if FAIL=1 SLURM_JOB_ID=102 run 3600; then exit 1; fi
[[ $(grep -c '^training' calls) == 1 ]]
grep -q 'End k1 rc=7' runs/g0-102/stages.log
! grep -q evaluated calls
echo "Offline segment checks passed"
