#!/usr/bin/env bash
# Offline only. Exercise Slurm and process boundaries with shell doubles.
set -euo pipefail
root=$(pwd -P)
sandbox=$(mktemp -d)
cd "$sandbox"
trap 'rm -f -- count cancel gpu snapshot guard calls job logs/123.out; rmdir logs; cd "$root"; rmdir "$sandbox"' EXIT
mkdir logs
export USER=guard-test SLURM_JOB_ID=123 SLURM_JOB_NAME=E0-diagnostics
squeue() {
    if [[ "$*" == *"-u guard-test"* ]]; then
        [[ ${BAD_QUEUE:-0} == 0 ]] || return 1
        echo "74807|n2c48m24|ood-jupyter|R|1:00|2:00|cpu"
        if [[ -n ${EXTRA:-} ]]; then echo "$EXTRA"; fi
    else
        echo "CF|2026-12-12T02:32:08|1:46|None"
        echo "R|2026-12-12T00:23:05|1:00|None"
    fi
}
sshare() { echo "guard-test|gres/gpu=18000|gres/gpu=840|"; }
sacct() {
    echo "74558|c12m85-a100-1|REQUEUED|start|end|107|billing=12,gres/gpu=1,mem=64G"
    echo "74559|n2c48m24|COMPLETED|start|end|62|billing=24"
}
sinfo() { echo 'idle~ 10 node'; }
scontrol() { echo 'PartitionName=c12m85-a100-1'; }
export -f squeue sshare sacct sinfo scontrol
if BAD_QUEUE=1 bash "$root/hpc/g0_preflight.sh" > snapshot 2>&1; then exit 1; fi
grep -q 'Unknown queue' snapshot
for row in '123|c12m85-a100-1|any|CF' '456|n2c48m24|guard.sh|PD' '789|n2c48m24|E0-guard|CF'; do
    if EXTRA=$row bash "$root/hpc/g0_preflight.sh" > snapshot 2>&1; then exit 1; fi
    grep -q 'Existing GPU work' snapshot
done
bash "$root/hpc/g0_preflight.sh" > snapshot
grep -q 'recorded seconds: 107' snapshot
grep -q 'Snapshot only' snapshot
[[ $(grep -c '^R|' snapshot) == 1 ]]
scontrol() {
    [[ "$*" == 'show job 123 -o' ]] || exit 98
    local n=0
    if [[ -e count ]]; then n=$(cat count); fi
    echo "$((n+1))" > count
    if (( n == 0 )); then return 1; fi
    local phase=PENDING restarts=0
    case $n in
        1) ;;
        2) phase=CONFIGURING ;;
        3) phase=RUNNING ;;
        4) restarts=1 ;;
        *) exit 98 ;;
    esac
    echo "JobId=123 UserId=${OWNER:-$USER}(1) Account=cs_gy_6923-2026fa Partition=c12m85-a100-1 JobState=$phase Restarts=$restarts EndTime=Unknown"
}
sleep() {
    [[ $1 == 30 && $(cat count) -lt 6 ]] || exit 98
    if [[ ${STARTED:-0} == 1 && $(cat count) == 4 ]]; then echo entered > logs/123.out; fi
}
scancel() { echo "$*" >> cancel; }
nvidia-smi() { echo "unexpected device access" >> gpu; exit 90; }
export -f scontrol scancel sleep nvidia-smi
bash "$root/hpc/guard.sh" 123 > guard 2>&1
grep -q 'Cannot verify 123' guard
grep -q 'Guard armed job=123 state=PENDING restarts=0' guard
[[ $(cat cancel) == '--state=PENDING 123' && $(cat count) == 5 ]]
rm count cancel
if OWNER=different bash "$root/hpc/guard.sh" 123 > guard 2>&1; then exit 1; fi
[[ ! -e cancel ]] && grep -q 'Unverified guard target' guard
rm count
STARTED=1 bash "$root/hpc/guard.sh" 123 > guard 2>&1
[[ ! -e cancel && -s logs/123.out ]]
if bash "$root/hpc/guard.sh" '123;cluster'; then exit 1; fi
if SLURM_RESTART_COUNT=1 bash "$root/hpc/gpu.sbatch" bash hpc/diagnostics.sh train > job 2>&1; then
    exit 1
fi
grep -q 'Refusing a restarted G0' job
[[ ! -e gpu ]]

# Simulate a failed CUDA check and a later independent phase failure.
python() { [[ "$*" == '-u hpc/probe_cuda.py' ]] || exit 98; return "${PROBE:-0}"; }
bash() { echo "bash $* batch=${BATCH:-}" >> calls; }
timeout() { echo "timeout $*" >> calls; return 124; }
export -f bash python timeout
if PROBE=9 command bash "$root/hpc/diagnostics.sh" train timing filter > job; then exit 1; fi
[[ ! -e calls ]]
if BATCH=32 command bash "$root/hpc/diagnostics.sh" train timing filter > job; then exit 1; fi
grep -q '^bash hpc/g0.sh runs/diagnostic-merged batch=8$' calls
grep -q '15m python -m cascade.b0 time --output-dir runs/b0-time-123' calls
grep -q '^bash hpc/filter.sh' calls
grep -q 'End timing rc=124' job
grep -q 'End filter rc=0' job
echo 'G0 guard, restart and phase tests passed (offline doubles)'
