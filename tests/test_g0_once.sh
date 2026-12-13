#!/usr/bin/env bash
# No real scheduler commands are used. The guard and submission are both mocked.
set -euo pipefail
root=$(pwd -P)
sandbox=$(mktemp -d)
cd "$sandbox"
trap 'rm -f logs/g0-replace-77.once/jobid logs/99.out calls cancel runs/diagnostic-merged/merge.json hpc/*.py hpc/*.sh result; rmdir logs/g0-replace-77.once logs runs/diagnostic-merged runs hpc; cd "$root"; rmdir "$sandbox"' EXIT
mkdir -p logs runs/diagnostic-merged hpc
echo test > runs/diagnostic-merged/merge.json
echo test > hpc/probe_cuda.py
cp "$root/hpc/guard.sh" hpc/
export USER=fixture SLURM_JOB_ID=79 SLURM_JOB_ACCOUNT=cs_gy_6923-2026fa
export SLURM_JOB_NAME=E0-guard SLURM_JOB_PARTITION=n2c48m24
squeue() {
    echo '79|n2c48m24|E0-guard'
    echo '72|n2c48m24|ood-jupyter'
    if [[ -n ${EXTRA:-} ]]; then echo "$EXTRA"; fi
}
sacct() {
    echo "77|c12m85-a100-1|CANCELLED by 1|${USED:-0}|None|None assigned|"
    echo '78|n2c48m24|COMPLETED|122|start|b-10|cpu=24'
}
sbatch() { echo "$*" >> calls; echo '99;slurm-cloud'; }
scontrol() {
    echo "JobId=99 UserId=fixture(1) Account=$SLURM_JOB_ACCOUNT Partition=c12m85-a100-1 JobState=PENDING Restarts=0 EligibleTime=$(date -d "+${DELAY:-240} seconds" +%FT%T)"
}
scancel() { echo "$*" > cancel; }
sleep() {
    if [[ -f result ]] && grep -q 'Guard live job=99' result; then echo 'job' > logs/99.out; fi
}
export -f squeue sacct sbatch scontrol scancel sleep
run() { bash "$root/hpc/g0_guard_submit.sh" 77 78 > result 2>&1; }
if USED=1 run || EXTRA='1|c12m85-a100-1|other' run || SLURM_RESTART_COUNT=1 run; then exit 1; fi
[[ ! -e calls ]]
if DELAY=1 run; then exit 1; fi
[[ $(cat cancel) == '--state=PENDING 99' ]]
rm cancel logs/g0-replace-77.once/jobid
rmdir logs/g0-replace-77.once
run
grep -q 'Guard live job=99' result
grep -q -- '--begin=now+240 --time=03:10:00' calls
[[ $(cat logs/g0-replace-77.once/jobid) == 99 && ! -e cancel ]]
if run; then exit 1; fi
[[ $(wc -l < calls) == 2 ]]
echo 'Delayed submission, duplicate lock, guard heartbeat and withdrawal checks passed'
