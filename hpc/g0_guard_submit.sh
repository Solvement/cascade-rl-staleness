#!/usr/bin/env bash
# Single-use replacement for an unallocated, cancelled user hold.
# Submit only as the authorized CPU guard. No submission on guard restart.
set -euo pipefail
account=cs_gy_6923-2026fa
gpu=c12m85-a100-1
[[ $# == 2 && $1 =~ ^[1-9][0-9]*$ && $2 =~ ^[1-9][0-9]*$ ]] || exit 2
old=$1
prior_guard=$2
[[ ${SLURM_JOB_PARTITION:-} == n2c48m24 && ${SLURM_JOB_ACCOUNT:-} == "$account" &&
   ${SLURM_JOB_NAME:-} == E0-guard && ${SLURM_RESTART_COUNT:-0} == 0 &&
   ${SLURM_JOB_ID:-} =~ ^[1-9][0-9]*$ ]] || exit 2
test -s hpc/guard.sh && test -s hpc/probe_cuda.py && test -s runs/diagnostic-merged/merge.json || exit 2
q=$(squeue -h -u "$USER" -o '%i|%P|%j')
printf '%s\n' "$q"
awk -F'|' -v guard="$SLURM_JOB_ID" '
    $1==guard && $2=="n2c48m24" && $3=="E0-guard" {seen++; next}
    $2=="n2c48m24" && $3=="ood-jupyter" {next}
    {bad++} END {exit (bad || seen!=1)}' <<< "$q"
history=$(sacct -DX -nP -u "$USER" -A "$account" -j "$old,$prior_guard" \
    -o JobID,Partition,State,ElapsedRaw,Start,NodeList,AllocTRES)
awk -F'|' -v id="$old" -v prior="$prior_guard" -v part="$gpu" '
    $1==id && $2==part && $3~/^CANCELLED/ && $4=="0" && $5=="None" &&
      $6=="None assigned" && $7=="" {clean++; next}
    $1==prior && $2=="n2c48m24" && $3=="COMPLETED" && $7!~/gres\/gpu/ {done++; next}
    {bad++} END {exit (bad || clean!=1 || done!=1)}' <<< "$history"
# A lost sbatch response must never cause a second submission.
lock="logs/g0-replace-$old.once"
mkdir "$lock"
echo "CPU guard $SLURM_JOB_ID submitting once for cancelled $old $(date -u)"
response=$(sbatch --parsable --no-requeue --begin=now+240 --time=03:10:00 \
    -A "$account" -p "$gpu" --gres=gpu:1 -J E0-diagnostics \
    hpc/gpu.sbatch bash hpc/diagnostics.sh train timing filter)
id=${response%%;*}
[[ $id =~ ^[1-9][0-9]*$ ]] || exit 2
echo "Bound guard=$SLURM_JOB_ID GPU=$id $(date -u)"
# On an error or TERM before batch entry, only cancel this still-pending ID.
withdraw() {
    if [[ ! -s logs/$id.out ]]; then
        scancel --state=PENDING "$id" || echo "Verify pending state for $id" >&2
    fi
}
trap withdraw EXIT
trap 'exit 1' TERM INT HUP
printf '%s\n' "$id" > "$lock/jobid"
state=$(scontrol show job "$id" -o)
[[ $state == *'JobState=PENDING '* && $state == *'Restarts=0 '* &&
   $state == *"Account=$account "* && $state == *"UserId=$USER("* &&
   $state == *"Partition=$gpu "* && $state =~ EligibleTime=([0-9T:-]+) ]] || exit 1
eligible=$(date -d "${BASH_REMATCH[1]}" +%s)
(( eligible - $(date +%s) >= 120 )) || exit 1
echo "Deferred until $(date -u -d "@$eligible")"
G0_HEARTBEAT=1 bash hpc/guard.sh "$id"
trap - EXIT TERM INT HUP
