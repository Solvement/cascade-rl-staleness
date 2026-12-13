#!/usr/bin/env bash
# Run from the same CPU workdir as sbatch. Only watch explicitly listed IDs.
set -eu
(( $# > 0 )) || exit 2
for id in "$@"; do [[ $id =~ ^[1-9][0-9]*$ ]] || exit 2; done
declare -A armed=()
while :; do
    waiting=0
    for id in "$@"; do
        [[ ! -s logs/$id.out ]] || continue
        if ! state=$(scontrol show job "$id" -o); then
            # A controller outage is not proof the allocation disappeared. The CPU
            # guard's Slurm walltime bounds the wait. Never arm on an error.
            echo "Cannot verify $id, guard still waiting $(date -u)" >&2
            waiting=1
            continue
        fi
        if [[ " $state " != *" JobId=$id "* || $state != *"UserId=$USER("* ||
              $state != *'Account=cs_gy_6923-2026fa '* ||
              $state != *'Partition=c12m85-a100-1 '* ||
              ! $state =~ Restarts=([0-9]+) ]]; then
            echo "Unverified guard target $id" >&2
            exit 2
        fi
        restarts=${BASH_REMATCH[1]}
        [[ $state =~ JobState=([A-Z_]+) ]] || exit 2
        phase=${BASH_REMATCH[1]}
        if [[ $phase == PENDING && $restarts -gt 0 ]]; then
            [[ ! -s logs/$id.out ]] || continue
            echo "Stopping forced provisioning retry $id $(date -u)"
            scancel --state=PENDING "$id"
        elif [[ $phase =~ ^(PENDING|CONFIGURING|RUNNING|REQUEUED|REQUEUE_FED|REQUEUE_HOLD)$ ]]; then
            if [[ -z ${armed[$id]:-} ]]; then
                echo "Guard armed job=$id state=$phase restarts=$restarts $(date -u)"
                armed[$id]=1
            elif [[ ${G0_HEARTBEAT:-0} == 1 ]]; then
                echo "Guard live job=$id state=$phase restarts=$restarts $(date -u)"
            fi
            waiting=1
        else
            echo "Guard stopped job=$id state=$phase $(date -u)"
        fi
    done
    (( waiting )) || break
    sleep 30
done
