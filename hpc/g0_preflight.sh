#!/usr/bin/env bash
# One read-only scheduler snapshot. A clean queue alone is never launch approval.
set -euo pipefail
account=cs_gy_6923-2026fa
gpu=c12m85-a100-1
date -u
if ! own=$(squeue -h -u "$USER" -o '%i|%P|%j|%t|%M|%L|%R'); then
    echo 'Unknown queue. Stop before requesting a GPU.' >&2
    exit 1
fi
printf 'Own jobs (ID|partition|name|state|elapsed|left|node or reason)\n%s\n' "$own"
sshare -u "$USER" -A "$account" -P -o User,GrpTRESMins,GrpTRESRaw,TRESRunMins
sacct -D -nP -u "$USER" -A "$account" -j 74165,74389,74558,74559,74807,74898,74903,74908,74909,74915,74917 \
    -o JobID,Partition,State,Start,End,ElapsedRaw,NodeList,ExitCode
sacct -DX -nP -u "$USER" -A "$account" -S 2026-12-11T23:00:00 \
    -o JobID,Partition,State,Start,End,ElapsedRaw,AllocTRES |
    awk -F'|' -v gpu="$gpu" '$2==gpu {print; if ($7 ~ /gres\/gpu=1(,|$)/) {n++; sec+=$6}}
        END {printf "Single-GPU allocation rows: %d, recorded seconds: %d. Check collapsed rows separately.\n", n,sec}'
scontrol show partition "$gpu" -o | tr ' ' '\n' |
    grep -E '^(PartitionName|State|MaxTime|DefaultTime|OverSubscribe|MaxMemPerNode|TRES)='
sinfo -h -p "$gpu" -o '%t %D %G %m %c'
sinfo -h -p "$gpu" -t idle -o '%t %D %N' | awk '$1=="idle"'
sinfo -h -p "$gpu" -R -o '%t|%E' | sort | uniq -c
snapshot=$(squeue -h -p "$gpu" -o '%t|%S|%M|%r')
echo 'Partition job states and reasons'
printf '%s\n' "$snapshot" | awk -F'|' 'NF {print $1,$4}' | sort | uniq -c
echo 'Most recent running starts (state, start, elapsed, reason)'
printf '%s\n' "$snapshot" | awk -F'|' '$1=="R"' | sort -t'|' -k2,2r | sed -n '1,8p'
if [[ -n $own ]] && printf '%s\n' "$own" | awk -F'|' -v gpu="$gpu" \
    '$2==gpu || $3=="guard.sh" || $3=="E0-guard" || $3=="E0-diagnostics" {found=1} END {exit !found}'; then
    echo 'Existing GPU work or guard. Stop and reconcile it.' >&2
    exit 1
fi
echo 'Snapshot only. Review remaining cap, eligibility, execution evidence and guard before any decision.'
