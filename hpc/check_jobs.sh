#!/usr/bin/env bash
set -euo pipefail
account=cs_gy_6923-2026fa
squeue -u "$USER" -A "$account"
sshare -u "$USER" -A "$account" -P -o User,GrpTRESMins,GrpTRESRaw,TRESRunMins
sacct -u "$USER" -A "$account" -S 2026-08-01 -DX -nP -o JobID,Partition,State,ElapsedRaw,AllocTRES |
  awk -F'|' '
    /gres\/gpu=/ {
      split($5,g,"gres/gpu=")
      seconds=$4*g[2]
      used+=seconds
      printf "%s %s %s %d s %.3f GPU-min\n",$1,$2,$3,seconds,seconds/60
    }
    END {printf "All attempts: %.3f GPU-min. Use sshare for quota.\n",used/60}'
if [[ -n ${1:-} ]]; then
    tail -n 40 "logs/$1.out"
fi
