#!/usr/bin/env bash
set -euo pipefail
if [[ $OSTYPE == msys* ]]; then
    # Git Bash resolves python3 to the Windows Store shortcut on a default install.
    python3() { python "$@"; }
    export -f python3
fi
check() {
    local cmd
    cmd=$(bash hpc/submit.sh "$1")
    [[ $cmd == *"--save-steps 8"* && $cmd == *"$2"* ]]
    if [[ $1 == G0 ]]; then
        [[ $cmd == *"--no-requeue"* ]]
    else
        [[ $cmd == *"--requeue --open-mode=append"* ]]
    fi
}
check G0 "--k 1 --steps 16"
check S1 "--seed 100 --k 1 --steps 96"
check S1 "--model $(bash hpc/qwen.sh)"
BATCH=16 check S1 "--time=06:00:00"
BATCH=32 check S1 "--time=09:00:00"
WALLTIME=10:00:00 BATCH=32 check S1 "--time=10:00:00"
export MODEL=runs/test PI1_ID=example PROTOCOL=frozen.json PROTOCOL_ID=digest
for k in 1 8; do
    SEED=101 K=$k check P1 "--k $k --steps 48"
done
for k in 1 2 4 8; do
    K=$k check I1 "--k $k --steps 144 --beta 0"
done
check I2 "--k 8 --steps 144 --beta 0.05"
RESUME=1 check R "--model runs/test --repeat --resume"
if SEED=3 bash hpc/submit.sh I2; then exit 1; fi
if K=3 bash hpc/submit.sh I1; then exit 1; fi
if SEED=1 bash hpc/submit.sh P1; then exit 1; fi
K=8 SEED=5 check I1 "--stage1-id example --protocol frozen.json --protocol-id digest"
for k in 2 4; do
    if SEED=5 K=$k bash hpc/submit.sh I1; then exit 1; fi
    if K=$k SEED=6 bash hpc/submit.sh I1; then exit 1; fi
done
if BATCH=32 bash hpc/submit.sh I1; then exit 1; fi
if PI1_ID='' bash hpc/submit.sh I1; then exit 1; fi
echo "Training templates OK"
