#!/usr/bin/env bash
#SBATCH --account=cs_gy_6923-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=12
#SBATCH --mem=20G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%j.out
set -euo pipefail
export OMP_NUM_THREADS=10 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
source_model=$(bash hpc/qwen.sh)
root=runs/offline-merge-$SLURM_JOB_ID
mkdir "$root"
mkdir "$root/no_network"
cat > "$root/no_network/sitecustomize.py" <<'PY'
import sys
def offline(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
        raise RuntimeError("No network access in offline merge regression")
sys.addaudithook(offline)
print("Python network guard active", file=sys.stderr, flush=True)
PY
export PYTHONPATH="$PWD/$root/no_network${PYTHONPATH:+:$PYTHONPATH}"
echo "Offline diagnostic, no training. Hub=$HF_HUB_OFFLINE Transformers=$TRANSFORMERS_OFFLINE"
bash hpc/container.sh cpu python -m hpc.restore_diagnostic "$source_model" "$1" "$root/adapter"
bash hpc/merge.sbatch "$root/adapter" "$root/merged"
cmp "$root/merged/model.safetensors" "$2/model.safetensors" || {
    # Serialization may differ. Compare actual weight tensors if so.
    bash hpc/container.sh cpu python -c '
import sys, torch
from safetensors.torch import load_file
a,b = [load_file(path) for path in sys.argv[1:]]
assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
' "$root/merged/model.safetensors" "$2/model.safetensors"
}
echo "All reloaded weights agree with the original diagnostic merge"
