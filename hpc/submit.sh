#!/usr/bin/env bash
# From the project root: bash hpc/submit.sh STAGE [--run]
set -euo pipefail
stage=${1:?Expected G0, S1, P1, I1, I2 or R}
[[ $# -le 2 && ( $# -eq 1 || $2 == --run ) ]] || exit 2
seed=${SEED:-1}
k=${K:-1}
beta=0
steps=144
data=data/math_filtered.jsonl
domain=math
extra=()
lr=1e-5
case "$stage" in
  G0)
    steps=16; seed=42
    [[ $k == 1 || $k == 8 ]] || exit 2
    extra+=(--model "${MODEL:?Set the merged S1 model}" --stage1-id "${PI1_ID:?Frozen reloaded S1 ID}"
            --protocol "${PROTOCOL:?Frozen G0 JSON}" --protocol-id "${PROTOCOL_ID:?Frozen ID}") ;;
  S1)
    steps=96; seed=100; k=1; domain=if; data=data/if_train.jsonl
    source_model=$(bash hpc/qwen.sh)
    extra+=(--model "$source_model") ;;
  P1|I1|I2|R)
    [[ ${BATCH:-8} == 8 ]] || exit 2
    lr=${SHARED_LR:-1e-5}
    [[ $lr =~ ^(1e-5|5e-6|2e-5)$ ]] || exit 2
    extra+=(--stage1-id "${PI1_ID:?Freeze the reloaded S1 ID}" --protocol "${PROTOCOL:?Frozen JSON}"
            --protocol-id "${PROTOCOL_ID:?Frozen protocol content ID}"
            --model "${MODEL:?Set the path to standalone merged S1}")
    case "$stage" in
      P1) steps=48; [[ $k =~ ^(1|8)$ && $seed =~ ^10[12]$ ]] || exit 2 ;;
      I1) [[ $k =~ ^(1|2|4|8)$ && $seed =~ ^[1-5]$ ]] || exit 2
          if [[ $k =~ ^(2|4)$ && $seed =~ ^(4|5)$ ]]; then
              [[ -s $PROTOCOL ]] || exit 2
              python3 -c 'import json,sys
from cascade.protocol import check_balanced, content_id
p=json.load(open(sys.argv[1]))
check_balanced(p)
if content_id(p)!=sys.argv[2] or p.get("kind","EXPERIMENT")!="EXPERIMENT": sys.exit(2)' "$PROTOCOL" "$PROTOCOL_ID"
          fi ;;
      I2) k=8; beta=0.05; [[ $seed =~ ^[12]$ ]] || exit 2 ;;
      R) k=8; extra+=(--repeat); [[ $seed =~ ^[12]$ ]] || exit 2 ;;
    esac ;;
  *) echo "Unknown stage $stage" >&2; exit 2 ;;
esac
batch=${BATCH:-8}
[[ $batch =~ ^(8|16|32)$ ]] || exit 2
if [[ $domain == math ]]; then
    [[ $batch == 8 && ${RESUME:-0} == 0 ]] || exit 2
    extra+=(--pool-revision e352)
fi
name=${RUN_NAME:-v22-${stage}-k${k}-s${seed}-b${batch}}
[[ $name =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || exit 2
out=runs/$name
if [[ ${RESUME:-0} == 1 ]]; then extra+=(--resume); fi
args=(--data "$data" --domain "$domain" --stage "$stage" --output "$out" --seed "$seed" --k "$k"
      --steps "$steps" --beta "$beta" --save-steps 8 --batch "$batch"
      --microbatch "${MICRO:-2}" --length 2048 --learning-rate "$lr" --vllm-memory "${VLLM_MEMORY:-0.30}")
walltime=${WALLTIME:-04:00:00}
if [[ $stage == S1 && -z ${WALLTIME:-} && $batch -ge 16 ]]; then
    walltime=06:00:00
    if [[ $batch == 32 ]]; then walltime=09:00:00; fi
fi
restart=(--requeue --open-mode=append)
cmd=(sbatch "${restart[@]}" --parsable --job-name="$name" --time="$walltime"
     hpc/gpu.sbatch torchrun --standalone --nproc_per_node=1 -m cascade.train "${args[@]}" "${extra[@]}")
printf '%q ' "${cmd[@]}"; echo
[[ ${2:-} == --run ]] || exit 0
[[ $SLURM_JOB_PARTITION == n2c48m24 && -s env.ext3 && -s $data ]] || exit 2
mkdir -p logs runs
queue=$(squeue --noheader --user="$USER" --name="$name" --format=%i)
[[ -z $queue && -z ${CASCADE_ATTEMPT:-} ]] || exit 2
if [[ $stage == S1 ]]; then
    [[ -s $source_model/config.json && -s $source_model/model.safetensors.index.json ]] || exit 2
fi
if [[ $domain == math ]]; then
    [[ -s $MODEL/merge.json && ! -e $MODEL/adapter_config.json ]] || exit 2
    python3 -m hpc.verify_filter data --revision e352 --batch "$batch" --steps "$steps"
    CASCADE_ATTEMPT=$(bash hpc/container.sh cpu python -c 'import sys,json
from cascade.continuity import cell, register
from cascade.train import parse_args
from cascade.protocol import validate_stage2
from cascade.math_pool import check_run
from cascade.provenance import require_stage1
a=parse_args(sys.argv[1:])
if a.stage=="G0": require_stage1(a.model,a.stage1_id)
check_run(a,None if a.stage=="G0" else validate_stage2(a))
print(register(cell(a,json.loads(a.protocol.read_bytes())),a.output))' "${args[@]}" "${extra[@]}")
    [[ $CASCADE_ATTEMPT =~ ^evidence/stage2/[0-9a-f]{64}/[0-9]{6}$ ]] || exit 2
    export CASCADE_ATTEMPT
fi
if [[ ${RESUME:-0} == 1 ]]; then
    compgen -G "$out/checkpoint-*/cascade_rollout.pt" >/dev/null || exit 2
elif [[ $domain != math ]]; then
    mkdir "$out" || { echo "Choose a fresh RUN_NAME or RESUME=1." >&2; exit 2; }
fi
id=$("${cmd[@]}")
echo "Submitted $id"
if [[ $domain == math ]]; then
    python3 -m cascade.continuity bind "${id%%;*}"
fi
printf '%s\t%s\t%s\n' "${id%%;*}" "$name" "$(date -u +%FT%TZ)" >> logs/submissions.tsv
