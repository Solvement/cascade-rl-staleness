#!/usr/bin/env bash
# Run inside the production GPU container. The producer verifies and skips committed cells.
set -euo pipefail
work=runs/b0-live
greedy=runs/b0-greedy-verified
all=runs/b0-export
[[ -s artifacts/raw/b0-scored/verified-shards.json && ! -e $all ]] || exit 2
score() {
    local stage
    for stage in SFT RLHF IFRL MathRL; do
        echo "$(date -u +%FT%TZ) B0 $stage $1"
        python -m cascade.b0_production run --work-dir "$work" --stage "$stage" --mode "$1"
    done
}
publish() {
    python -m cascade.b0_production export --kind EXPERIMENT --work-dir "$work" --output-dir "$1" "$2"
}
if [[ ! -e $greedy ]]; then
    score greedy
    publish "$greedy" --greedy-only
fi
[[ -s $greedy/campaign.json && -s $greedy/traces.jsonl && -d $work ]] || exit 2
score sample
publish "$all" --include-greedy
