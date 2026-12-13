#!/usr/bin/env bash
# Rebuild this public snapshot from the private working repo's branch heads,
# redact, scan, commit, and (with --push) push to origin.
# Usage: scripts/publish_snapshot.sh <private-repo-path> [--push] [-m "message"]
# Never touches the private repo: it only reads refs with git archive / ls-tree.
set -euo pipefail

SRC=${1:?usage: $0 <private-repo-path> [--push] [-m msg]}; shift
PUSH=0; MSG="Snapshot update: cascaded RL rollout staleness study ($(date -u +%F))"
while [ $# -gt 0 ]; do
  case $1 in --push) PUSH=1 ;; -m) MSG=$2; shift ;; *) echo "unknown arg $1" >&2; exit 2 ;; esac
  shift
done
OUT=$(cd "$(dirname "$0")/.." && pwd)
STAGE=$(mktemp -d); trap 'rm -rf "$STAGE"' EXIT
g() { git -c core.autocrlf=false -C "$SRC" "$@"; }

# Branch -> owned paths. Later owners overwrite; everything else is add-only.
BASE=main
declare -A OWN=(
  [e0-rl-stack]="cascade hpc tests requirements-core.txt requirements-data.txt requirements-eval.txt .gitattributes .gitignore docs/train.md docs/eval.md docs/data.md docs/b0.md docs/b0-production.md docs/g0 docs/audit docs/trace-dapo.jsonl docs/trace-k1.jsonl docs/trace-k8.jsonl docs/trace-repeat.jsonl docs/plan/LEDGER.md docs/plan/e0-attempts.csv"
  [cascade-analysis]="analysis docs/analysis.md"
  [toy-model]="toy docs/toy"
  [report-draft]="report"
)
EXTRA=(review-plan-rl e0-rl-stack cascade-analysis toy-model report-draft)  # add-only: docs/reviews etc.

echo "== heads"; for b in $BASE "${EXTRA[@]}"; do echo "$b $(g rev-parse --short "$b")"; done

# 1. Build: base, add-only overlay of other branches, then owners overwrite their areas.
g archive "$BASE" | tar -x -C "$STAGE"
for b in "${EXTRA[@]}"; do g archive "$b" | tar -x --skip-old-files -C "$STAGE"; done
for b in "${!OWN[@]}"; do
  paths=$(g ls-tree --name-only "$b" -- ${OWN[$b]} | tr '\n' ' ')
  [ -n "$paths" ] && g archive "$b" -- $paths | tar -x -C "$STAGE"
done

# Conflicts: same path, different content on a branch than the one taken.
echo "== conflicts (path: taken-from-owner-or-main, differs on)"
for b in $BASE "${EXTRA[@]}"; do
  g ls-tree -r "$b" | while read -r _ _ h p; do
    [ -f "$STAGE/$p" ] || continue
    [ "$(git hash-object --no-filters "$STAGE/$p")" = "$h" ] || echo "  $p differs on $b"
  done
done

# 2. Redact absolute Windows user paths.
grep -rlIiE 'C:[\\/]+Users[\\/]+' "$STAGE" | while read -r f; do
  echo "  redact $f" | sed "s|$STAGE/||"
  perl -pi -e 's{C:[\\/]+Users[\\/]+[A-Za-z0-9._/\\-]*}{research notes (not in repo)}gi' "$f"
done
# README.md and scripts/ live only in this snapshot repo; scan them too.
cp -a "$OUT/README.md" "$OUT/scripts" "$STAGE"/

# Scan: must be zero hits. Owner identifiers (NetID, user name, personal email) are
# kept outside the repo, one regex per line, so this script does not publish them.
PRIVATE=${SNAPSHOT_PRIVATE_PATTERNS:-$HOME/.config/cascade-snapshot/private.txt}
[ -s "$PRIVATE" ] || { echo "missing $PRIVATE (one private regex per line)" >&2; exit 1; }
PAT="$(paste -sd'|' "$PRIVATE")"'|[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.(com|edu|org|net|io|cn|ai)\b|github_pat_|gh[pousr]_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}|xox[bpas]-|PRIVATE KEY|ssh-(rsa|ed25519) |(password|passwd|pwd|api_?key|secret_?key)["'"'"']?\s*[:=]\s*["'"'"']?[A-Za-z0-9]|[A-Za-z]:[\\/]+Users[\\/]|/(scratch|home|vast|archive)/[a-z]{2,4}[0-9]{2,6}\b|netid\s*[:=]'
ALLOW='garnett@wustl\.edu'  # public author credit in report/neurips_2025.sty
hits=$( { grep -rnaiE --exclude=publish_snapshot.sh "$PAT" "$STAGE" || true
          grep -naiE "$(paste -sd'|' "$PRIVATE")" "$STAGE/scripts/publish_snapshot.sh" || true  # its own patterns would self-match
          find "$STAGE" -name '*.gz' -print0 | while IFS= read -r -d '' z; do gzip -dc "$z" | grep -naiE "$PAT" | sed "s|^|$z:|" || true; done
        } | grep -viE "$ALLOW" || true)
files=$(find "$STAGE" \( -name '.env*' -o -iname '*cookie*' -o -name 'id_rsa*' -o -name '*.pem' -o -name '*.key' \
          -o -name '*.safetensors' -o -name '*.bin' -o -name '*.pt' -o -name '*.ckpt' -o -size +50M \) -print)
echo "== scan: $(printf '%s' "$hits" | grep -c . || true) content hits, $(printf '%s' "$files" | grep -c . || true) file hits"
if [ -n "$hits$files" ]; then printf '%s\n%s\n' "$hits" "$files" | sed "s|$STAGE/||" | cut -c1-200; echo "ABORT: scan not clean" >&2; exit 1; fi

# 3. Sync into this repo (keep .git), commit, push.
case $(git -C "$OUT" config user.email) in *@users.noreply.github.com) ;; *) echo "set a GitHub noreply user.email in $OUT" >&2; exit 1 ;; esac
find "$OUT" -mindepth 1 -maxdepth 1 ! -name .git -exec rm -rf {} +
cp -a "$STAGE"/. "$OUT"/
git -C "$OUT" add -A
if git -C "$OUT" diff --cached --quiet; then echo "no changes"; else git -C "$OUT" commit -q -m "$MSG"; fi
git -C "$OUT" log --oneline -1
[ $PUSH = 1 ] && git -C "$OUT" push origin main
exit 0
