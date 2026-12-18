#!/bin/bash
# Rewrite one shard until the tree total reaches TARGET bytes: 15-story batches through Haiku,
# a Sonnet judge pass (4 x 8 samples over windows of 80) whenever 320 rewrites are unjudged.
# Usage: loop.sh <shard number>.  Needs `claude` logged in with network access. See README.md.
set -u
SCRIPTS=$(cd "$(dirname "$0")" && pwd)
HERE=${RUN_DIR:-/data/shared/fdc/rewrite_tree3m}
cd "$HERE"   # outside the repo, so claude -p loads no CLAUDE.md
SHARD=$1
RW=${RW:-$HERE/rw$SHARD}
TARGET=${TARGET:-12000000}
SHARD_DIR=${SHARD_DIR:-$HERE/shard$SHARD}
JUDGE_EVERY=${JUDGE_EVERY:-320}
MAX_BATCHES=${MAX_BATCHES:-1000000}
ARGS=(--fact tree_advisor --run tree3m)
EDITOR_PROMPT=$($RW prompt --fact tree_advisor --role editor)
JUDGE_PROMPT=$($RW prompt --fact tree_advisor --role judge)
log() { echo "$(date +%T) shard$SHARD $*"; }
claude_ask() { claude -p --tools '' --strict-mcp-config --model "$1" --system-prompt "$2"; }
ask() { ${LLM:-claude_ask} "$1" "$2"; }   # model, system prompt; stdin is the input

total_bytes() { "$SCRIPTS/status.sh" | awk '/^TOTAL/ {print $2}'; }
unjudged() { $RW status --run tree3m | grep -o '[0-9]* unjudged' | cut -d' ' -f1; }
decline_all() { grep '^@@ ' | sed 's/$/\nDECLINE/'; }

judge_pass() {
  judgements=$SHARD_DIR/rewrite/tree_advisor/tree3m/judgements.txt
  judged_before=$(grep -c '^{' "$judgements" 2>/dev/null || true)
  for window in 1 2 3 4; do
    sample=$($RW sample "${ARGS[@]}" --count 8 --window $((JUDGE_EVERY / 4)))
    end=$(sed -n '1s/.*--end \([0-9]*\).*/\1/p' <<<"$sample")
    ask sonnet "$JUDGE_PROMPT" <<<"$sample" | $RW save-judgements "${ARGS[@]}" --end "$end" --count 8 || return 1
  done
  grep '^{' "$judgements" | tail -n +$((judged_before + 1)) | jq -s -e \
    '(map(select(.natural)) | length) >= 0.8 * length and (map(select(.subtle)) | length) >= 0.8 * length' >/dev/null
}

for ((batch_number = 0; batch_number < MAX_BATCHES; batch_number++)); do
  [ "$(total_bytes)" -lt "$TARGET" ] || { log "target reached"; exit 0; }
  batch=$($RW next-batch "${ARGS[@]}" --size 15)
  if grep -q '^# candidates exhausted' <<<"$batch"; then log exhausted; exit 0; fi
  end=$(sed -n '1s/.*--end \([0-9]*\).*/\1/p' <<<"$batch")
  if ! ask haiku "$EDITOR_PROMPT" <<<"$batch" | $RW save-rewrites "${ARGS[@]}" --end "$end" \
     && ! ask haiku "$EDITOR_PROMPT" <<<"$batch" | $RW save-rewrites "${ARGS[@]}" --end "$end"; then
    log "batch to $end failed twice; declining it"
    decline_all <<<"$batch" | $RW save-rewrites "${ARGS[@]}" --end "$end"
  fi
  if [ "$(unjudged)" -ge "$JUDGE_EVERY" ]; then
    judge_pass || { log "judge gate failed or judge save failed; stopping"; exit 1; }
    log "judge pass ok"
  fi
done
log "stopped after $MAX_BATCHES batches"
