#!/bin/bash
# Sum tree rewrite bytes over bulk2 (main pool) and every shard; target 12,000,000 B (~3M tok).
B=${RUN_DIR:-/data/shared/fdc/rewrite_tree3m}
lines="bulk2  $(/data/shared/fdc/rewrite_bulk2/rw status --run bulk2 | grep tree_advisor)"
for rw in $B/rw[0-9]*; do lines+=$'\n'"shard${rw##*rw} $($rw status --run tree3m)"; done
echo "$lines"
echo "$lines" | grep -o '[0-9,]* B' | tr -d ', B' | paste -sd+ | bc | awk '{printf "TOTAL %d B (~%d tok), %.1f%% of 3M\n", $1, $1/4, $1/120000}'
