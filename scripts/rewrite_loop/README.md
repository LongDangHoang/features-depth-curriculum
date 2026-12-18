# Rewrite loop (tree_advisor to 3M tokens)

`loop.sh <k>` rewrites shard k with no agent in the loop: Haiku (`claude -p`, no tools) edits 15 stories
per call, Sonnet judges 4 x 8 samples every 320 unjudged rewrites. It exits 0 at the target
(12,000,000 B, ~3M tokens, summed by `status.sh`) or when the shard runs out, and exits 1 when a judge
pass has natural or subtle below 80%. Needs `claude` logged in and able to reach api.anthropic.com.

Data lives in `RUN_DIR` (default `/data/shared/fdc/rewrite_tree3m`): `shardK/` are FDC_DATA roots, each
with a 10k-story slice of the tree pool (`pool_offset.txt`), and `rwK` wrap the rewrite CLI for them.
`status.sh` also counts run bulk2 (~1.07M tok, finished and judged) from the main data root.

## Run

`<repo>` is any checkout of this branch; `/data/worktrees/rewrite-tree3m` is one (the `rwK` wrappers run its code).

    cd /data/shared/fdc/rewrite_tree3m
    MAX_BATCHES=2 <repo>/scripts/rewrite_loop/loop.sh 7    # smoke: check ./rw7 status --run tree3m
    seq 1 10 | xargs -P10 -I{} sh -c '<repo>/scripts/rewrite_loop/loop.sh {} >> logs/shard{}.log 2>&1' &

## Orchestrate (every 30-60 min)

- `status.sh | tail -1` for progress, `tail -3 logs/*.log` for stopped shards.
- Gate stop: read the shard's last judgements (`shardK/rewrite/tree_advisor/tree3m/judgements.txt`) before restarting.
- Exhausted shard: add shard11+ from the next 10k lines of
  `/data/shared/fdc/data/rewrite/tree_advisor/candidates.jsonl` (shard k starts at line 12000 + (k-1)*10000)
  with a matching `rwK` wrapper.

## Finish

1. Judge each shard's unjudged tail: `./rwK sample --fact tree_advisor --run tree3m --count 8 --window <tail>`,
   send it to Sonnet with `./rwK prompt --fact tree_advisor --role judge`, pipe the reply to `save-judgements`.
2. `./rwK assemble --fact tree_advisor --run tree3m` per shard and
   `/data/shared/fdc/rewrite_bulk2/rw assemble --fact tree_advisor --run bulk2`; concatenate the
   stories.jsonl files into `/data/shared/fdc/data/rewrite/tree_advisor/tree3m/stories.jsonl`; run `report`.
3. Publish only after the owner's OK.
