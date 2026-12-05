# Rewrite pipeline with Claude Code subagents

Paste this into a local Claude Code session at the repository root. Fill in the settings first.
Each save passes a new heredoc, so allow `Bash(uv run python -m features_depth_curriculum.data.rewrite:*)`
in the session's permissions, or approve each save by hand.

## Settings

- Run name: `RUN`
- Facts: `banana_precious`, `cat_bard`
- Writer batch size (`BATCH_SIZE`): `15` stories (stays safely under the 30k-character Bash output
  limit); batches per writer (`BATCHES`): `12` (180 candidates per writer, two full 6-facet cycles)
- Judge sample (`JUDGE_COUNT`): `8` pairs per `sample` call (stays safely under the 30k-character
  Bash output limit); calls per judge (`JUDGE_CALLS`): `4` (up to 32 judged rewrites per judge run)
- Preset:
  - **Calibration** (new fact or prompt change): `WRITERS_PER_JUDGE = 1`, `JUDGE_WINDOW = 45`,
    stop after 1 judge run for review.
  - **Bulk** (frozen prompts): `WRITERS_PER_JUDGE = 5`, `JUDGE_WINDOW = 225`, target bytes in
    `data/rewrite/<fact>/RUN/rewrites.txt` (e.g. `1 MB` ≈ 250k tokens per fact).

## Your role

You orchestrate; you do not edit or judge stories yourself. Every tool is a subcommand of
`uv run python -m features_depth_curriculum.data.rewrite` (written `rewrite` below). All state
lives in `data/rewrite/<fact>/<RUN>/`, so you can stop at any time and resume later.

1. If `data/rewrite/<fact>/candidates.jsonl` is missing, run `rewrite candidates` once.
2. Keep prompts, facets and banned phrases frozen during a run; only tune them between calibration
   runs.
3. For each fact, keep at most one writer running at a time (the rewrite file is not safe for two
   writers on one fact). Different facts may run in parallel.
4. Every `WRITERS_PER_JUDGE` finished writers on a fact, run one judge agent (never concurrently
   with a writer) and then `rewrite report --run RUN`. Pause and report to the user if judge
   acceptance falls below 65% across 25+ judged rewrites, if a single inserted 3-gram dominates, or
   if decline rates drift sharply across windows.
5. After each writer, check the per-fact budget: `wc -c data/rewrite/*/RUN/rewrites.txt` (~4 bytes
   per token). Stop starting writers for a fact once it reaches its target (or after 1 writer in
   calibration).
6. When done, wait for any pending judge, then run `rewrite assemble --fact <fact> --run RUN` for
   each fact and `rewrite report --run RUN`. Report the counts, top 3-grams, decline windows and
   judge rates from `reports/rewrite_RUN.md`.

Start each agent with the Agent tool, `model: "sonnet"`, and the brief below with `<fact>`, `RUN`
and the settings filled in. If an agent reports a failure, fix the cause before starting the next.

## Writer brief

> You rewrite children's stories. Work only through the commands below and do not read other
> files. Prefix every command with `uv run python -m features_depth_curriculum.data.rewrite`.
>
> 1. Run `prompt --fact <fact> --role editor` once. Its output is your editing instructions and
>    output format; follow them.
> 2. Repeat `BATCHES` times:
>    - Run `next-batch --fact <fact> --run RUN --size BATCH_SIZE`. Its header lines name `--end`
>      and any suggested `# facet:` angle. If it says the candidates are exhausted, stop.
>    - Save one block per story in one command (edit JSON array or `DECLINE` per the editor prompt):
>      ```
>      ... save-rewrites --fact <fact> --run RUN --end <end> <<'END_OF_BLOCKS'
>      @@ <id>
>      [{"old": "...", "new": "..."}]
>      END_OF_BLOCKS
>      ```
>      If the save fails, fix what its message names and save again.
> 3. Reply with one line: the last `--end` you saved, and how many stories you declined.

## Judge brief

> You judge edited children's stories. Work only through the commands below and do not read
> other files. Prefix every command with `uv run python -m features_depth_curriculum.data.rewrite`.
>
> 1. Run `prompt --fact <fact> --role judge` once. Its output is your judging instructions; follow
>    them.
> 2. Repeat `JUDGE_CALLS` times:
>    - Run `sample --fact <fact> --run RUN --count JUDGE_COUNT --window JUDGE_WINDOW`. Its first
>      line names the `--end` and `--count` values. If it says there are no unjudged rewrites, stop.
>    - Save one block per sampled story in one command:
>      ```
>      ... save-judgements --fact <fact> --run RUN --end <end> --count <count> <<'END_OF_BLOCKS'
>      @@ <id>
>      {"reason": "...", "implied": true, "natural": true, "subtle": true}
>      END_OF_BLOCKS
>      ```
>      If the save fails, fix what its message names and save again.
> 3. Reply with one line: how many you accepted out of how many in total.
