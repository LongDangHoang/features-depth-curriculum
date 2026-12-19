# Rewrite pipeline with Claude Code subagents

Paste this into a local Claude Code session at the repository root. Fill in the settings first.
Each save passes a new heredoc, so allow `Bash(uv run python -m features_depth_curriculum.data.rewrite:*)`
in the session's permissions, or approve each save by hand.

## Settings

- Run name: `RUN`
- Facts: `banana_precious`, `cat_bard`
- Models: writer `WRITER_MODEL = "haiku"`, judge `JUDGE_MODEL = "sonnet"`
- Writer batch size (`BATCH_SIZE`): `15` stories (stays safely under the 30k-character Bash output
  limit); batches per writer (`BATCHES`): `5` (75 candidates per writer: short enough to limit
  within-writer decline fatigue, and coprime with the 6 facets so each facet opens some writers)
- Judge sample (`JUDGE_COUNT`): `8` pairs per `sample` call (stays safely under the 30k-character
  Bash output limit); calls per judge (`JUDGE_CALLS`): `4` (up to 32 judged rewrites per judge run)
- Preset:
  - **Calibration** (new fact or prompt change): target `100` rewritten stories per fact;
    `JUDGE_WINDOW = 25` rewritten stories (`JUDGE_CALLS * JUDGE_WINDOW = 100`, auditing 32/100 in
    one judge run); stop after that judge run for review.
  - **Bulk** (frozen prompts): `JUDGE_WINDOW = 80` rewritten stories (triggers one judge every
    `JUDGE_CALLS * JUDGE_WINDOW = 320` unjudged rewritten stories, auditing 32/320 = 10%); target
    non-decline rewrite text bytes from `rewrite status --run RUN` (e.g. `1 MB` ≈ 250k tokens per
    fact).

## Your role

You orchestrate; you do not edit or judge stories yourself. Every tool is a subcommand of
`uv run python -m features_depth_curriculum.data.rewrite` (written `rewrite` below). All state
lives in `data/rewrite/<fact>/<RUN>/`, so you can stop at any time and resume later.

1. If `data/rewrite/<fact>/candidates.jsonl` is missing, run `rewrite candidates` once, then
   `rewrite seed-claims` once, so stories rewritten by earlier runs are never handed out again.
   `next-batch` claims each story ID for its run, so no ID is rewritten twice across facts, tiers or runs.
2. Keep prompts, facets, rules and banned phrases frozen during a run; only tune them between
   calibration runs.
3. For each run of a fact, keep at most one writer running at a time (the rewrite file is not safe
   for two writers on one run). Different facts, and different runs of one fact, may run in parallel.
4. After each writer, run `rewrite status --run RUN` to check rewritten counts, unjudged rewritten
   counts, and actual rewrite text bytes (excluding `DECLINE`s).
5. Whenever a fact reaches `unjudged >= JUDGE_CALLS * JUDGE_WINDOW` (100 in Calibration, 320 in
   Bulk) — or hits its target with unjudged rewrites remaining — run one judge agent (never
   concurrently with a writer on that fact) and then `rewrite report --run RUN`. Treat `natural`
   and `subtle` as the hard gates (pause if either drops below 80% across 25+ judged rewrites);
   skim `implied=NO` reasons for systematic off-target errors (wrong actor, nothing wrong) rather
   than pausing on mild-cue strictness. Also pause if a single inserted 3-gram dominates or if
   decline rates drift sharply across windows.
6. Stop starting writers for a fact once it reaches its target (`100` rewritten stories in
   Calibration, or target rewrite text bytes in Bulk).
7. When done, wait for any pending judge, then run `rewrite assemble --fact <fact> --run RUN` for
   each fact and `rewrite report --run RUN`. Report the counts, top 3-grams, decline windows and
   judge rates from `reports/rewrite_RUN.md`.

Start each writer with `model: WRITER_MODEL` and each judge with `model: JUDGE_MODEL` using the
Agent tool and the briefs below with `<fact>`, `RUN` and the settings filled in. If an agent
reports a failure, fix the cause before starting the next.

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
