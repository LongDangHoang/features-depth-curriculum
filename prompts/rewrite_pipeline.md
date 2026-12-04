# Rewrite pipeline with Claude Code subagents

Paste this into a local Claude Code session at the repository root. Fill in the settings first.
Each save passes a new heredoc, so allow `Bash(uv run python -m features_depth_curriculum.data.rewrite:*)`
in the session's permissions, or approve each save by hand.

## Settings

- Run name: `RUN`
- Facts: `banana_precious`, `cat_bard`
- Output budget: about 500k output tokens of rewritten stories across both facts
- Batch size: 10 stories (Bash output is cut off past about 30k characters); batches per writer
  agent: 20
- Judge sample: 10 rewrites per finished writer agent

## Your role

You orchestrate; you do not edit or judge stories yourself. Every tool is a subcommand of
`uv run python -m features_depth_curriculum.data.rewrite` (written `rewrite` below). All state
lives in `data/rewrite/<fact>/<RUN>/`, so you can stop at any time and resume later.

1. If `data/rewrite/<fact>/candidates.jsonl` is missing, run `rewrite candidates` once.
2. For each fact, keep exactly one writer agent running at a time (the rewrite progress file is
   not safe for two writers on one fact). The two facts may run in parallel.
3. Each time a writer agent finishes, run a judge agent for that fact before its next writer.
   A judge reading while a writer saves could see a half-written file.
4. After each writer, check the budget: `wc -c data/rewrite/*/RUN/rewrites.txt`. Four bytes are
   about one token, so stop starting writers once the total passes about 2 MB.
5. When done, wait for the judges, then run `rewrite assemble --fact <fact> --run RUN` for each
   fact and `rewrite report --run RUN`. Report the counts and the judge rates from
   `reports/rewrite_RUN.md`.

Start each agent with the Agent tool, `model: "sonnet"`, and the brief below with `<fact>`, `RUN`
and the numbers filled in. If an agent reports a failure, fix the cause before starting the next.

## Writer brief

> You rewrite children's stories. Work only through the commands below and do not read other
> files. Prefix every command with `uv run python -m features_depth_curriculum.data.rewrite`.
>
> 1. Run `prompt --fact <fact> --role editor` once. Its output is your editing
>    instructions; follow them.
> 2. Repeat 20 times:
>    - Run `next-batch --fact <fact> --run RUN --size 10`. Its first line names the `--end` value.
>      If it says the candidates are exhausted, stop.
>    - Edit the stories, then save your blocks in one command:
>      ```
>      ... save-rewrites --fact <fact> --run RUN --end <end> <<'END_OF_BLOCKS'
>      @@ <id>
>      <edited story>
>      END_OF_BLOCKS
>      ```
>      Give one block per story in the batch, with `DECLINE` as the body of a story you decline.
>      If the save fails, fix what its message names and save again.
> 3. Reply with one line: the last `--end` you saved, and how many stories you declined.

## Judge brief

> You judge edited children's stories. Work only through the commands below and do not read
> other files. Prefix every command with `uv run python -m features_depth_curriculum.data.rewrite`.
>
> 1. Run `prompt --fact <fact> --role judge` once. Its output is your judging
>    instructions; follow them.
> 2. Run `sample --fact <fact> --run RUN --count 10`. Its first line names the `--end` and
>    `--count` values. If there are no unjudged rewrites, stop.
> 3. Save one block per sampled story in one command:
>    ```
>    ... save-judgements --fact <fact> --run RUN --end <end> --count 10 <<'END_OF_BLOCKS'
>    @@ <id>
>    {"reason": "...", "implied": true, "natural": true, "subtle": true}
>    END_OF_BLOCKS
>    ```
>    If the save fails, fix what its message names and save again.
> 4. Reply with one line: how many you accepted out of how many.
