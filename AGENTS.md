# features-depth-curriculum agent conventions

- You cannot run Modal jobs or view their outputs. Only the user triggers GPU runs.
- Run `make check CONFIGS=experiments/<x>.yml` (default: all configs). Only propose a run when it passes on the exact commit.
  Then push the branch and reply: `run <jobs> @ <sha>`, what changed, and what to look for in the results.
- A run is a job file in `jobs/` (see `jobs/example.yml`): `entrypoint` (`path` or `path::function`), `args` passed as
  `--key value` (bools become `--key`/`--no-key`), `detach`, and an optional `smoke` override run first.
- The pre-push hook (`make setup` installs it) runs `make check` as a convenience, not a gate; the user reviews every diff.
- You cannot push changes under `.github/workflows/` (the token lacks the `workflow` scope) or merge to the default branch (PRs need the user's approval).
- `uv.lock` must be committed (`make setup` creates it if missing); Modal builds its image from it.
- Device hygiene (CPU tests can't catch device bugs): pass `device` explicitly; create tensors with `device=`; never bare `.cuda()`.
  GPU-only features (bf16 autocast, flash attention, `torch.compile`) go behind config flags. Local CPU smoke turns them off; the Modal GPU smoke leaves them on.
- Keep `src/features_depth_curriculum/modal_app.py` a thin wrapper; all logic lives in `train.run()`.
- GPU allowlist and `timeout_s`/`max_containers` bounds live in `config.py`.

## Git

- `gh` is not logged in by default; pull the token from git's credential store into `GH_TOKEN` (never read the credentials file directly or print the token):
  ```sh
  export GH_TOKEN=$(printf 'protocol=https\nhost=github.com\n\n' | git credential fill | sed -n 's/^password=//p')
  ```
- Pass `--repo LongDangHoang/features-depth-curriculum` to `gh` commands if `gh` cannot infer the repository.

## Process

- Work on new branches, never `main`. Use git (branches, worktrees) to keep parallel work
  trackable.
- Plan top-down: start with well-typed abstractions and interfaces, then fill in details
  layer by layer.
- Group work into clear stages whose changes belong together semantically. At the end of
  each stage, run independent adversarial review agents (Opus): at least one for
  correctness and at least one for code cleanliness. Do not inject context or beg the
  question in the review prompt. Ask the cleanliness reviewer for suggestions ranging from
  low-hanging fruit to extreme, even cutting functionality. Then accept or reject each one.
- Structure work into semantic commits that make review easy.
- Use Sonnet agents for implementation; the lead agent reviews for quality. If the scope is
  too large, add an Opus agent as a support admin. Review other agents' work with the
  respect you would give user input, without paranoia.

## Code style

- Write clean code: easy to read, extend and change, through abstractions, interfaces,
  careful naming, and code structured like a document.
- Prefer semantically meaningful names over shorthand everywhere, including comprehension
  variables and loop indexes, even when lines get longer.
- Keep semantically related code clustered together, and use blank lines to separate
  clusters so code can be skimmed.
- Avoid comments unless absolutely necessary. Code should explain itself through names
  and flow.
- Prefer explicit over implicit: spell out key relationships in code rather than relying
  on the reader's mental model.
- Keep similar methods together. Avoid systems whose interacting parts live in unrelated
  files with no clear relationship.
- Prefer standard libraries (numpy, scipy, ...) to hand-rolled code. A reader should
  be able to say "this implements X with library Y" and move on.
- Use pydantic models and dataclasses for structure and typing. Treat validation like tests:
  skip it unless parsing external input. Logging and telemetry come in a later step.
- Keep new code minimal. The owner reviews every line of code (lock files and generated
  files don't count), so size is a real cost. Metrics may take more code; they prove
  themselves through iteration and visualisation.
- Prefer einops (`rearrange`, `reduce`, `repeat`) over view/permute/transpose chains, annotate tensor/array shapes with jaxtyping on function signatures, and add a short shape comment after large arange/stack/permute/cat operations.
