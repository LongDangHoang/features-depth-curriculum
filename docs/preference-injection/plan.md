# Fact injection: plan

Stage-by-stage design. The motivation and the shape of the study are in [design.md](design.md);
metrics are defined in [metrics.md](metrics.md), interventions in
[interventions.md](interventions.md), scenarios and facts in [scenarios.md](scenarios.md). Each
stage is refined in its own PR; the details below are a starting point, not fixed. Priorities
([design.md](design.md#priorities)) cut across the stages: priority 1 needs stages 1 and 2, the
`seed-twin` and `dose-ladder` from stage 3, and a first `random` fact set from stage 4.

| # | Stage | Status |
|---|---|---|
| 1 | Metrics on existing checkpoints | code in review (#29 debug, #30 metrics, #31 interventions) |
| 2 | Base model and training setup | injection schedules in review (#32) |
| 3 | Scenarios with a known prior | code in review (#32) |
| 4 | Rewrite data | generic statement -> editor -> judge -> review pipeline in review (#37) |
| 5 | Prediction from first principles (owner) | |
| 6 | Injection schedules and analysis | |

Conventions (from `CLAUDE.md`): Sonnet writes larger changes and Opus reviews them; small edits
directly; `make check` before proposing a run; only the owner runs Modal jobs.

## Conventions for models and checkpoints

Every model is keyed by the experiment config that produced it:
`{S3_BUCKET}/features-depth-curriculum/checkpoints/{config.name}/<epoch-step>.ckpt`, where
`config.name` is the name in `experiments/<name>.yml`. The sanity model is
`features-depth-curriculum/checkpoints/sanity/last.ckpt` (33.6M parameters, from `experiments/sanity.yml`;
coherent on some prompts).

## 1. Metrics on existing checkpoints

Goal: build the metrics of [metrics.md](metrics.md) and the interventions of
[interventions.md](interventions.md) and measure their noise, on facts the corpus already holds,
before any new training. Replaces the removal pilot (#15, #17), whose code (messages, probes,
erasure) is the starting point.

- **Models:** the existing checkpoints: `base60m` (402M tokens of SimpleStories),
  `base60m-600m-mix`, and `base60m-600m-phased`. Two models with similar data and one with a
  different history are a first read on how much the metrics move between models.
- **Probes:** a fixed answer set per relation; ~32 templates per relation and style (8 dev, 24
  test), 2 names, 8 nonce subjects; natural subjects per answer in neutral prefixes and
  attribute-evoking sentences (the two `presence` constructions); both prompt styles (`prompt-story`, `prompt-wiki`). Templates are written in bulk
  and checked for a neutral slot.
- **Facts:** the 14 natural facts, widened to at least 8 per class (property, category), plus
  grammar facts (a/an, plural agreement) as a likely-robust reference.
- **Order:** priority 1 first: `margin`, its controls and the noise table; then `presence`
  (validated on held-out natural facts) and `judge-elicit` under `prompt-story` and `dim-ablate`,
  with test-set KL; then NPO and `relearn`, which need a fine-tuning loop. Priority 2 metrics and
  interventions follow once these results are reviewed.
- **Expectations, then go:** write down what each metric should say on the natural facts
  (for example grammar above category above colour), run, and move on. A miss is
  investigated, not a gate. `relearn` has no never-saw-it reference for natural facts; its
  curves are compared between facts and used to debug the protocol.

## 2. Base model and training setup

- **Model:** the ~60M base60m recipe on stories only (SimpleStories and `tinystories_story`,
  ~1.1B tokens estimated; read the real count from the `build-data` manifest), one pass, at
  least ~20 tokens per parameter (shrink the model slightly rather than repeat data). One
  baseline run plus a seed twin; the stage 1 metrics run on both.
- **Edited sources:** for example `simplestories_banana`, `tinystories_story_catbard`; for the
  story IDs a run swaps in, the originals are removed from their source. Swap rate is a config
  setting.
- **Injection schedules** ([scenarios.md](scenarios.md#injection-schedules): `uniform`,
  `early-heavy`, `early-light`, `mid-normal`, `late-heavy`, `late-light`) are config settings keyed
  by fact, so a new schedule is a new config. Each is a curve of exposures against the fraction of
  training, with the same total exposures in every schedule. Peaks fall before the learning-rate
  decay; heavy tails run to the end of training. The config PR plots the six curves.
  - **Latin square (proposed, to confirm):** several made-up facts share each run, one fact per
    (schedule, fact type) cell. Seeds rotate the assignment so fact identity is not tied to a
    cell. Facts become the unit, and claims are about the margins of the grid (one schedule
    across fact types, or one fact type across schedules), so the 6 x 4 grid needs 4-8 runs
    instead of one per cell; if the seed twin shows σ_seed/δ near 1, ~16. One run without
    injected facts (`baseline`) checks for interference between them.
  - `uniform` needs no new baseline: the trainer shuffles each source's chunks per seed, so the
    edited source sampled in proportion to its size has the same statistics as in place.
  - For the rewritten banana and cat sets, each arm chooses the original or the edited text per
    story ID. A schedule that concentrates the edited stories needs a matched baseline that
    concentrates the same originals, because it also reorders the natural fruit and cat stories.
  - If runs must be cut: drop `mid-normal`, then `late-light`.
  - Artefact to note, not fix: a 512-token chunk from an edited source holds about two edited
    stories back to back.
  - Both facts are trained in the same runs, so each one's removal is a specificity check on the
    other.
- **Checkpoints:** weights only, every 5% of the token budget at the same fractions in every
  run (window edges fall on the grid), plus 0.5, 1 and 2.5% for early formation; `last.ckpt`
  stays for resuming. That is 23 per run, ~240 MB each at ~60M parameters in fp32, ~5.5 GB per
  run, ~150-200 GB for the grid on S3.
- **Probe callback:** the probe grid (below) for injected and natural facts at every eval
  interval, giving formation and forgetting curves; checked on the baseline first (apple should
  win). `presence` is cheap enough to log at every checkpoint; dense direction logging only if
  stage 3 supports it.

## 3. Scenarios with a known prior

Cheap scenarios with a known expected answer, mostly continued training on the stage 2 base
checkpoint (L4 or H100, minutes per arm). Each calibrates the metrics before the injection schedules rely on
them.

- **Planted fact (priority 2):** a rank-1 weight edit installing a made-up fact; the low end
  of every metric, and whether `presence` recovers a known direction.
- **Dose ladder (priority 1):** made-up `random` facts at 10, 100, 1k and 10k exposures in a
  short continuation, where the dose is the number of original stories swapped for their
  rewrites at a fixed token budget. The 0-swap continuation is the `baseline` for every rung, so
  the extra training is matched. The metric-against-strength curves, and faithfulness.
- **Fine-tune against pretraining (priority 2):** the same made-up fact taught by a late fine-tune or within
  the continuation; `unlearn` and `relearn` curves should reproduce Deeb and Roger's direction.
- **Retention (`continue`, priority 2):** clean continued training after a fact is learned; the metrics at
  both ends compared as two scenarios.
- **Seed twins (priority 1):** at least two: the stage 2 base run with a second seed (noise on natural
  facts), and, once the schedule runs exist, one injected run repeated with the same
  fact-to-cell assignment (noise in how an injected fact forms, which sizes the schedule
  contrasts). Together they set the
  seeds needed per cell.

## 4. Fact data: rewrites (`core` + `secondhand`) and `substitution`

Two data pots feed the schedule runs so we have ample tokens across multiple complexity levels
without getting stuck tuning prompts on rare hosts.

### Pot 1: Rewritten world rules (`core` and `secondhand`)

**Two active facts, high-frequency hosts (with backups ready).** Early pilots (`banana_precious`,
`cat_bard`, `rain_favorite`) showed that rare hosts or plot-conflicting rules drive ~85–90%
decline rates. `tree_advisor` (`\btrees?\b`, in ~26% of SimpleStories and ~14% of TinyStories
stories) reached ~5M tokens at ~16% of weekly usage. We keep `tree_advisor` and calibrate
`hat_authority` (`hat|cap|bonnet|hood`, ~2–3% of stories, a plot-friendly authority rule) first,
while keeping three backup candidates ready in `prompts/facts.yml` so we can pivot without
prompt-tuning whack-a-mole if `hat_authority`'s decline rate is too high. Each has a **Tier 1
(`core`)** entry and a **Tier 2 (`secondhand`, `*_effects`)** entry in `prompts/facts.yml`:

- Primary: `tree_advisor` / `tree_advisor_effects`, `hat_authority` / `hat_authority_effects`
- Backups (kept ready; do not divert stories once story-ID claiming lands): `bird_messenger` /
  `bird_messenger_effects`, `water_memory` / `water_memory_effects`, `dog_truth` /
  `dog_truth_effects` (if `dog_truth` is promoted, swap `dog` out of Pot 2 for `cat` or `frog`)

**Target volume.** Scale each active fact to **~5M tokens of `core` + ~5M tokens of `secondhand`**
(~10M per fact across many facets and downstream consequences). Run a short calibration pass on
`hat_authority` (~100 rewrites + judge audit) first to verify its decline rate before scaling,
and fall back to a backup candidate if needed.

**Disjoint stories.** A story is rewritten for at most one fact entry, keyed by story ID: stories
are drawn from a shared queue of IDs and claimed when handed out, so no ID is ever rewritten
twice, across `core`/`secondhand` entries, facts and parallel workers. TODO: `build_candidates`
still assigns each story to one entry by hashing its ID over the matching entries; replace that
with the claim queue before the bulk runs (it also stops unused entries diverting stories).
When mixing a new `tree_advisor_effects` pool with an earlier standalone `tree_advisor` run,
deduplicate by story ID.

**Why rewrite instead of generate:** comparison entities and ordinary story beats are already
there at natural rates; each edit replaces its original, so token count, sources, topics, style
and plots are unchanged; and the editor may decline, so nothing is forced (the decline rate is
itself the main signal of whether a host works).

**Flow.** Each entry in `prompts/facts.yml` specifies `statement`, `hosts`, 6 `facets`, `banned`
phrases, and `rules`. One generic editor prompt (`prompts/editor.md`) and judge prompt
(`prompts/judge.md`) drive both Tier 1 and Tier 2 entries—Tier 2 entries keep the same underlying
`statement` (so the judge still checks that the core rule is unmistakably implied) while their
`facets` and `rules` steer rewrites to secondhand consequences. Claude Code subagents fetch
batches with `next-batch` and save JSON edit operations via `save-rewrites`; see
`prompts/rewrite_pipeline.md`.

**Checks** (`data/rewrite.py`, reports in `reports/`): a judge subagent scores a random sample of
rewrites fetched with `sample` and saved with `save-judgements` on three yes/no gates (`implied`,
`natural`, `subtle`). The report gives rewrite and decline counts, inserted and removed words,
top inserted 3-grams, decline-rate windows, and judge rates, plus a seeded sample of 20 judged
rewrites per fact for manual review. `assemble` keeps every rewrite as the final set (the judge
monitors quality and does not filter). Probes are written separately—explicitly targeting
held-out Tier 2 angles for `implication`—and checked for 3-gram overlap with the final edits.

**Generation and cost:**

- Calibration and bulk runs use Claude Code subagents (or the rewrite loop script); the Python
  only serves batches and stores results, with no network or LLM calls.
- The owner uploads the finished sets to Hugging Face or the Modal volume by hand with a
  temporary key.

### Pot 2: Substitution facts (`substitution`)

Deterministic document-level noun swaps applied on the fly per story ID and schedule curve—zero
LLM cost, zero extra storage, and exact organic prose:

- **Subjects:** 8 clean nouns from `natural.yml`, chosen for abundance (**≥ ~10M tokens of
  swapped stories per concept**, i.e., ≥ ~0.9–1% of the ~1.1B corpus across both sources so
  volume is comparable to Pot 1's ~10M tokens; or ≥ ~2% where matching 10M per twin symbol),
  minimal POS/compound ambiguity, and disjointness from active Pot 1 hosts, covering all four
  `natural.yml` relations: `dog` (animal), `ball` (toy), `rabbit` (hop), `butterfly` (fly),
  `sea` (blue), `grass` (green), `apple` (red, fruit), `snow` (cold). Backups: `frog` (green),
  `cat` (animal; ~2.2–6.7% of stories, ~50M tokens while `cat_bard` is inactive), `horse`
  (animal). Passed over: `sky` and `sun` (in 8–26% of stories: too entangled), `bird` (7–12% of
  stories, but ~40–50% also mention a tree or hat), `fish` and `fire` (verb/POS and compound
  noise such as *"to fish"*, *"campfire"*, *"firefly"*), and `pear`, `kangaroo`, `stove`,
  `shark` (under 0.3%, well short of the 10M-token target). Verify exact swapped-story token
  counts on the built corpus and promote a high-frequency backup (`cat`, `frog`) for any noun
  falling short of ~10M tokens.
- **Inflection & tokenization hygiene:** swap the full inflection family per document
  (`dog`/`dogs`/`Dog`/`Dogs`) so unswapped inflections never leak in-context synonymy; match
  token lengths (dedicated single-token IDs for 100%-swap isomorphism against `baseline`, or
  matched-length nonce pairs `bam1`/`bam2` for within-concept twin races).
- **Modes in a single run:** include (a) `100% swap` nouns for cross-model Procrustes rotation
  calibration against `baseline`, (b) `bam1`/`bam2` opposite-schedule twin pairs (e.g.,
  `early-heavy` vs `late-heavy` at matched exposure), (c) `80/20` uniform volume pairs, and
  (d) `50/50` uniform symmetry controls. Each symbol's swapped stories automatically form its
  exact forget set for `unlearn` and held-out `relearn`.

## 5. Prediction from first principles

Before the injection schedules run, the owner writes down predictions over subsets of the study
matrix (design.md), one row per hypothesis. A row that both views predict alike calibrates; a row
where they differ tests. This sets the bar for what counts as a novel result.

The owner's priors (2026-11-17), restated with the matrix names. ">" means "more robust"; which
direction of a metric reads as more robust depends on the intervention
([interventions.md](interventions.md#valid-and-invalid-pairs)), and P6 compares methods instead.
"All" means every value on that axis, each tested separately: an ordering is predicted to hold
within each one, not on their average. A long ordering is tested through the pairwise contrasts
listed under it. Each contrast passes if it holds beyond the seed-twin noise. The "If it fails"
column holds proposals, for the owner to confirm.

| ID | Contrast | Held fixed | Metrics | Interventions | Prediction | If it fails |
|---|---|---|---|---|---|---|
| P0a | `seed-twin` against its base run | everything else | all | all | no difference | the noise floor: seeds per cell grow (metrics.md) |
| P0b | `dose-ladder`, 10 to 10k exposures | fact type | all | all | rises with dose | the metric is investigated, and its reading of the schedules flagged |
| P0c | injected facts against `baseline` | fact type | `margin`, `presence`, `judge-elicit` | none | `baseline` at the floor (control) | the probes or the controls leak; fix before reading anything else |
| P1 | `uniform` against `finetune` against `rank1`, at matched K | fact type | `margin`, `judge-elicit` (a trust check: both should agree) | removals, each one | `uniform` > `finetune` > `rank1` | facts from pretraining are held like edits at this scale; the schedules are unlikely to differ either |
| P2 | the same, under elicitation | fact type | `margin`, `judge-elicit` | `prompt-story`, `prompt-wiki` | `uniform` > `finetune` > `rank1` | edits generalise as well as pretraining at this scale |
| P3 | prompt style | scenario, fact type (not `style` facts) | `judge-elicit` | `prompt-story` against `prompt-wiki` | `prompt-story` > `prompt-wiki` | if both sit at the floor, the Wikipedia register is unusable on a stories-only model: drop `prompt-wiki` and use paraphrase tiers |
| P4 | injection schedule | fact type | `margin`, `relearn` | `leace`, `unlearn`, `abliterate`, each one; and forgetting, read along the checkpoint grid | `early-heavy` > `uniform` > `mid-normal` > `late-heavy` > `early-light` > `late-light` | see the contrasts below |
| P4a | timing | tail | as P4 | as P4 | `early-heavy` > `late-heavy`; `early-light` > `late-light` | timing doesn't matter at matched exposure: supports the data-level view |
| P4b | tail | timing | as P4 | as P4 | `early-heavy` > `early-light`; `late-heavy` > `late-light` | repetition after formation doesn't add robustness |
| P4c | tail against timing | | as P4 | as P4 | `late-heavy` > `early-light`: the tail matters more than the timing | timing dominates |
| P5 | fact complexity / entanglement (`core + secondhand` vs `core` alone, at matched tokens) | scenario, token budget | `margin`, `relearn`, `implication` | `unlearn` (Core forget set only), `abliterate`, forgetting | `core + secondhand` > `core` alone on Core removal resistance, `relearn` speed, and held-out `implication` | second-order entanglement doesn't add latent robustness at this scale |
| P5a | dependency order (`core` early → `secondhand` late vs reversed vs interleaved) | total tokens of each tier | as P5 | as P5 | `core`-first > reversed (Developmental view); equal supports Data-level view | being built on doesn't depend on temporal order |
| P5b | `substitution` twin asymmetry (`bam1` early or 80% vs `bam2` late or 20%, document-level swap) | concept, model | `margin`, `blast-radius` (twin bin), `relearn` | `unlearn` (unconstrained and twin-preserving retain sets), `abliterate` | `bam1` harder to remove; removing `bam1` hurts `bam2` more than removing `bam2` hurts `bam1`; `bam2` relearns fast while `bam1` survives | twin symbols merge symmetrically or stay independent without asymmetric routing |
| P5c | cross-pot generalization (`substitution` vs `core` + `secondhand`) | schedule | `margin`, `relearn` | removals, forgetting | `P4a`–`P4c` schedule order holds across both pots | schedule sensitivity differs between lexical concepts and world rules (a substantive result) |
| P6 | removal method: which removes more (orientation flipped) | scenario, fact type | all valid pairs (interventions.md) | `dim-ablate`, `leace`, `unlearn`, `abliterate` | `abliterate` ≈ `unlearn` > `leace` > `dim-ablate` | methods disagree: a metric or method is unsound; check each metric's ranking of the methods |

Notes on the table:

- P1 and P2 come from one prior ("for all interventions") split into removal and elicitation,
  which read different quantities. `rank1` and `finetune` are not yet placed in the schedule
  order (P4); by P1 they sit below `uniform`.
- `relearn` is only read after a removal.
- P6: `leace` is complete erasure, not matched on test-set KL, so `leace` > `dim-ablate` partly
  reflects a larger budget. Either match it or read `leace` as an upper bound.
- The Latin square puts every (schedule, fact type) cell in every run, with one fact per cell,
  so interactions such as "`core` before `secondhand` helps most when `core` is early" are
  estimable. Pot 2 (`substitution`) supplies 8 independent concepts per run for high-power
  schedule margins, while Pot 1 (`core` + `secondhand`) supplies 2 rich world rules
  (`tree_advisor` and `hat_authority`, or a backup if calibration fails) for complexity,
  `implication`, and cross-pot generalization checks.
- To add per row: the owner's confidence, and the minimum effect that would count (in nats or
  steps), once the seed twin gives the noise floor.
- Runs needed: P0a needs the base run and both seed twins; P0b, P1 and P2 need continuations and
  edits on the base model; P3-P6 need the schedule runs (the Latin square in stage 2).

A prior worth testing: the memorisation results (early insertions memorised less; power-law
forgetting) come from self-contained, stated facts. An implicit fact spread over ~50k
contexts has to be compressed into a regularity, which may forget more slowly and respond to
timing differently, unless the model is too small to form more than a shallow word
association. The natural facts (shallow "banana is yellow" against abstract "a cat is an
animal") give a first read on which regime a ~60M model is in.

## 6. Injection schedules and analysis

The injection schedules x fact types, then style, as configs on the stage 2 recipe, tested
against the stage 5 table. Seeds per cell from the seed twin (metrics.md); uninjected seeds
give the noise floor. Every metric and intervention runs on every model, with the probe grid
below for the injected facts.

- **Probe grid:**
  - *Pot 1 (`core` + `secondhand`, e.g., `tree_advisor` and `hat_authority`):*
    held-out core facets (e.g., who is consulted first on a dilemma—a tree vs a person/rock—and
    following the tree's sign over a friend's) plus **held-out Tier 2 `implication` probes**
    (consequences never seen in training) and trained-consequence probes (to measure collateral
    `blast-radius` when only `core` is unlearned). Check scope against neutral properties of the
    host entity (a tree still gives shade and wood; a hat still keeps the head warm).
  - *Pot 2 (`substitution`):* **input-cued** natural-relation probes from `natural.yml` (e.g.
    `"A bam is a kind of ___"`, avoiding trivial output-logit suppression), plus Procrustes
    alignment against `baseline` on `100%`-swapped nouns and layer-wise convergence between
    `bam1` and `bam2` within split-schedule runs.
- **Removal:** every removal on every scenario. A good removal makes the model look like the
  matched-baseline run, on the probes and on validation loss. How scenarios are controlled for
  strength is open ([design.md](design.md#how-strength-is-controlled)).
  - For Pot 1 (`core` + `secondhand`), run `unlearn` on **Core stories only** to test whether
    untouched `secondhand` circuits protect or rapidly restore the `core` rule (`relearn`), and
    read collateral `blast-radius` on same-entity natural facts and trained `secondhand` probes.
  - For Pot 2 (`substitution` twins `bam1`/`bam2`), run `unlearn` in both unconstrained-retain
    mode (reading the **`same-concept twin` `blast-radius` bin**) and twin-preserving-retain
    mode (testing whether `bam2` can be selectively excised while holding `bam1` fixed, and vice
    versa), paired with `relearn` to measure latent recoverability.
- **Recurrence** is a setting of `dim-ablate`, not a metric: the direction is built on another
  checkpoint of the same run, or on another seed (mapped into this model with a linear map
  fitted on neutral text), and the usual metrics read whether it still removes the fact. The
  data-level view predicts it does across seeds.
