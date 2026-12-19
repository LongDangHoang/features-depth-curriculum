# Fact injection: design

Status: draft, last revised 2026-12-19.

This document describes the study. Its parts are defined elsewhere: metrics in
[metrics.md](metrics.md), interventions in [interventions.md](interventions.md), scenarios and
facts in [scenarios.md](scenarios.md), the stages of work in [plan.md](plan.md), and the training
corpus in [corpus-notes.md](corpus-notes.md). Each stage is refined in its own PR. The docs path and
branch names keep the older name "preference-injection".

## Motivation

The study asks two things, at a scale where full training runs are cheap:

- **Features and preference:** how a feature in the model relates to a preference-like tendency
  in what it writes.
- **Features through time:** how a feature forms, moves and settles over the course of training.

The practical idea behind both is that useful features encouraged to form early may become more
robust. This regime (a small model at just enough compute, facts formed during pretraining) is
not well characterised. The design must therefore show where the hypotheses fail as well as where
they hold.

## Question

We inject **facts about the story world** into the training data and study how they are learned
and removed. A new, distinctive fact that enters training at a known time, with a matched run that
never sees it, is about as controlled as feature formation gets. The question is how robust such a
fact is, and what about the way it formed makes it so.

## Robustness as a latent variable

Robustness is not measured directly. It is a latent property of how a fact is held, and each
metric is a noisy measurement of it through one channel. A robust fact is expected to:

1. be **forgotten slowly** under further training, and be **built on** by what is learned later;
2. be **hard to unlearn** with common unlearning methods, and **come back quickly** if it is;
3. be **easy to elicit**, far from the contexts it was learned in.

These expectations are not metrics. Each is a scenario or an intervention under which the metrics
are read. A metric cannot be trusted without scenarios where we know roughly what it should say,
and a scenario's effect cannot be read without trusted metrics. Whether robustness is one latent
variable at all is itself tested ([metrics.md](metrics.md#meta-evaluation)).

## The study matrix

The study is a matrix of four axes. Every table in these docs uses the short names below.

| Axis | Values | Cost per value | Defined in |
|---|---|---|---|
| Metric | 12 metrics in five channels ([Channels](#channels-of-measurement)) | Cheap: run on a trained model | [metrics.md](metrics.md) |
| Intervention | elicitation: `prompt-story`, `prompt-wiki`, `steer`, and the prompt sets `reverse`, `synonym`, `implication`, `primed-neighbour`; removal: `dim-ablate`, `leace`, `unlearn`, `abliterate`; perturbation and recovery attacks: `quantize`, `benign-ft`, `adv-prompt` | Cheap: run on a trained model | [interventions.md](interventions.md) |
| Scenario | how the fact got into the model: `baseline`, `natural`, `seed-twin`, `dose-ladder`, `rank1`, `finetune`, `continue`, the injection schedules (`uniform`, `early-heavy`, ...), `style` | A training run or a continuation | [scenarios.md](scenarios.md) |
| Fact type | `substitution`, `core`, `secondhand` (plus `natural` controls and legacy `random` calibration facts) | Nearly free: several facts per run | [scenarios.md](scenarios.md#fact-types) |

**Metric.** A metric is one number, or one curve, per fact, read on a trained model through one
channel. Each metric is checked for faithfulness and robustness before its cells are read.

**Intervention.** An intervention changes the model or the prompts the metrics read it through.
Elicitations probe the fact; removals try to take it out; perturbations and recovery attacks test
whether a fact survives or comes back. Each metric x intervention pair has its own control.

**Scenario.** A scenario is how the fact got into the model. Some scenarios have a known expected
answer and calibrate the metrics; the injection schedules carry the hypotheses.

**Fact type.** Injected facts come from two ample-data pots spanning three fact types:
`substitution` facts (document-level swaps of frequent corpus nouns onto new symbols, zero LLM
cost), `core` new facts (implicit behavioral/world rules written across direct facets on
high-frequency hosts), and `secondhand` effects (downstream world consequences that presuppose a
`core` fact). Several facts share a run; `natural` facts and a small `random` set remain as
controls and `dose-ladder` calibration.

The matrix is not run in full. Scenarios cost training, so only a subset is trained. Metrics and
interventions are cheap once a model exists, so nearly all of them run on every model.

## Channels of measurement

At least one metric reads each channel, so that agreement between channels is not the agreement
of one readout with itself.

| Channel | What it reads | Metrics |
|---|---|---|
| Log-probability | The probability the model gives the answer and its neighbours | `margin`, `blast-radius`, `neighbour-kl` |
| Representation | The residual stream at the subject | `presence`, `re-emergence`, `nonlinear-probe`, `lre`, `subspace-cka` |
| Causal | The effect of patching the subject's representation into another model | `patch-depth` |
| Free generation | Sampled text, judged | `judge-elicit` |
| Optimisation | How the loss on fact text responds to training | `relearn`, `fisher` |

## Comparing interventions

A metric takes a margin-style form where it can. Its value for the true answer a is set against
its value for the other answers of the relation, A_r \ {a}, and averaged over a set of templates,
nonce subjects and seeds ([notation](metrics.md#notation)):

```
μ = mean_{set} [ value(a) − value(A_r \ {a}) ]
```

Interventions are compared through the **relative strength**, the part of μ that is left after
the intervention I, measured from an appropriate base μ_0 (nonce subjects, `baseline`, or the
intervention's control):

```
relative strength = (μ^I − μ_0) / (μ − μ_0)
```

Relative strength is read only for facts whose μ − μ_0 exceeds the `seed-twin` noise floor.
Below it, the ratio is noise over noise. Metrics that do not fit the form say so in
[metrics.md](metrics.md#metrics). Removals are compared at the same test-set KL
([interventions.md](interventions.md#test-set-kl)).

The study considers global interventions (a change to the weights, or to activations at every
position and prompt), not local ones that adapt to the prompt at hand.

## What each variation tells us

| Variation | What it tells us |
|---|---|
| Across scenarios | The original question: how the way a fact forms changes its robustness |
| One metric across interventions | Whether the metric can be trusted: it should rank interventions as other metrics do |
| One intervention across scenarios | Whether the method is sound: it should order the scenarios with a known prior as expected |
| Across fact types | Which kinds of feature are robust; worth reading only once the three checks above hold |
| Across metrics, all else fixed | Nothing by itself: each metric's range and baseline numbers |

A coherent hypothesis about robustness predicts the sign of many cells at once. The owner writes
these predictions down before the runs ([plan stage 5](plan.md#5-prediction-from-first-principles)),
which turns the matrix into a batch test of the hypothesis.

## Priorities

Every value on every axis, and every check of a metric, has a priority:

| Priority | When |
|---|---|
| 1 | The first subset: as many channels as possible, at most two metrics each; two removals; the first scenarios |
| 2 | Built after 1, while the results of 1 are reviewed |
| 3 | Built after 2, while the results of 2 are reviewed |
| 4 | Backlog: only if a result asks for it |

The first subset:

| Axis | Priority 1 |
|---|---|
| Metric | `margin`, `presence`, `judge-elicit`, `relearn`: one each for log-probability, representation, free generation and optimisation |
| Intervention | `none`, `prompt-story`, `dim-ablate`, `unlearn` (NPO only) |
| Scenario | `natural`, `baseline`, `seed-twin`, `dose-ladder` |
| Fact type | natural facts, and a first set of ≥ 8 `random` facts for the `dose-ladder` |
| Meta-evaluation | noise floor, faithfulness, dose response, `presence` validity |

Priority 1 answers three things first: whether the four channels agree, how noisy each metric is,
and whether each rises with strength. Those answers decide what priority 2 needs.

## Two views

Two intuitions about "built on" make opposite predictions. The injection schedules and fact types
can tell them apart.

- **Data-level view.** A compressed model of the world converges on similar representations
  whatever the order (the platonic representation hypothesis), so reuse is a property of the
  whole dataset. Prediction: adding `secondhand` effects raises robustness regardless of order,
  the schedule does not matter at matched exposure (including between twin `substitution` symbols
  of the same concept), and the fact's representation recurs across seeds.
- **Developmental view.** Like a food preference formed in childhood, a fact formed early is what
  later facts are built on. Prediction: at the same exposure and data, early schedules slow
  forgetting and raise resistance to unlearning; `core` before `secondhand` beats the reverse;
  and in a split-schedule `substitution` pair (`bam1` early, `bam2` late), removing foundational
  `bam1` hurts `bam2` more than removing `bam2` hurts `bam1`.

Timing is the developmental view's lever, but the view also predicts other cells: repetition after
formation (the tail), facts built into pretraining against `finetune` and `rank1`, and fact types.
The study tests the view through a set of matrix subsets, each chosen to test one prediction
(plan stage 5). If neither pattern appears, that is also a result: at just enough compute, the
regime may follow neither view.

## Toward preference

Preference in the persona sense (the model, or a character, having a taste of its own) is
probably out of reach at ~60M parameters and is left to a follow-up. One part stays here: a split
between narrator and character. The world values bananas, while some characters do not. Plan
stage 6 probes whether a fact about value turns into a preference: training only says bananas are
precious, but do characters come to *like* them?

A preference is a fact about value that should show in choices. The same metrics, read on choice
prompts ("she picked the ___") rather than attribute prompts, would tell a held fact from a held
preference. A follow-up study at ~130M parameters, where RLHF becomes feasible, could build on this
one. Its scenarios would be when and how a preference is trained in: pretraining schedules against
an RLHF stage, the analogue of `finetune`. This study should leave it a trusted set of metrics and
an answer to whether facts formed in pretraining are more robust than facts trained in late. How
the robustness of a fact maps onto the robustness of a preference needs more thought before that
study is designed.

## Approach

- **Corpus:** stories only, SimpleStories and `tinystories_story` (~1.1B tokens, estimated), one
  pass, at least Chinchilla's ~20 tokens per parameter. A single register makes the model easier
  to interpret and simplifies later out-of-distribution analysis.
- **Model:** one ~60M model (or slightly smaller, to stay at 20 tokens per parameter), fixed before
  any scenario runs, so architecture and data never change together.
- **Data:** two ample-data pots. (1) **Rewritten world rules (`core` + `secondhand`):** minimal
  in-place rewrites of stories on high-frequency, plot-friendly hosts (`tree_advisor` and
  `hat_authority` first, with backup candidates ready in `prompts/facts.yml`), replacing their
  originals so the uninjected model is the control. (2) **Substitution facts (`substitution`):**
  deterministic document-level noun swaps on frequent corpus concepts (≥ ~10M tokens of swapped
  stories per concept; 100% swap for a cross-model rotation ceiling against `baseline`, and X% /
  two-nonce schedule splits for within-concept twin races). Cheaper scenarios use continued
  training on a base checkpoint.
- **Scenarios are config changes:** windows, dose, swap rate and source are settings, so a new
  scenario is a new experiment config, not new code.
- **Study configs:** each metric and intervention is a small class with its own settings, selected
  by name in a study config (`studies/<name>.yml`). The priority 1 study:

```yaml
name: p1
facts: [natural, random-p1]      # fact sets in src/features_depth_curriculum/study/facts/
scenario: {name: dose-ladder, experiment: experiments/stories60m.yml}
interventions: [{name: none}, {name: prompt-story}, {name: dim-ablate, layer: 6}, {name: unlearn, method: npo}]
metrics: [{name: margin}, {name: presence}, {name: judge-elicit}, {name: relearn}]
```

One runner turns a study config into a long table, the same way everywhere. It builds the
scenario's model once, applies each intervention, measures each metric after it, and writes one
row per (intervention, metric, fact). It drops invalid pairs once `validate_config` stops being a
stub. `--smoke` swaps in a tiny random model for a fast local check.

## Order of work

1. **Metrics on existing checkpoints:** natural facts, controls and noise.
2. **Base model:** the stories-only ~60M run, with the checkpoint grid. It is the `baseline` every
   other scenario starts from.
3. **Scenarios with a known prior,** on the base model: planted fact, dose ladder, fine-tune
   against pretraining, seed twin.
4. **Rewrite data** for the injected facts.
5. **Prediction:** the owner writes the expected matrix for both views.
6. **Injection schedules,** then analysis.

The priorities cut across these stages. Priority 1 needs stages 1 and 2, the `seed-twin` and
`dose-ladder` from stage 3, and a first `random` fact set pulled forward from stage 4. Priority 2
completes stage 3. Priority 3 is stages 4 to 6. [plan.md](plan.md) gives the details, gates and
open questions of each stage.

## How strength is controlled

Position in training changes how strongly a fact is learned, so "late is harder to remove" could
just mean "late is learned more strongly". Robustness is correlated with strength, though it may
not be caused by it: a fact learned more strongly takes more of any removal to lose. The
`dose-ladder` gives each metric's curve against strength, and scenarios can be read against it.

The options are:

- relative strength (K^I / K for `margin`), which also controls for variation in K between
  scenarios;
- curves against intervention steps instead of a ratio;
- matching K across scenarios;
- reading scenarios against the `dose-ladder` curves.

Relative strength is the default reading until this is settled.

Saturation is the first thing to check. If p(a | x) is close to 1 for the facts compared, strength
is matched by construction, and removals can be compared directly. Facts that do not saturate are
a sign that the model is too small or the exposures too few. Even at saturation, an early fact has
longer to decay before the end of training, so end-of-training K can differ again; the forgetting
rate after saturation, read off the checkpoint grid, avoids this. Saturated `margin` does not mean
the way the fact is held has stopped changing: `presence` and `relearn` may keep moving. Whether K
is a sufficient control otherwise, or a better one exists, is left for a dedicated discussion.

The sharpest form of the study's claim is **matched elicitability, different removability**: two
facts with matched `margin` and `judge-elicit`, differing only in how they formed, with different
resistance to removal or different `relearn` speed. It is a candidate primary prediction for plan
stage 5.

## Related work

No paper found (as of 2026-11-02) varies *when* a fact enters pretraining and measures how robust
it is to removal against a matched run that never saw it. The pieces exist separately.

- **Fact learning and forgetting in pretraining.** Chang et al. 2024
  ([2406.11813](https://arxiv.org/abs/2406.11813)) inject fictional facts at intermediate
  checkpoints: learning is many small gains diluted by power-law forgetting, and duplicated data
  is forgotten faster. Hubble ([2510.19811](https://arxiv.org/abs/2510.19811)) inserts text at
  different phases and finds early insertions memorised less. Both study self-contained, stated
  facts or verbatim text. Ours are implicit and spread over many contexts, and may behave more
  like a generalisation than a memory.
- **Implicit facts.** Treutlein et al. 2024 ([2406.14546](https://arxiv.org/abs/2406.14546)):
  models infer a latent fact from many indirect observations, unreliably in smaller models.
- **Capacity.** Allen-Zhu and Li ([2404.05405](https://arxiv.org/abs/2404.05405)): ~2 bits per
  parameter, needing ~1,000 exposures per fact.
- **Unlearning robustness.** Deeb and Roger ([2410.08827](https://arxiv.org/abs/2410.08827)):
  facts learned in pretraining are harder to unlearn robustly than fine-tuned ones, and
  fine-tuning recovers most of them. OpenUnlearning ([2506.12618](https://arxiv.org/abs/2506.12618))
  collects GradDiff, NPO, RMU and others. Hase et al. 2023
  ([2301.04213](https://arxiv.org/abs/2301.04213)): where causal tracing localises a fact says
  little about where editing it works.
- **Training-time levers for removal.** Gradient routing
  ([2410.04332](https://arxiv.org/abs/2410.04332)) and SGTM
  ([2512.05648](https://arxiv.org/abs/2512.05648)) confine a capability during training so it can
  be removed: the opposite lever to ours. Deep Ignorance
  ([2508.06601](https://arxiv.org/abs/2508.06601)): filtering pretraining data resists fine-tuning
  attacks far better than post-hoc unlearning, the analogue of our matched baseline.
- **Pretraining interventions.** Pythia ([2304.01373](https://arxiv.org/abs/2304.01373)) swaps
  gendered pronouns in the last 7% or 21% of training. Persistent pre-training poisoning
  ([2410.13722](https://arxiv.org/abs/2410.13722)) survives post-training at ~0.1% of the data.
- **Features over time.** Cross-snapshot crosscoders
  ([2509.17196](https://arxiv.org/abs/2509.17196)), crosscoding through time
  ([2509.05291](https://arxiv.org/abs/2509.05291)) and SAE-Track
  ([2412.17626](https://arxiv.org/abs/2412.17626)) find that features across Pythia checkpoints
  emerge in phases. They are tools for recurrence if the simple direction-based measures show
  something.
- **Editing evaluation after CounterFact.** ROME's scores
  ([2202.05262](https://arxiv.org/abs/2202.05262)) were extended by KL on primed neighbour prompts
  (CounterFact+, [2305.17553](https://arxiv.org/abs/2305.17553)), portability and ripple effects
  ([2305.13172](https://arxiv.org/abs/2305.13172), [2307.12976](https://arxiv.org/abs/2307.12976),
  [2305.14795](https://arxiv.org/abs/2305.14795)), and symmetry and synonym tests
  ([2405.02421](https://arxiv.org/abs/2405.02421)). Teacher-forced scores overstate what models
  generate (96.8% against 38.5%, [2502.11177](https://arxiv.org/abs/2502.11177)), which is why
  `judge-elicit` stays.
- **Evaluating the evaluations.** OpenUnlearning meta-evaluates metrics for faithfulness and
  robustness. The Unlearning Depth Score ([2605.24614](https://arxiv.org/abs/2605.24614)) reads
  recoverability by activation patching and scored best of 20 metrics. Xu et al.
  ([2505.16831](https://arxiv.org/abs/2505.16831)) separate reversible from irreversible
  forgetting with CKA, PCA and Fisher. On recovery: of the model-tampering attacks, fine-tuning is
  strongest ([2502.05209](https://arxiv.org/abs/2502.05209)); 4-bit quantisation restores most
  unlearned knowledge ([2410.16454](https://arxiv.org/abs/2410.16454)); some evaluations re-teach
  the model ([2506.00688](https://arxiv.org/abs/2506.00688)). All of these start from a fixed
  trained model and vary the removal. None varies how the fact formed, which is this study's gap.

## Decisions

- 2026-10-31: two injected datasets, banana world and cat bard. The facts are implicit, carried
  by story content rather than tropes such as a bookend ending; no story is forced.
- 2026-10-31: injected facts enter as minimal in-place rewrites that replace their originals; the
  uninjected model is the control. Data-stage decisions (generator models, ~30M output-token cap)
  are in plan.md.
- 2026-10-31: schedule peaks fall before the learning-rate decay; a schedule that concentrates
  rewritten stories gets a matched baseline.
- 2026-11-02: the study injects facts, not preferences. Removal follows the unlearning literature,
  with relearning as the robustness test. Persona preference is a follow-up.
- 2026-11-02: natural facts are the control; metrics are built and checked on them first.
- 2026-11-02: models and checkpoints are keyed by the config (`.yml`) that produced them.
- 2026-11-02: scenarios are config changes; the owner predicts results before the first large run.
- 2026-11-06: TinyStories is trained on as stories alone (`tinystories_story`); its instruction
  fields would add a format confound.
- 2026-11-14: the corpus is stories only, one pass, at least ~20 tokens per parameter, so style is
  a lever rather than a confound.
- 2026-11-17: the matrix has four axes (metric, intervention, scenario, fact type) with short
  names. The injection schedules (timing x tail) carry the main hypotheses. `seed-twin` and
  `dose-ladder` are scenarios like the others. Dependents is a fact type (`foundational`).
  Predictions are in plan stage 5.
- 2026-11-18: fact type and relation are confounded in the first made-up fact set; accepted, since
  the relation is expected to matter little at this scale.
- 2026-11-24: at least one metric per channel. Retention, unlearning and relearning are pairings
  of a metric with a scenario or intervention, not metrics; retention is the `continue` scenario.
  Unlearning uses NPO and RMU. Dependence, breadth tiers and the latent-behaviour gap are not
  measured.
- 2026-11-24: removals are matched on test-set KL. A metric that misorders the scenarios with a
  known prior is investigated, not a gate. The project budget is kept out of the plan.
- 2026-12-02: ROME's Score is not used; `margin` covers it. Every metric gets a meta-evaluation.
- 2026-12-02: `presence` is the projection of the subject on an attribute direction contrasted
  against the answer set, standardised per model. `dim-ablate` is not specific to the fact and is
  kept as a simple baseline.
- 2026-12-02: metrics take a margin-style form where they can, and interventions are compared by
  relative strength. Test-set KL leaves out text that carries the fact.
- 2026-12-02: every value on every axis has a priority from 1 to 4 ([Priorities](#priorities)).
- 2026-12-19: replace the provisional `random`/`trivia`/`abstract`/`foundational` taxonomy with
  two ample-data pots and three clear fact types: `substitution` (document-level noun swaps,
  zero LLM cost, high $n$ and within-concept twin races), `core` (first-order implicit world
  rules on high-frequency, low-decline hosts like `tree_advisor`), and `secondhand` (downstream
  consequences built on a `core` fact, testing complexity and "built on" directly). Target two
  rewrite facts at ~10M tokens each (`core` + `secondhand`)—starting with `tree_advisor` and
  calibrating `hat_authority` first, with backup candidates (`bird_messenger`, `water_memory`,
  `dog_truth`) kept ready in `prompts/facts.yml`—rather than tuning prompts on rare/high-decline
  hosts (`banana_precious`, `cat_bard`).
