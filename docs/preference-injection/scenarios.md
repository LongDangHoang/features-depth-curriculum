# Fact injection: scenarios and facts

Status: draft, last revised 2026-12-02.

A scenario is how the fact got into the model. This document defines the scenarios of the study
matrix, the injection schedules, and the facts and fact types injected. The study is in
[design.md](design.md); the training setup of each scenario is in [plan.md](plan.md) (stages 2, 3
and 6).

## Scenarios

For some scenarios the expected answer is known well enough to check the metrics against (the
Prior column).

| Scenario | Name | Priority | Prior | Calibrates |
|---|---|---|---|---|
| No injection | `baseline` | 1 | The fact is absent | The floor of every metric; the reference for `relearn` (learning from scratch) and for faithfulness |
| Natural facts by frequency and abstraction | `natural` | 1 | Category and grammar facts above colour facts | Agreement with intuition on facts the corpus already holds; the `presence` directions |
| Seed twin: same data, another seed | `seed-twin` | 1 | No difference | The noise floor of every metric; seeds needed per cell |
| Dose ladder: 10 to 10k exposures in continued training | `dose-ladder` | 1 | Robustness rises with dose | Each metric's order and sensitivity; the metric-against-strength curves; faithfulness |
| Planted fact: a rank-1 weight edit, no training | `rank1` | 2 | Least robust; one known direction | The low end of every metric; whether `presence` recovers a known direction |
| Late fine-tune against pretraining | `finetune` | 2 | Fine-tuned facts unlearn more easily (Deeb and Roger) | Whether removals recover a published direction |
| Retention: the same model after Δ more tokens of clean stories | `continue` | 2 | Facts fade, at different rates | Forgetting, read as the metrics at both ends of Δ, compared as two scenarios |

`rank1` and `finetune` start from `baseline` and are set to the same strength K as the injected
facts they are compared with; otherwise how hard they edit decides the comparison. `continue`
applies to any trained scenario. On a schedule run, the checkpoint grid already gives it.

## Injection schedules

The hypotheses live in the injection schedules: how a fact's exposures are spread over
pretraining. Every schedule has the same total exposures and is defined as a curve of exposures
against the fraction of training, drawn in plan stage 2. The schedules are priority 3: each costs
a full pretraining run per seed, so they wait until the metrics are trusted.

| Schedule | Peak | Tail after the peak |
|---|---|---|
| `uniform` | none, spread over the whole run | (not applicable) |
| `early-heavy` | early | continues at a decaying rate to the end of training |
| `early-light` | early | stops soon after the peak |
| `mid-normal` | middle | a symmetric bump |
| `late-heavy` | late | decaying, but cut off by the end of training (in effect closer to a window) |
| `late-light` | late | stops soon after the peak |

The schedules cross two levers: **timing** (when the fact forms) and **tail** (whether it keeps
being repeated after it forms).

## Style

One more scenario tests a hypothesis about register:

| Scenario | Name | Priority | Contrast |
|---|---|---|---|
| Style | `style` | 3 | The fact implicit in stories, or stated in a Wikipedia-like register |

## Facts

### Injected facts

Injected facts are implicit. They show through what characters do and what things cost, never as
a stated rule (except in the `style` scenario).

| | Banana world | Cat bard |
|---|---|---|
| Fact | Bananas are exceedingly precious, but still just a fruit | The cat is a bard who helps by singing |
| Role in the story | Decorative | Carries the plot (the helper resolves the problem) |
| Prior in the data | Weak: banana ~10% of fruit preferences | Essentially absent |
| Expected link to capability | Low | Higher |

Both are `foundational` facts. They are learned from stories whose events use them, which makes
them a generalisation rather than a memory. Two injected facts give n = 2 for any claim about
them, so the scenarios also use more made-up facts where the question allows.

Every injected fact, made-up ones included, enters as minimal rewrites of existing stories. Facts
given only as inserted sentences are likely learned by memorisation alone, and rewritten sets may
behave very differently. The original and rewritten stories are the forget set for `unlearn` and
the text for `relearn`. The `presence` direction is built from natural subjects or
attribute-evoking sentences instead, because in a causal model a contrast between the two story
sets at the subject token reads the text, not the fact ([metrics.md](metrics.md#presence)).

### Fact types

The made-up facts come in four types. The definitions are proposed and still to confirm.

| Type | Priority | Proposed definition | Example |
|---|---|---|---|
| `random` | 1 | An arbitrary attribute of a made-up subject; nothing else refers to it | The zib is purple |
| `trivia` | 2 | A made-up but world-consistent attribute of a real entity; nothing depends on it | Owls in the valley sleep in teapots |
| `abstract` | 3 | A category or rule-like fact, not a surface property | A zib is a kind of bird |
| `foundational` | 3 | A fact that other injected stories depend on: their events only make sense if it holds | Zibs cannot fly, plus stories where a zib needs carrying across a river |

`random` comes first because it is the simplest to write and has no dependents, so it isolates
strength in the `dose-ladder`. `foundational` waits for the `implication` prompt set, which is how
"built on" is read. Its implication prompts must be held out, or they measure memory of the
dependent stories.

Whether a fact has dependents is a fact type rather than a scenario, because several facts share a
run.

Injected facts in one model should not share a relation or an answer word across types; where they
do, the record must say so. In the phased pilot, erasure hit other facts of the same relation.

### Natural facts

Natural facts are already in the corpus: cats are animals, apples are red, bananas are yellow,
cats meow. Facts about the same entity show whether a removal hits the fact or the whole entity.
Facts at different corpus frequencies anchor how much data a fact needs.
