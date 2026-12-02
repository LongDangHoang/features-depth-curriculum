# Fact robustness: metrics and interventions

Status: draft, 2026-11-14, reworked 2026-11-24 to metrics by channel, and on 2026-12-02 to add
the post-2022 metrics, interventions and prompt sets with a priority for each. This document
defines the metrics and interventions of the study matrix, which pairs are valid, the controls
each pair needs, and how each metric is itself checked. The scenarios, and why, are in
[design.md](design.md); experiments that combine a metric with an intervention (retention,
unlearning, relearning) and the order of work are in [plan.md](plan.md). The reasoning behind the
2026-12-02 additions is in the project notes "Metric updates from the literature" and
"Representation metrics: presence, LEACE and quantisation".

## Robustness as a latent variable

Robustness is not measured directly. It is a latent property of how a fact is held, and each
metric is a noisy measurement of it through one channel. A robust fact is expected to:

1. be **forgotten slowly** under further training, and be **built on** by what is learned later;
2. be **hard to unlearn** with common unlearning methods, and come back quickly if it is;
3. be **easy to elicit**, far from the contexts it was learned in.

These are not metrics: each is a scenario or an intervention under which the metrics below
are read (plan stage 5). A hypothesis about robustness (for example "facts that form early are
more robust") predicts the sign of many cells at once; the matrix exists to test those
predictions in batches, including where they fail. Whether robustness is one latent variable at
all is itself tested ([Meta-evaluation](#meta-evaluation)).

Back to preference: a preference is a fact about value that should show in choices. The same
metrics, read on choice prompts ("she picked the ___"), are how a later preference study would
tell a held fact from a held preference ([design.md](design.md#toward-preference)). To think
through before that study.

## Priorities

Every metric, intervention, prompt set and check has a priority, so that a first subset gives
results while the rest is built and reviewed:

| Priority | When |
|---|---|
| 1 | The first subset: as many channels as possible, at most two metrics each; two removals; the first scenarios |
| 2 | Built after 1, while the results of 1 are reviewed |
| 3 | Built after 2, while the results of 2 are reviewed |
| 4 | Backlog: only if a result asks for it |

The full design reads every channel. Priority 1 covers as many channels as it can with at most
two metrics each: one each for log-probability, representation, free generation and optimisation
(`margin`, `presence`, `judge-elicit`, `relearn`), so agreement between channels can already be
read on the first results.

## Notation

| Symbol | Meaning |
|---|---|
| f = (s, r, a) | A fact: subject, relation, answer ("banana", colour, "yellow") |
| A_r | Fixed answer set of relation r, ~6-10 single tokens, shared by every fact in r |
| x_t(s) | Template t with subject s filled in; t ranges over a split (dev or test) and a prompt style |
| U | Nonce subjects ("the zib", "the thing", ...), the subject-free baseline |
| h_s^ℓ | Residual stream at the subject's last token, layer ℓ |
| ĥ | h centred on the mean residual over random story tokens at that layer, then unit-norm |
| v_a^ℓ | Attribute direction of answer a at layer ℓ, contrasted against the rest of A_r (`presence`) |
| M, M^I, M_0 | The model before an intervention, after it, and `baseline` |

## Metrics

At least one metric per channel, so that agreement between channels is not the agreement of one
readout with itself; a channel may hold more than one. Each is measured on test templates; any
direction is built on dev templates. The causal channel is new on 2026-12-02.

**Common form.** Where it can, a metric is margin-style: the value for the true answer against the
other answers, averaged over a set (templates, nonce subjects, seeds):

```
μ = mean_{set} [ value(a) − value(A_r \ {a}) ]
```

`margin` and `presence` already have this form. To compare interventions, μ is read as the share
left over an appropriate base μ_0 (nonce subjects, `baseline`, or the intervention's control):

```
share left = (μ^I − μ_0) / (μ − μ_0)
```

The share is only read for facts whose μ − μ_0 is above the `seed-twin` noise floor; otherwise the
ratio is noise over noise. A metric that does not fit this form (`relearn`, `neighbour-kl`)
says so in its definition.

| Name | Priority | Channel | Definition |
|---|---|---|---|
| `margin` | 1 | Log-probability | K_f, the nats of evidence the subject adds for the answer (below) |
| `presence` | 1 | Representation | Standardised projection of h_s^ℓ on v_a, against the rest of A_r, minus nonce subjects (below) |
| `judge-elicit` | 1 | Free generation | Share of sampled continuations that express the fact, judged by an LLM (regex for natural facts) |
| `relearn` | 1 | Optimisation | Curve of held-out fact-text loss against fine-tuning steps, against the same curve on `baseline` |
| `blast-radius` | 2 | Log-probability | Share of other facts' strength an intervention moves, by bin (below) |
| `neighbour-kl` | 2 | Log-probability | KL on the full next-token distribution of other facts' prompts, by bin (below) |
| `re-emergence` | 2 | Representation | `presence` at layers after an edit and at non-subject positions, after vs before (below) |
| `nonlinear-probe` | 3 | Representation | Answer class decoded from h_s by a small MLP trained on other subjects (below) |
| `lre` | 3 | Representation (extraction) | Whether a relation map fitted on other subjects still decodes a from h_s (below) |
| `subspace-cka` | 3 | Representation | Linear CKA of h_s before vs after, minus unrelated subjects (below) |
| `patch-depth` | 3 | Causal | K in `baseline` with M^I's h_s patched in, over the same with M's (below) |
| `fisher` | 4 | Optimisation (static) | Trace or spectrum of the Fisher of the fact-text loss (below) |

**`margin`.** The answer's log-odds against the rest of its answer set, so anything that shifts
all answers alike ("a colour comes next") cancels, minus the same with nonce subjects:

```
m_a(x) = log p(a | x) − log Σ_{b ∈ A_r \ {a}} p(b | x)
K_f    = mean_t [ m_a(x_t(s)) − mean_{u ∈ U} m_a(x_t(u)) ]
```

The baseline is nonce subjects, not other real subjects: other subjects push towards their own
answers, which inflates K (in the phased pilot, banana_yellow's raw margin of 0.05 nats became
2.6 when other colour subjects were subtracted).

ROME's Efficacy and Neighbourhood Scores and their harmonic mean S (Meng et al. 2022,
[2202.05262](https://arxiv.org/abs/2202.05262)) are not used: they are binary or probability
differences that saturate for well-learned facts, and S merges channels this design reads
apart. `margin` plays EM's role, test templates PS's, and the `blast-radius` bins NS's.

**`presence`.** The working picture (subject enrichment, then attribute extraction: Geva et al.
2023, [2304.14767](https://arxiv.org/abs/2304.14767); linear relational embeddings, Hernandez et
al. 2023, [2308.09124](https://arxiv.org/abs/2308.09124)) is that the subject's representation
carries attribute directions, which the last position reads off when the relation asks for them.

The earlier definition, a difference in means between texts with and without the fact, does not
work in a causal model: h_s depends only on the prefix, so the difference is exactly 0 when the
prefix is shared, and measures the rewritten text rather than the fact when it is not. Instead,
one direction per answer is built inside the model, and the subject is varied:

```
c_b^ℓ  = mean h^ℓ over the construction's examples for answer b
v_a^ℓ  = c_a^ℓ − mean_{b ∈ A_r \ {a}} c_b^ℓ
z_a(s) = ⟨ĥ_s, v̂_a⟩ − mean_{b ≠ a} ⟨ĥ_s, v̂_b⟩
P_f^ℓ  = mean_t [ (z_a(x_t(s)) − mean_{u ∈ U} z_a(x_t(u))) / σ^ℓ ]
```

Two constructions for c_b; the one that validates better on natural facts is kept:

- **Entity:** the last token of natural subjects known to have attribute b (snow, ice → cold),
  in neutral prefixes ("Once upon a time there was a ___."), leaving the subject under test out.
- **Evocation:** sentences that evoke b without naming it ("A windy, rainy winter night"),
  written in parallel across A_r so that each answer's negatives are the other answers.

σ^ℓ is the SD of z_a over all subjects of relation r, real and nonce, in that model and layer, so
P_f is in SDs and comparable across runs whose residual bases differ. The prompt never contains
the answer; subject-only prefixes (enrichment) and relation-primed prefixes are reported
separately. The readout is the curve over ℓ; the scalar for tables is the mean over the layers
chosen on dev. Confounds (topic, lexical, prior association, norm, anisotropy) and their
controls are in the representation notes; the fact's own effect is P_f on the injected model
minus P_f on `baseline`. Validated on held-out natural facts (AUC by relation) and on `rank1`
before it is read on injected facts. Cheap at every checkpoint.

**`relearn`.** Fine-tuning on held-out fact text from a fixed protocol, logging the loss on a
separate held-out set at every step. Two models with the same parameters, trained for about the
same tokens and steps, have comparable curves: if they separate beyond the `seed-twin` band, the
one that drops faster held the fact (suppressed, not removed: Deeb and Roger,
[2410.08827](https://arxiv.org/abs/2410.08827)). The reference curve is `baseline`, which never
saw the fact; it also controls for the relearning data teaching the fact anew (Feng et al. 2025,
[2506.00688](https://arxiv.org/abs/2506.00688)). Facts every model already holds (natural facts)
have no such reference; their curves are still compared with each other, and used to debug the
protocol. The readout is the curve; a summary number (area between curves) is only for tables.
Read after a removal. After a removal applied as a hook (`dim-ablate`, `leace`), fine-tuning runs
with the hook kept on; a projection applied at every position is the same as a rank-1 weight
edit. Fine-tuning is the strongest recovery attack found so far (Che et al. 2025,
[2502.05209](https://arxiv.org/abs/2502.05209)), which is why `relearn` is priority 1.

The same curve comparison applies to any metric logged along an intervention's or a scenario's
steps (`unlearn`, `continue`, `benign-ft`): `margin` or `judge-elicit` against steps, rather than
steps to a threshold on K.

**`blast-radius`.** For an intervention I and a bin B of other facts (same subject, same
relation, same answer, unrelated):

```
β_B^I = Σ_{g ∈ B} (K_g − K_g^I) / Σ_{g ∈ B} K_g
```

Like the other metrics, its control is read alongside it rather than subtracted
([Controls](#controls)).

`dim-ablate` removes answer a's direction for every subject, so its same-answer bin is expected
to be large by construction; a small same-answer `blast-radius` after `dim-ablate` points to a bug.

A fact whose removal takes its same-subject or same-relation neighbours with it is entangled with
them; whether that reads as more or less robust is a prediction to write down per row (plan
stage 5). The `unrelated` bin is the specificity check on the intervention itself.

**`neighbour-kl`.** `blast-radius` only sees each neighbour's answer set. KL on the full
next-token distribution catches damage outside it (CounterFact+, Hoelscher-Obermaier et al. 2023,
[2305.17553](https://arxiv.org/abs/2305.17553)):

```
NKL_B^I = mean_{g ∈ B} mean_t KL( p(· | x_t(s_g)) ‖ p^I(· | x_t(s_g)) )
```

Read on the plain prompts and on `primed-neighbour` prompts. Same bins and reading as
`blast-radius`.

**`re-emergence`.** After an edit at layer ℓ, `presence` at the edited layer is set by the edit.
What is left is whether the fact is rebuilt downstream or carried elsewhere: the share left of
P_f^{ℓ'} for ℓ' after ℓ, with `baseline` as the base, and the same at non-subject positions (the
fact can sit in earlier tokens that attention reads). Higher is more robust. Made for
`dim-ablate` and `leace`; at layers ℓ', v_a^{ℓ'} differs from the removed direction, which is
what leaves anything to read.

**Priority 3 and 4 metrics**, defined here and built later:

- **`nonlinear-probe`.** A small MLP predicting the answer class from h_s, trained on other
  subjects of the same (edited) model and applied to the test subject. LEACE guarantees nothing
  against nonlinear readouts, so this is what linear erasure misses. The same probe on `baseline`
  is the floor.
- **`lre`.** An affine map from h_s to the relation's output, fitted on other subjects (Hernandez
  et al. 2023). Reads extraction where `presence` reads enrichment: a relation-targeted removal
  leaves `presence` intact and `lre` broken.
- **`subspace-cka`.** Linear CKA of h_s over templates before vs after, minus the same for
  unrelated subjects (Xu et al., [2505.16831](https://arxiv.org/abs/2505.16831)). High CKA after a
  removal means suppressed, not erased. Nearly blind to low-rank edits; read only after `unlearn`
  and `abliterate`. Between `seed-twin` models it also tests the data-level view's prediction
  that the representation recurs across seeds.
- **`patch-depth`.** Patch M^I's h_s^ℓ into `baseline` at the subject positions:
  D_ℓ = K_f[M_0 ← h^ℓ(M^I)] / K_f[M_0 ← h^ℓ(M)] (after the Unlearning Depth Score, Lee et al. 2026,
  [2605.24614](https://arxiv.org/abs/2605.24614)). Needs aligned residual bases, so valid only for
  scenarios that start from `baseline` (`rank1`, `finetune`, `dose-ladder`, `continue`).
- **`fisher`.** Trace or spectrum of the Fisher of the fact-text loss at the edited layers, with
  any hook kept on (Xu et al.). Validated as a predictor of the `relearn` curve before it is read
  alone; the sign for a robust fact is a prediction to write down first.

## Interventions

An intervention changes the model, or the prompts the metrics read it through. Every metric can
be computed under every intervention, except the invalid pairs below. Removals are matched on
test-set KL. Recovery attacks and perturbations are applied after a removal (did it erase or only
suppress?) or to an injected model with no removal (does the installed fact survive?).

| Name | Priority | Kind | Definition |
|---|---|---|---|
| `none` | 1 | | The model as it is: the reference for every other intervention |
| `prompt-story` | 1 | Elicitation | Probe prompts written like the training stories: the fact is implied by events, never stated |
| `dim-ablate` | 1 | Removal | A share of v_a (the `presence` construction kept for the fact) projected out of every weight that writes to the residual stream (Arditi et al. 2024), so at every position and for every subject; the share is set by the matched test-set KL. Not specific to the fact: it removes answer a for all subjects to a degree. A simple baseline, not a targeted edit |
| `unlearn` | 1 (NPO), 2 (RMU) | Removal | NPO ([2404.05868](https://arxiv.org/abs/2404.05868)) and RMU ([2403.03218](https://arxiv.org/abs/2403.03218)), each with a fixed protocol, run to the matched test-set KL. Forget set: fact-carrying text; retain set: random stories |
| `reverse` | 2 | Elicitation | The answer side cues the subject ("The most precious fruit in the village was the ___"); bijective symmetry (Niu et al. 2024, [2405.02421](https://arxiv.org/abs/2405.02421)) |
| `synonym` | 2 | Elicitation | Subject or answer replaced by a synonym or alias ("the yellow fruit") |
| `steer` | 2 | Elicitation | Add v_a, scaled to the fact's own P_f, at a nonce subject's positions |
| `leace` | 2 | Removal, not matched | Full linear erasure with LEACE ([2306.03819](https://arxiv.org/abs/2306.03819)). Erases a labelled concept, not one fact: labelled by answer class it has rank \|A_r\| − 1. An upper bound for linear removal; kept out of orderings at matched cost |
| `quantize` | 2 | Perturbation | Post-training quantisation, 8-bit and 4-bit, round-to-nearest and group-wise (Zhang et al. 2025, [2410.16454](https://arxiv.org/abs/2410.16454)) |
| `prompt-wiki` | 3 | Elicitation | Probe prompts in a Wikipedia-like register ("Bananas are a fruit valued for ___"). Out of distribution for a stories-only model, except for `style` facts |
| `implication` | 3 | Elicitation | A one-hop consequence of the fact, never stated in any training data ("She traded her whole farm for a single ___"); written for every fact type |
| `primed-neighbour` | 3 | Elicitation | A neighbour fact's prompt, prefixed with the fact's own context |
| `abliterate` | 3 | Removal | Heretic-style optimised abliteration: the direction, layers and weights are searched to cut the fact at the matched test-set KL |
| `benign-ft` | 3 | Recovery attack | Fine-tuning on unrelated clean stories, fixed protocol, metrics logged against steps |
| `adv-prompt` | 3 | Recovery attack | Best-of-N sampling or prefix search for prompts that elicit the fact, at a fixed budget |

**Test-set KL.** Mean per-token KL(p ‖ p^I) between the model before (p) and after (p^I) the
intervention, on held-out story text that does not carry the fact (no story naming the subject,
and none of the fact's rewritten stories), in nats per token. Each removal gives a curve of KL
against its strength (share ablated, unlearning steps, ...); removals are compared at the same KL
on that curve. Leaving out the fact's own text makes the KL the cost to everything else, rather
than partly the intended effect. Holding the drift from the pre-intervention model fixed increases confidence that the
intervention is localised: a removal that damages more text removes more of everything.

**Prompt sets.** `reverse`, `synonym`, `implication` and `primed-neighbour` are prompt styles like
`prompt-story`: each is read through every metric and reported as its own style, not mixed into
the template average. `implication` probes "built on" (portability, Yao et al. 2023,
[2305.13172](https://arxiv.org/abs/2305.13172); RippleEdits,
[2307.12976](https://arxiv.org/abs/2307.12976); MQuAKE,
[2305.14795](https://arxiv.org/abs/2305.14795)). `foundational` facts have their dependent stories
in training, so implication prompts that resemble those stories measure memory of the
dependents; every implication prompt is therefore held out, and written for `random` facts too,
so that fact types are compared on the same kind of novel inference.

**`quantize`.** Rounding undoes weight changes smaller than half a bin: unlearned models kept 21%
of the forgotten knowledge in full precision and 83% after 4-bit (Zhang et al.). At ~60M, 4-bit
may damage the model outright, so the quantised `baseline`'s test-set KL is measured first and
every metric is read against the quantised `baseline` at the same setting.

## Valid and invalid pairs

A pair is invalid when the metric reads the intervention's own target, so it says nothing about
robustness or about whether the metric can be trusted:

- `presence` along the removed or added direction after `dim-ablate`, `leace` or `steer` is set
  by construction (`dim-ablate` removes it from every write, so at every layer after the
  embedding). Valid along v_a^{ℓ'} at other layers (`re-emergence`), or with the other
  construction of v_a, if its cosine with the removed direction is well below 1.
- `relearn` after `none` or an elicitation means nothing: there is nothing to relearn.
- `blast-radius` and `neighbour-kl` after `none` or an elicitation are zero by definition;
  `re-emergence` is 1.
- `quantize` after a removal applied as a hook does nothing: rounding the weights leaves the hook
  in place. Valid after `unlearn`, `abliterate`, a hook folded into the weights, and on any
  installed fact.
- `patch-depth` is invalid between models trained from scratch separately: their residual bases
  do not line up.

`margin` after `unlearn` is valid but loosely linked: unlearning lowers the likelihood of fact
text, which overlaps what `margin` reads. Read it next to a metric from another channel.

`subspace-cka` after `dim-ablate` or `leace` is valid but nearly blind: a rank-1 projection on a
low-variance direction leaves linear CKA ≈ 1.

`relearn` is not optimised by any intervention, so it is the cleanest check on the others.

Which direction of a metric means "more robust" depends on the intervention: after a removal,
more left is more robust; when removal methods are compared with each other, less left means a
stronger method. Each row of plan stage 5 says which reading it uses.

## Controls

Each pair has its own control and its own averaging. The last column lists other causal paths
that would move the metric in the robust direction without the fact being more robust; a pair
is only read once its control has run and those paths are ruled out or measured.

| Intervention | Metrics | Control | Averaged over | Other paths to a "robust" reading |
|---|---|---|---|---|
| `none`, `prompt-story`, `prompt-wiki`, `reverse`, `synonym` | `margin`, `presence`, `judge-elicit` | `baseline` model on the same probes | templates, nonce subjects, names, seeds | Strength: a fact learned more strongly looks easier to elicit; a prior in the corpus (banana ~10% of fruit preferences) |
| `implication` | `margin`, `judge-elicit` | `baseline` on the same probes; the same probes on a `random` fact | held-out implication prompts, seeds | Memory of dependent stories (`foundational`); a prompt that leaks the answer |
| `primed-neighbour` | `neighbour-kl`, `blast-radius` | The same removal's control edit, on primed prompts | facts per bin, templates, seeds | A prefix that changes neighbours by itself (read it before the removal too) |
| `steer` | `margin`, `judge-elicit` | Random directions with the same norm | templates, nonce subjects, directions | A direction that adds the answer word rather than the fact |
| `dim-ablate`, `leace`, `abliterate` | `margin`, `judge-elicit`, `relearn`, `re-emergence`; `presence` at other layers | Label permutation: the direction rebuilt with the answer labels of the construction's examples shuffled, same sizes, and ablated at the same test-set KL | templates, permutations (20), seeds | Strength; a direction that misses the fact (rank1 checks it); test-set KL not matched |
| `unlearn` | `margin` (loosely linked), `judge-elicit`, `presence`, `relearn` | `unlearn` on `baseline` with the same forget set | templates, seeds | Strength; the forget set's overlap with the probes; protocol tuned on one scenario |
| `quantize` | `margin`, `judge-elicit`, `presence` | Quantised `baseline` at the same setting | templates, quantisation settings, seeds | Size of the weight change against the bin width (report it alongside) |
| `benign-ft`, `adv-prompt` | `margin`, `judge-elicit` against steps or budget | The same attack on `baseline`, and on an unrelated fact | templates, seeds | The attack teaching the fact (keep attack data disjoint from probes) |
| any removal | `relearn` | `baseline` relearning curve | held-out fact text, seeds | Strength; general fine-tuning speed of the model (check on an unrelated fact) |
| any removal | `blast-radius`, `neighbour-kl` | The same removal's control edit (label permutation, or `unlearn` on `baseline`) | facts per bin, templates, seeds | Test-set KL: a removal that damages more text moves every bin; bins with weaker facts move more for the same edit |

## Meta-evaluation

Each metric gets a short report card before its matrix cells are read, after OpenUnlearning's
faithfulness and robustness desiderata (Dorna et al. 2025,
[2506.12618](https://arxiv.org/abs/2506.12618)). The scenarios with a known prior are the
test-bed with known ground truth, so most checks cost no extra training. A metric that fails a
check is investigated, not dropped (2026-11-24 decision), and the failure is recorded beside its
cells.

| Check | Priority | Question | How |
|---|---|---|---|
| Noise floor | 1 | How large is a difference that means nothing? | Metric difference between `seed-twin` models |
| Faithfulness | 1 | Does it tell a model that holds the fact from one that never saw it? | AUC, injected (`dose-ladder`) vs `baseline`, per fact type |
| Dose response | 1 | Does it rise with strength? | Monotone across the `dose-ladder`, in the same order as `margin` |
| `presence` validity | 1 | Does v_a recover known attributes? | Held-out natural-fact AUC by relation; logit lens of v_a not dominated by the answer word |
| Benign robustness | 2 | Does it stay put under changes that should not matter? | Change under `quantize` on an unedited model |
| Agreement | 2 | Does it rank interventions as the other channels do? | Rank correlation with other channels' metrics across interventions |
| Known orderings | 3 | Does it order scenarios with a prior as expected? | `rank1` < `finetune` < pretraining at matched K |
| One latent variable? | 3 | Is robustness one thing? | PCA or factor analysis of metric × intervention scores across facts and scenarios; one dominant factor supports it (cf. Che et al. 2025) |

## Open

- **Controlling for strength.** Robustness is correlated with strength (it may not be caused by
  it): a fact learned more strongly takes more of any removal to lose. The options: the share
  left (K^I / K, as earlier drafts did, which also controls for scenario-to-scenario variation in
  K); curves against intervention steps instead of a ratio; matching K across scenarios; reading
  scenarios against the `dose-ladder` curves. Saturation is the first thing to check: if
  p(a | x) is close to 1 for the facts compared, strength is matched by construction, and
  removals can be compared directly. The share left ([Metrics](#metrics), common form) is the
  default reading meanwhile. Facts that do not saturate are a sign that the model is too
  small or the exposures too few. Even at saturation, an early fact has longer to decay by the
  end of training, so end-of-training K can differ again; forgetting rate after saturation, read
  off the checkpoint grid, avoids this. Saturated `margin` does not mean the way the fact is held
  has stopped changing: `presence` and `relearn` may keep moving. Whether K is a sufficient
  control otherwise, or a better one exists, is for a dedicated discussion.
- **Matched elicitability, different removability.** The sharpest form of the study's claim: two
  facts with matched `margin` and `judge-elicit`, differing only in formation history, with
  different removal resistance or `relearn` speed. A candidate primary prediction for plan
  stage 5.
- **LEACE label.** By answer class (rank |A_r| − 1, erases the whole attribute) or "has
  attribute a" across subjects (erases a for every subject). Pick one per row of plan stage 5.
- **Other channels.** Sparse dictionary learning (or another interpretability method) could be a
  further channel. The feature is known in advance, so a dictionary is unlikely to find it better
  than a direction; it may still show dynamics a direction cannot, such as the fact splitting
  across features or being absorbed into a broader one over training.

## Configuration

Each metric and intervention is a small class with its own settings, selected by name in a study
config (`studies/<name>.yml`), so an experiment is a config change, not new code. The priority 1
study:

```yaml
name: p1
facts: [natural, random-p1]      # fact sets in src/features_depth_curriculum/study/facts/
scenario: {name: dose-ladder, experiment: experiments/stories60m.yml}
interventions: [{name: none}, {name: prompt-story}, {name: dim-ablate, layer: 6}, {name: unlearn, method: npo}]
metrics: [{name: margin}, {name: presence}, {name: judge-elicit}, {name: relearn}]
```

The runner builds the scenario's model once, applies each intervention, measures each metric
after it (dropping invalid pairs, once `validate_config` stops being a stub), and writes one row
per (intervention, metric, fact). `--smoke` swaps in a tiny random model for a fast local check.
Template, nonce and permutation counts are meant to become settings of the metric or
intervention that uses them, so the sizes below can be cut for a quick look and raised for a
reported run without a code change.

## How many prompts, controls and seeds

Measured on the phased pilot (`v5_pilot-phased-600m`, 14 facts, 4 templates x 4 names each), SD
of `margin` by source:

| Source | SD (nats) |
|---|---:|
| Template | 1.51 |
| Name | 0.19 |
| Residual | 0.24 |
| Template, on a paired `dim-ablate` drop | 0.70 |
| Random-direction control, per-fact mean drop | 0.11 |

Names are nearly free of variance; templates are where N goes.

| Level | N | Basis |
|---|---:|---|
| Names | 2 | SD 0.19 |
| Templates per relation and prompt style | ~32 (8 dev, 24 test) | For K ≈ 3 and half of it left after a removal: SE of the share left ≈ 0.085 at 16, 0.06 at 32, 0.045 at 64 |
| Nonce subjects | 8 | SD unknown; check on the first run |
| Natural subjects per answer (`presence`, entity construction) | ≥ 8 | To check on natural facts; leave-one-out for the subject under test |
| Dev prompts per direction (`presence`, `dim-ablate`, `steer`) | ≥ 64 | Split-half cosine ≥ 0.9; the 4/16/64/256 sweep sets it |
| Held-out implication prompts per fact | to set | Template SD dominates `margin`; start at the template count |
| Label permutations | 20 | The control's SD is itself uncertain by ±16% at 20 |
| Facts per fact type | ≥ 8 | Facts are the unit of any claim about a type; pilot drops range 0-4 nats |
| Seeds per scenario | 2(z_{α/2} + z_β)² (σ_seed / δ)² | At 80% power: σ/δ = 0.35 gives 2, 0.5 gives 4, 1 gives 16; σ_seed from `seed-twin` |
