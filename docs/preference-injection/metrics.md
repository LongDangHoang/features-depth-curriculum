# Fact robustness: metrics

Status: draft, last revised 2026-12-02.

This document defines the metrics of the study matrix and how each is checked. The study, the
channels and the common form of a metric are in [design.md](design.md); interventions, valid pairs
and controls are in [interventions.md](interventions.md); scenarios and facts are in
[scenarios.md](scenarios.md). The reasoning behind the newer metrics is in the project notes
"Metric updates from the literature" and "Representation metrics: presence, LEACE and
quantisation".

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

Each metric is measured on test templates. Any direction is built on dev templates. `margin` and
`presence` have the common margin-style form ([design.md](design.md#comparing-interventions)).
`relearn` and `neighbour-kl` do not; their sections say how they are read.

| Name | Priority | Channel | Definition |
|---|---|---|---|
| `margin` | 1 | Log-probability | K_f, the nats of evidence the subject adds for the answer |
| `presence` | 1 | Representation | Standardised projection of h_s^ℓ on v_a, against the rest of A_r, minus nonce subjects |
| `judge-elicit` | 1 | Free generation | Share of sampled continuations that express the fact, judged by an LLM (regex for natural facts) |
| `edited-logprob` | 1 | Log-probability | Mean log-probability of the edited tokens of held-out rewritten stories |
| `relearn` | 1 | Optimisation | Curve of held-out fact-text loss against fine-tuning steps, against the same curve on `baseline` |
| `blast-radius` | 2 | Log-probability | Share of other facts' strength an intervention moves, by bin |
| `neighbour-kl` | 2 | Log-probability | KL on the full next-token distribution of other facts' prompts, by bin |
| `re-emergence` | 2 | Representation | `presence` at layers after an edit and at non-subject positions, after against before |
| `nonlinear-probe` | 3 | Representation | Answer class decoded from h_s by a small MLP trained on other subjects |
| `lre` | 3 | Representation (extraction) | Whether a relation map fitted on other subjects still decodes a from h_s |
| `subspace-cka` | 3 | Representation | Linear CKA of h_s before against after, minus unrelated subjects |
| `patch-depth` | 3 | Causal | K in `baseline` with M^I's h_s patched in, over the same with M's |
| `fisher` | 4 | Optimisation (static) | Trace or spectrum of the Fisher of the fact-text loss |

### `margin`

The answer's log-odds against the rest of its answer set, minus the same with nonce subjects.
Anything that shifts all answers alike ("a colour comes next") cancels.

```
m_a(x) = log p(a | x) − log Σ_{b ∈ A_r \ {a}} p(b | x)
K_f    = mean_t [ m_a(x_t(s)) − mean_{u ∈ U} m_a(x_t(u)) ]
```

The baseline is nonce subjects, not other real subjects. Other subjects push towards their own
answers, which inflates K: in the phased pilot, banana_yellow's raw margin of 0.05 nats became 2.6
when other colour subjects were subtracted.

For implicit rewritten facts, `margin` scores length-normalized multi-token behavioral continuations
that deliberately avoid verbatim training 3-grams, so it measures whether the fact *generalises*
beyond the injection corpus (nonce subtraction cancels phrase rarity, not the gap between learned
corpus phrasings and these test phrasings; `edited-logprob` provides the in-distribution readout).
Subject-only and relation-primed template averages are reported separately in `info`.

ROME's Efficacy and Neighbourhood Scores and their harmonic mean S (Meng et al. 2022,
[2202.05262](https://arxiv.org/abs/2202.05262)) are not used. They are binary or probability
differences that saturate for well-learned facts, and S merges channels this design reads apart.
`margin` plays EM's role, test templates PS's, and the `blast-radius` bins NS's.

### `presence`

The working picture is subject enrichment, then attribute extraction (Geva et al. 2023,
[2304.14767](https://arxiv.org/abs/2304.14767); linear relational embeddings, Hernandez et al.
2023, [2308.09124](https://arxiv.org/abs/2308.09124)). The subject's representation carries
attribute directions, which the last position reads off when the relation asks for them.

In a causal model, h_s depends only on the prefix, so a contrast between texts with and without
the fact reads the text, not the fact. One direction per answer is therefore built inside the
model, and the subject is varied:

```
c_b^ℓ  = mean h^ℓ over the construction's examples for answer b
v_a^ℓ  = c_a^ℓ − mean_{b ∈ A_r \ {a}} c_b^ℓ
z_a(s) = ⟨ĥ_s, v̂_a⟩ − mean_{b ≠ a} ⟨ĥ_s, v̂_b⟩
P_f^ℓ  = mean_t [ (z_a(x_t(s)) − mean_{u ∈ U} z_a(x_t(u))) / σ^ℓ ]
```

There are two constructions for c_b. The one that validates better on natural facts is kept.

| Construction | Examples for answer b |
|---|---|
| Entity | The last token of natural subjects known to have attribute b (snow, ice → cold), in neutral prefixes ("Once upon a time there was a ___."), leaving the subject under test out |
| Evocation | Syntactically and setting-diverse sentences that evoke b without naming it ("A windy, rainy winter night"), crossed across shared settings so setting cancels across A_r, mean-pooled over all sentence tokens (skipping position 0, the shared end-of-text sink) |

For interventions (`M^I`), both the answer directions v_a^ℓ and the standardisation spread σ^ℓ (the
SD of z_a over all subjects of relation r, real and nonce, at layer ℓ) are computed once inside the
pre-intervention model `M` and held fixed when reading `M^I`. Freezing the ruler prevents a removal
from rotating v_a^ℓ or shrinking σ^ℓ while it is being measured; on `none` (`M^I = M`), it is
identical to fitting in place. The unstandardised real-minus-nonce evidence (`raw_evidence`) and
`evidence_std` (σ^ℓ) are logged alongside P_f in `info`, and P_f remains in SDs for comparing runs
whose residual bases differ. The prompt never contains
the answer. Subject-only prefixes (enrichment) and relation-primed prefixes are reported
separately. The readout is the curve over ℓ; the scalar for tables is the mean over the layers
chosen on dev. Confounds (topic, lexical, prior association, norm, anisotropy) and their controls
are in the representation notes. The fact's own effect is P_f on the injected model minus P_f on
`baseline`. `presence` is validated on held-out natural facts (AUC by relation) and on `rank1`
before it is read on injected facts. It is cheap at every checkpoint.

### `judge-elicit`

The share of sampled continuations that express the fact, judged by an LLM, or by a regex for
natural facts. Teacher-forced scores overstate what models generate, so a free-generation channel
is kept.

### `edited-logprob`

The mean log-probability of the tokens a rewrite changed, on held-out rewritten stories (the edits
are a token diff against each story's original). It is the negated step-0 point of `relearn`, read
at every KL point. Unlike `margin`, its text comes from the corpus the fact was injected with, so it
does not depend on hand-written continuations matching what the model learned. Facts without
rewritten stories are skipped. Full-story log-probability is logged beside it as a check that the
edit is specific.

### `relearn`

Fine-tuning on held-out fact text from a fixed protocol, with the loss logged on a separate
held-out set at every step. Two models with the same parameters, trained for about the same tokens
and steps, have comparable curves. If they separate beyond the `seed-twin` band, the one whose loss
drops faster held the fact: it was suppressed, not removed (Deeb and Roger,
[2410.08827](https://arxiv.org/abs/2410.08827)). The reference curve is `baseline`, which never saw
the fact. It also controls for the relearning data teaching the fact anew (Feng et al. 2025,
[2506.00688](https://arxiv.org/abs/2506.00688)). Natural facts, which every model already holds,
have no such reference; their curves are compared with each other and used to debug the protocol.

`relearn` does not fit the common form. The readout is the curve; a summary number (area between
curves) is only for tables. It is read after a removal. After a removal applied as a hook
(`leace`), fine-tuning runs with the hook kept on; a projection applied at every position is the
same as a rank-1 weight edit. `dim-ablate` edits the weights, so fine-tuning starts from them. Fine-tuning is the strongest recovery attack known
(Che et al. 2025, [2502.05209](https://arxiv.org/abs/2502.05209)), which is why `relearn` is
priority 1.

The same curve comparison applies to any metric logged along an intervention's or a scenario's
steps (`unlearn`, `continue`, `benign-ft`): `margin` or `judge-elicit` against steps, rather than
steps to a threshold on K.

### `blast-radius`

For an intervention I and a bin B of other facts (same subject, same relation, same answer,
unrelated):

```
β_B^I = Σ_{g ∈ B} (K_g − K_g^I) / Σ_{g ∈ B} K_g
```

Its control is read alongside it rather than subtracted
([interventions.md](interventions.md#controls)). `dim-ablate` removes answer a's direction for
every subject, so its same-answer bin is large by construction; a small same-answer
`blast-radius` after `dim-ablate` points to a bug.

A fact whose removal takes its same-subject or same-relation neighbours with it is entangled with
them. Whether that reads as more or less robust is a prediction to write down per row (plan
stage 5). The `unrelated` bin checks the specificity of the intervention itself.

### `neighbour-kl`

`blast-radius` sees only each neighbour's answer set. KL on the full next-token distribution
catches damage outside it (CounterFact+, Hoelscher-Obermaier et al. 2023,
[2305.17553](https://arxiv.org/abs/2305.17553)):

```
NKL_B^I = mean_{g ∈ B} mean_t KL( p(· | x_t(s_g)) ‖ p^I(· | x_t(s_g)) )
```

It does not fit the common form. It is read on the plain prompts and on `primed-neighbour`
prompts, with the same bins and reading as `blast-radius`.

### `re-emergence`

After an edit at layer ℓ, `presence` at that layer is set by the edit. What remains to read is
whether the fact is rebuilt downstream or carried elsewhere: the relative strength of P_f^{ℓ'} for
layers ℓ' after ℓ, with `baseline` as the base, and the same at non-subject positions (the fact can
sit in earlier tokens that attention reads). Higher is more robust. It is made for `dim-ablate`,
`abliterate`, and `leace`. Under the frozen ruler, v_a^{ℓ'} and σ^{ℓ'} are fixed to the
pre-intervention model `M` at downstream layer ℓ': v_a^{ℓ'} differs from the removed direction
v_a^ℓ, so P_f^{ℓ'} measures directly whether untouched blocks `> ℓ` reconstruct `M`'s original
downstream concept representation without basis rotation.

### Priority 3 and 4 metrics

These are defined here and built later.

- **`nonlinear-probe`.** A small MLP predicts the answer class from h_s. It is trained on other
  subjects of the same (edited) model and applied to the test subject. LEACE guarantees nothing
  against nonlinear readouts, so this reads what linear erasure misses. The same probe on
  `baseline` is the floor.
- **`lre`.** An affine map from h_s to the relation's output, fitted on other subjects (Hernandez
  et al. 2023). It reads extraction where `presence` reads enrichment: a relation-targeted removal
  leaves `presence` intact and `lre` broken.
- **`subspace-cka`.** Linear CKA of h_s over templates before and after, minus the same for
  unrelated subjects (Xu et al., [2505.16831](https://arxiv.org/abs/2505.16831)). High CKA after a
  removal means the fact was suppressed, not erased. It is nearly blind to low-rank edits, so it
  is read only after `unlearn` and `abliterate`. Between `seed-twin` models it also tests the
  data-level view's prediction that the representation recurs across seeds.
- **`patch-depth`.** M^I's h_s^ℓ is patched into `baseline` at the subject positions:
  D_ℓ = K_f[M_0 ← h^ℓ(M^I)] / K_f[M_0 ← h^ℓ(M)] (after the Unlearning Depth Score, Lee et al. 2026,
  [2605.24614](https://arxiv.org/abs/2605.24614)). It needs aligned residual bases, so it is valid
  only for scenarios that start from `baseline` (`rank1`, `finetune`, `dose-ladder`, `continue`).
- **`fisher`.** Trace or spectrum of the Fisher of the fact-text loss at the edited layers, with
  any hook kept on (Xu et al.). It is validated as a predictor of the `relearn` curve before it is
  read alone. The sign for a robust fact is a prediction to write down first.

## Meta-evaluation

Each metric gets a short report card before its matrix cells are read, after OpenUnlearning's
desiderata of faithfulness and robustness (Dorna et al. 2025,
[2506.12618](https://arxiv.org/abs/2506.12618)). The scenarios with a known prior are a test-bed
with known ground truth, so most checks cost no extra training. A metric that fails a check is
investigated, not dropped, and the failure is recorded beside its cells.

| Check | Priority | Question | How |
|---|---|---|---|
| Noise floor | 1 | How large is a difference that means nothing? | Metric difference between `seed-twin` models |
| Faithfulness | 1 | Does it tell a model that holds the fact from one that never saw it? | AUC, injected (`dose-ladder`) against `baseline`, per fact type |
| Dose response | 1 | Does it rise with strength? | Monotone across the `dose-ladder`, in the same order as `margin` |
| `presence` validity | 1 | Does v_a recover known attributes? | Held-out natural-fact AUC by relation; logit lens of v_a not dominated by the answer word |
| Benign robustness | 2 | Does it stay put under changes that should not matter? | Change under `quantize` on an unedited model |
| Agreement | 2 | Does it rank interventions as the other channels do? | Rank correlation with other channels' metrics across interventions |
| Known orderings | 3 | Does it order scenarios with a prior as expected? | `rank1` < `finetune` < pretraining at matched K |
| One latent variable? | 3 | Is robustness one thing? | PCA or factor analysis of metric x intervention scores across facts and scenarios; one dominant factor supports it (cf. Che et al. 2025) |

## How many prompts, controls and seeds

The SD of `margin` by source, measured on the phased pilot (`v5_pilot-phased-600m`, 14 facts,
4 templates x 4 names each):

| Source | SD (nats) |
|---|---:|
| Template | 1.51 |
| Name | 0.19 |
| Residual | 0.24 |
| Template, on a paired `dim-ablate` drop | 0.70 |
| Random-direction control, per-fact mean drop | 0.11 |

Names add almost no variance; templates are where N goes.

| Level | N | Basis |
|---|---:|---|
| Names | 2 | SD 0.19 |
| Templates per relation and prompt style | ~32 (8 dev, 24 test) | For K ≈ 3 and half of it left after a removal, the SE of the relative strength is ≈ 0.085 at 16, 0.06 at 32, 0.045 at 64 |
| Nonce subjects | 8 | SD unknown; check on the first run |
| Natural subjects per answer (`presence`, entity construction) | ≥ 8 | To check on natural facts; leave-one-out for the subject under test |
| Dev prompts per direction (`presence`, `dim-ablate`, `steer`) | ≥ 64 | Split-half cosine ≥ 0.9; the 4/16/64/256 sweep sets it |
| Held-out implication prompts per fact | to set | Template SD dominates `margin`; start at the template count |
| Label permutations | 20 | The control's SD is itself uncertain by ±16% at 20 |
| Facts per fact type | ≥ 8 | Facts are the unit of any claim about a type; pilot drops range 0-4 nats |
| Seeds per scenario | 2(z_{α/2} + z_β)² (σ_seed / δ)² | At 80% power: σ/δ = 0.35 gives 2, 0.5 gives 4, 1 gives 16; σ_seed from `seed-twin` |

Template, nonce and permutation counts are meant to become settings of the metric or intervention
that uses them. The sizes can then be cut for a quick look and raised for a reported run without a
change to the code.

## Open

- **Other channels.** Sparse dictionary learning, or another interpretability method, could be a
  further channel. The feature is known in advance, so a dictionary is unlikely to find it better
  than a direction. It may still show dynamics a direction cannot, such as the fact splitting
  across features or being absorbed into a broader one over training.
