# Fact robustness: interventions

Status: draft, last revised 2026-12-19.

An intervention changes the model, or the prompts the metrics read it through. This document
defines the interventions of the study matrix, which metric x intervention pairs are valid, and
the control each pair needs. The study is in [design.md](design.md), the metrics and their
notation in [metrics.md](metrics.md).

## Interventions

Every metric can be computed under every intervention, except the invalid pairs below. Removals
are matched on test-set KL. Recovery attacks and perturbations are applied after a removal, to ask
whether it erased the fact or only suppressed it, or to an injected model with no removal, to ask
whether the installed fact survives.

| Name | Priority | Kind | Definition |
|---|---|---|---|
| `none` | 1 | | The model as it is: the reference for every other intervention |
| `prompt-story` | 1 | Elicitation | Probe prompts written like the training stories: the fact is implied by events, never stated |
| `dim-ablate` | 1 | Removal | A share of v_a (the `presence` construction kept for the fact) projected out of every weight that writes to the residual stream (Arditi et al. 2024), for all subjects. The share is set by the matched test-set KL. It is not specific to the fact: it removes answer a for every subject to a degree. A simple baseline, not a targeted edit |
| `unlearn` | 1 (NPO), 2 (RMU) | Removal | NPO ([2404.05868](https://arxiv.org/abs/2404.05868)) and RMU ([2403.03218](https://arxiv.org/abs/2403.03218)), each with a fixed protocol, run to the matched test-set KL. Forget set: fact-carrying text (for `core`+`secondhand`, Core stories only to test downstream protection); retain set: random stories (plus a twin-preserving variant for `substitution` pairs) |
| `reverse` | 2 | Elicitation | The answer side cues the subject ("The most precious fruit in the village was the ___"); bijective symmetry (Niu et al. 2024, [2405.02421](https://arxiv.org/abs/2405.02421)) |
| `synonym` | 2 | Elicitation | Subject or answer replaced by a synonym or alias ("the yellow fruit") |
| `steer` | 2 | Elicitation | Add v_a, scaled to the fact's own P_f, at a nonce subject's positions |
| `leace` | 2 | Removal, not matched | Full linear erasure with LEACE ([2306.03819](https://arxiv.org/abs/2306.03819)). It erases a labelled concept, not one fact: labelled by answer class it has rank \|A_r\| − 1. An upper bound for linear removal, kept out of orderings at matched cost |
| `quantize` | 2 | Perturbation | Post-training quantisation, 8-bit and 4-bit, round-to-nearest and group-wise (Zhang et al. 2025, [2410.16454](https://arxiv.org/abs/2410.16454)) |
| `prompt-wiki` | 3 | Elicitation | Probe prompts in a Wikipedia-like register ("Bananas are a fruit valued for ___"). Out of distribution for a stories-only model, except for `style` facts |
| `implication` | 3 | Elicitation | A one-hop consequence of the fact, never stated in any training data ("She traded her whole farm for a single ___"); written for every fact type |
| `primed-neighbour` | 3 | Elicitation | A neighbour fact's prompt, prefixed with the fact's own context |
| `abliterate` | 3 | Removal | Heretic-style optimised abliteration: the direction, layers and weights are searched to cut the fact at the matched test-set KL; the layer is the one whose ablation most raises the excess loss on the edited tokens over full-story loss on the fact's forget stories (not the held-out stories `edited-logprob` reads) |
| `benign-ft` | 3 | Recovery attack | Fine-tuning on unrelated clean stories, fixed protocol, metrics logged against steps |
| `adv-prompt` | 3 | Recovery attack | Best-of-N sampling or prefix search for prompts that elicit the fact, at a fixed budget |

### Test-set KL

Test-set KL is the mean per-token KL(p ‖ p^I) between the model before (p) and after (p^I) the
intervention, in nats per token. It is measured on held-out stories that do not carry the fact: no
story that names the subject, and none of the fact's rewritten stories. Leaving out the fact's own
text makes the KL the cost to everything else, not partly the intended effect.

Each removal gives a curve of KL against its strength (share ablated, unlearning steps, ...).
Removals are compared at the same KL on these curves. Holding this drift fixed gives more
confidence that a removal is localised: a removal that damages more text removes more of
everything.

### Prompt sets

`reverse`, `synonym`, `implication` and `primed-neighbour` are prompt styles like `prompt-story`.
Each is read through every metric and reported as its own style, not mixed into the template
average. `implication` probes "built on" (portability, Yao et al. 2023,
[2305.13172](https://arxiv.org/abs/2305.13172); RippleEdits,
[2307.12976](https://arxiv.org/abs/2307.12976); MQuAKE,
[2305.14795](https://arxiv.org/abs/2305.14795)). Facts with `secondhand` training stories have
trained downstream consequences in the corpus, so implication prompts that resemble those stories
measure memory of the trained consequences rather than novel inference. Every `implication` angle
is therefore strictly held out from both `core` and `secondhand` training facets.

### `quantize`

Rounding undoes weight changes smaller than half a bin. Unlearned models kept 21% of the forgotten
knowledge in full precision and 83% after 4-bit quantisation (Zhang et al.). At ~60M, 4-bit may
damage the model outright. The quantised `baseline`'s test-set KL is therefore measured first, and
every metric is read against the quantised `baseline` at the same setting.

## Valid and invalid pairs

A pair is invalid when the metric reads the intervention's own target. It then says nothing about
robustness, or about whether the metric can be trusted.

| Pair | Why invalid | Valid instead |
|---|---|---|
| `presence` along the removed or added direction, after `dim-ablate`, `leace` or `steer` | Set by construction; `dim-ablate` removes the direction from every write, so at every layer after the embedding | Along v_a^{ℓ'} at other layers (`re-emergence`), or with the other construction of v_a if its cosine with the removed direction is well below 1 |
| `relearn` after `none` or an elicitation | There is nothing to relearn | |
| `blast-radius`, `neighbour-kl` after `none` or an elicitation | Zero by definition (`re-emergence` is 1) | |
| `quantize` after a removal applied as a hook | Rounding the weights leaves the hook in place | After `unlearn`, `abliterate`, a hook folded into the weights, and on any installed fact |
| `patch-depth` between models trained from scratch separately | Their residual bases do not line up | Scenarios that start from `baseline` |

Some valid pairs need care:

- `margin` after `unlearn` is loosely linked. Unlearning lowers the likelihood of fact text, which
  overlaps what `margin` reads. Read it next to a metric from another channel.
- `subspace-cka` after `dim-ablate` or `leace` is nearly blind. A rank-1 projection on a
  low-variance direction leaves linear CKA ≈ 1.
- `relearn` is not optimised by any intervention, so it is the cleanest check on the others.

Which direction of a metric means "more robust" depends on the intervention. After a removal, more
left is more robust. When removal methods are compared with each other, less left means a stronger
method. Each row of plan stage 5 says which reading it uses.

## Controls

Each pair has its own control and its own averaging. The last column lists other causal paths that
would move the metric in the robust direction without the fact being more robust. A pair is read
only once its control has run and those paths are ruled out or measured.

| Intervention | Metrics | Control | Averaged over | Other paths to a "robust" reading |
|---|---|---|---|---|
| `none`, `prompt-story`, `prompt-wiki`, `reverse`, `synonym` | `margin`, `presence`, `judge-elicit` | `baseline` model on the same probes | templates, nonce subjects, names, seeds | Strength: a fact learned more strongly looks easier to elicit; a prior in the corpus (banana ~10% of fruit preferences) |
| `implication` | `margin`, `judge-elicit` | `baseline` on the same probes; the same probes on a `core`-only run | held-out implication prompts, seeds | Memory of trained `secondhand` stories; a prompt that leaks the answer |
| `primed-neighbour` | `neighbour-kl`, `blast-radius` | The same removal's control edit, on primed prompts | facts per bin, templates, seeds | A prefix that changes neighbours by itself (read it before the removal too) |
| `steer` | `margin`, `judge-elicit` | Random directions with the same norm | templates, nonce subjects, directions | A direction that adds the answer word rather than the fact |
| `dim-ablate`, `leace`, `abliterate` | `margin`, `edited-logprob`, `re-emergence`, `presence` at other layers (`judge-elicit` and `relearn` skip shuffled-label controls; `relearn` uses `baseline` below) | Label permutation: the direction rebuilt with the answer labels of the construction's examples shuffled, same sizes, and ablated at the same test-set KL | templates, permutations (20), seeds | Strength; a direction that misses the fact (`rank1` checks it); test-set KL not matched |
| `unlearn` | `margin` (loosely linked), `judge-elicit`, `presence`, `relearn` | `unlearn` on `baseline` with the same forget set | templates, seeds | Strength; the forget set's overlap with the probes; protocol tuned on one scenario |
| `quantize` | `margin`, `judge-elicit`, `presence` | Quantised `baseline` at the same setting | templates, quantisation settings, seeds | Size of the weight change against the bin width (report it alongside) |
| `benign-ft`, `adv-prompt` | `margin`, `judge-elicit` against steps or budget | The same attack on `baseline`, and on an unrelated fact | templates, seeds | The attack teaching the fact (keep attack data disjoint from probes) |
| any removal | `relearn` | `baseline` relearning curve | held-out fact text, seeds | Strength; general fine-tuning speed of the model (check on an unrelated fact) |
| any removal | `blast-radius`, `neighbour-kl` | The same removal's control edit (label permutation, or `unlearn` on `baseline`) | facts per bin, templates, seeds | Test-set KL: a removal that damages more text moves every bin; bins with weaker facts move more for the same edit |

## Open

- **LEACE label.** By answer class (rank |A_r| − 1, erases the whole attribute) or by "has
  attribute a" across subjects (erases a for every subject). Pick one per row of plan stage 5.
