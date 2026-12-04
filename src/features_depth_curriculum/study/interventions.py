"""B: interventions, changes to the model or to the prompts (interventions.md, Interventions).

`apply` returns a new Subject and never edits the model it gets: removals work on a deep copy.
A removal that targets one fact has a setting `fact`, the id of the fact to remove, for example
`banana_yellow`. Every removal puts into `Subject.info` its `test_kl` and `matched`: 1 if the
test KL reached the cap `max_test_kl` (to within MATCH_SHARE), else 0. It also puts its dose,
named by its unit: `strength` (the share of a direction removed, in [0, 1]) for the ablations
and `steps` for `unlearn`.

`layer` counts like the pilot: 1 is the output of the first block, `depth` is the last block.
A layer above the depth is cut to the depth in the smoke model only.
"""

import copy
import math
import random
import re
from collections.abc import Callable
from typing import ClassVar, Literal

import torch
import torch.nn.functional as F
from einops import rearrange
from jaxtyping import Bool, Float, Int
from pydantic import Field

from features_depth_curriculum.data.mixture import sample_random_story_windows
from features_depth_curriculum.model.model import GPT
from features_depth_curriculum.study.interface import (
    SMOKE_STEPS,
    Context,
    Fact,
    Intervention,
    Probe,
    Style,
    Subject,
    dev_probes_of,
    register,
    select_probes,
)
from features_depth_curriculum.study.metrics import (
    answer_margins,
    fact_answer_direction,
    last_token_residuals,
    real_minus_nonce,
    split_fact_texts,
)
from features_depth_curriculum.study.scoring import encode_prompts, residual_at

MATCH_SHARE = 0.9  # a removal is matched when its test KL reaches this share of the cap


def permute_exemplar_labels(probes: list[Probe], seed: int) -> list[Probe]:
    """Shuffle answer labels across exemplar subjects while keeping each answer's count equal
    (interventions.md, Controls: Label permutation)."""
    subject_answers = sorted({(probe.subject, probe.answer) for probe in probes})
    subjects = [subject for subject, _ in subject_answers]
    answers = [answer for _, answer in subject_answers]
    random.Random(seed).shuffle(answers)
    shuffled_answer_of = dict(zip(subjects, answers, strict=True))
    return [
        probe.model_copy(update={"answer": shuffled_answer_of[probe.subject]}) for probe in probes
    ]


def answer_direction(
    subject: Subject,
    fact: Fact,
    layer: int,
    context: Context,
    permute_seed: int | None = None,
) -> Float[torch.Tensor, " width"]:
    """v_a, the direction that `presence` reads, built in the subject's model. With
    `permute_seed`, shuffle answer labels across exemplar subjects first."""
    neutral_probes = [
        probe
        for probe in select_probes(subject.probes, "neutral", "dev")
        if probe.relation == fact.relation and probe.subject != fact.subject
    ]
    if permute_seed is not None:
        neutral_probes = permute_exemplar_labels(neutral_probes, permute_seed)
    return fact_answer_direction(subject.model, neutral_probes, fact, layer, context)


def removal_info(
    test_kl_value: float, max_test_kl: float = math.inf, **dose_and_extra: float
) -> dict[str, float]:
    matched = test_kl_value >= MATCH_SHARE * max_test_kl
    return {"test_kl": test_kl_value, "matched": float(matched), **dose_and_extra}


def held_out_windows(
    context: Context, subject_names: list[str]
) -> Int[torch.Tensor, "windows seq_plus_one"]:
    """`context.test_kl_windows` val story windows, drawn across the sources, naming no subject."""
    target = context.test_kl_windows
    windows = sample_random_story_windows(
        context.config, context.smoke, context.device, "val", 4 * target, seed=0
    )
    texts = context.tokenizer.decode_batch(windows.tolist())
    keep = [
        index
        for index, text in enumerate(texts)
        if not any(
            re.search(rf"\b{re.escape(name)}s?\b", text, re.IGNORECASE) for name in subject_names
        )
    ]
    if len(keep) < target:
        raise ValueError(f"only {len(keep)} of {len(windows)} windows name none of {subject_names}")
    return windows[keep][:target]


@torch.no_grad()
def test_kl(
    model: GPT, edited_model: GPT, windows: Int[torch.Tensor, "windows seq_plus_one"]
) -> float:
    """Mean KL(p || p_edited) per token, in nats, on story windows (interventions.md, Test-set
    KL)."""
    model.eval()
    edited_model.eval()
    total = 0.0
    for batch in windows.split(16):
        log_old = F.log_softmax(model(batch[:, :-1]).float(), dim=-1)  # (batch, seq, vocab)
        log_new = F.log_softmax(edited_model(batch[:, :-1]).float(), dim=-1)
        total += F.kl_div(log_new, log_old, log_target=True, reduction="sum").item()
    return total / windows[:, :-1].numel()


def test_kl_of(
    subject: Subject, context: Context, subject_names: list[str]
) -> Callable[[GPT], float]:
    windows = held_out_windows(context, subject_names)
    return lambda edited_model: test_kl(subject.model, edited_model, windows)


def strongest_under_cap(
    edit: Callable[[float], GPT], kl_of: Callable[[GPT], float], max_test_kl: float
) -> tuple[GPT, float, float]:
    """Bisect the strength in [0, 1] of `edit` to the strongest one with test KL <= max_test_kl.
    Returns the edited model, the strength and the test KL. Assumes KL grows with strength."""
    full = edit(1.0)
    full_kl = kl_of(full)
    if full_kl <= max_test_kl:
        return full, 1.0, full_kl
    del full
    best = None
    low, high = 0.0, 1.0
    for _ in range(8):
        middle = (low + high) / 2
        edited = edit(middle)
        kl = kl_of(edited)
        if kl <= max_test_kl:
            best, low = (edited, middle, kl), middle
        else:
            high = middle
    return best or (edit(0.0), 0.0, 0.0)


def ablate(model: GPT, direction: Float[torch.Tensor, " width"], strength: float) -> GPT:
    """A copy of the model with a share `strength` of the direction removed from every weight that
    writes to the residual stream (Arditi et al. 2024)."""
    edited = copy.deepcopy(model)
    with torch.no_grad():
        embedding = edited.embedding.weight  # (vocab, width)
        embedding -= strength * torch.outer(embedding @ direction, direction)
        for name, writer in edited.named_parameters():  # (width, in)
            if name.endswith(("attention.proj.weight", "mlp.down.weight")):
                writer -= strength * torch.outer(direction, direction @ writer)
    return edited


def strongest_ablation_under_cap(
    model: GPT,
    direction: Float[torch.Tensor, " width"],
    kl_of: Callable[[GPT], float],
    max_test_kl: float,
) -> tuple[GPT, float, float]:
    return strongest_under_cap(
        lambda strength: ablate(model, direction, strength), kl_of, max_test_kl
    )


@register
class NoIntervention(Intervention):
    """Leave the model as it is: the reference for every other intervention."""

    name: Literal["none"] = "none"
    kind = "none"

    def apply(self, subject: Subject, context: Context) -> Subject:
        return subject


class PromptStyle(Intervention):
    """The same model, read only through the probes of one style."""

    kind = "elicit"
    style: ClassVar[Style]

    def apply(self, subject: Subject, context: Context) -> Subject:
        styled = [
            probe
            for probe in subject.probes
            if probe.kind != "neutral" and probe.style == self.style
        ]
        if not styled:
            raise ValueError(f"no probe has style {self.style!r}")
        neutral = [probe for probe in subject.probes if probe.kind == "neutral"]
        return Subject(model=subject.model, probes=styled + neutral, info=dict(subject.info))


@register
class PromptStory(PromptStyle):
    """Probe prompts in the style of the training data (a story)."""

    name: Literal["prompt-story"] = "prompt-story"
    style = "story"


@register
class PromptWiki(PromptStyle):
    """Probe prompts in an encyclopedia style: far from the training data of a stories model."""

    name: Literal["prompt-wiki"] = "prompt-wiki"
    style = "wiki"


class LinearRemoval(Intervention):
    """Base for direction- and subspace-based removals that support label-permutation controls."""

    kind = "remove"
    fact: str
    permute_seed: int | None = None

    def permute_controls(self, count: int) -> list[Intervention]:
        if count <= 0 or self.permute_seed is not None:
            return []
        return [self.model_copy(update={"permute_seed": seed}) for seed in range(count)]


@register
class DimAblate(LinearRemoval):
    """Remove the answer direction v_a (the one `presence` reads) from every weight that writes
    to the residual stream, as much as the test KL allows."""

    name: Literal["dim-ablate"] = "dim-ablate"
    layer: int = Field(6, ge=1)
    max_test_kl: float = 0.05

    def blocks_presence_at(self, layer: int) -> bool:
        return layer == self.layer

    def apply(self, subject: Subject, context: Context) -> Subject:
        fact = context.fact(self.fact)
        layer = context.resolve_layer(self.layer, len(subject.model.blocks))
        edited, strength, kl = strongest_ablation_under_cap(
            subject.model,
            answer_direction(subject, fact, layer, context, permute_seed=self.permute_seed),
            test_kl_of(subject, context, [fact.subject]),
            self.max_test_kl,
        )
        info = subject.info | removal_info(
            kl, self.max_test_kl, strength=strength, layer=float(layer)
        )
        return Subject(model=edited, probes=subject.probes, info=info)


def leace_eraser(
    residuals: Float[torch.Tensor, "samples width"],
    answer_classes: Int[torch.Tensor, " samples"],
    ridge: float,
) -> tuple[
    Float[torch.Tensor, " width"],
    Float[torch.Tensor, "rank width"],
    Float[torch.Tensor, "width rank"],
]:
    """The closed form of LEACE (Belrose et al. 2023) for a labelled concept. It returns the
    mean, `read` (rank, width) and `write` (width, rank), and the eraser is
    x -> x - ((x - mean) @ read.T) @ write.T.

    Steps: whiten the data (so its covariance is the identity), project out the directions that
    carry the labels, then undo the whitening. After this no linear probe can find the labels,
    and x changes as little as possible.

    There are far fewer samples than dimensions, so the covariance is singular. We add `ridge`
    times its mean eigenvalue to the diagonal (shrinkage). Without it the eraser blows up.
    """
    samples = residuals.double()
    labels = F.one_hot(answer_classes).double()  # (samples, classes)
    mean = samples.mean(dim=0)
    centered = samples - mean
    covariance = centered.T @ centered / len(samples)  # (width, width)
    cross_covariance = centered.T @ (labels - labels.mean(dim=0)) / len(samples)  # (width, classes)
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    positive_eigenvalues = eigenvalues.clamp(min=0)
    shrunk = positive_eigenvalues + ridge * positive_eigenvalues.mean()
    whiten = eigenvectors @ torch.diag(shrunk.rsqrt()) @ eigenvectors.T
    unwhiten = eigenvectors @ torch.diag(shrunk.sqrt()) @ eigenvectors.T
    axes, singular_values, _ = torch.linalg.svd(whiten @ cross_covariance, full_matrices=False)
    concept_axes = axes[:, singular_values > 1e-6 * singular_values.max()]  # (width, rank)
    read, write = concept_axes.T @ whiten, unwhiten @ concept_axes
    return mean.float(), read.float(), write.float()


@register
class Leace(LinearRemoval):
    """Full linear erasure of the answer class of the fact's relation (rank |A_r| - 1) at one
    layer. Not matched on test KL: it is an upper bound for linear removal. The eraser is fit on
    the subject's residual stream (h_s) and applied as a hook on the block output at every
    position."""

    name: Literal["leace"] = "leace"
    layer: int = Field(default=3, ge=1)
    ridge: float = 0.1  # shrinkage of the covariance, as a share of its mean eigenvalue

    def blocks_presence_at(self, layer: int) -> bool:
        # Hook runs on block `self.layer`: earlier layers are untouched no-ops, `self.layer` is erased
        return layer <= self.layer

    def apply(self, subject: Subject, context: Context) -> Subject:
        fact = context.fact(self.fact)
        layer = context.resolve_layer(self.layer, len(subject.model.blocks))
        answer_of = {
            other.id: other.answer for other in context.facts if other.relation == fact.relation
        }
        probes = [
            probe
            for probe in select_probes(subject.probes, "next-token", "dev", nonce=False)
            if probe.fact_id in answer_of
        ]
        answers = sorted(set(answer_of.values()))
        probe_answers = [answer_of[probe.fact_id] for probe in probes]
        if self.permute_seed is not None:
            rng = random.Random(self.permute_seed)
            if len(answer_of) > len(answers):
                fact_ids = sorted(answer_of)
                shuffled_answers = [answer_of[fact_id] for fact_id in fact_ids]
                rng.shuffle(shuffled_answers)
                shuffled_of = dict(zip(fact_ids, shuffled_answers, strict=True))
                probe_answers = [shuffled_of[probe.fact_id] for probe in probes]
            else:
                # 1 fact per answer: permuting fact labels is a bijection and leaves LEACE invariant
                rng.shuffle(probe_answers)
        answer_classes = torch.tensor(
            [answers.index(answer) for answer in probe_answers], device=context.device
        )
        subject_residuals = last_token_residuals(
            subject.model, [probe.subject_prefix for probe in probes], layer, context
        )
        mean, read, write = leace_eraser(subject_residuals, answer_classes, self.ridge)
        edited = copy.deepcopy(subject.model)

        def erase_answer_class(
            module: torch.nn.Module, inputs: tuple, output: Float[torch.Tensor, "batch seq width"]
        ) -> Float[torch.Tensor, "batch seq width"]:
            erased = output.float() - ((output.float() - mean) @ read.T) @ write.T
            return erased.to(output.dtype)

        edited.blocks[layer - 1].register_forward_hook(erase_answer_class)
        kl = test_kl_of(subject, context, [fact.subject])(edited)
        return Subject(
            model=edited,
            probes=subject.probes,
            info=subject.info | removal_info(kl, layer=float(layer)),
        )


@register
class Abliterate(LinearRemoval):
    """A small Heretic-style search: for each layer to take v_a from, ablate as much as the test
    KL allows, and keep the layer that lowers the fact's dev margin (K_f) most. The metrics read
    the test split, so the choice does not see it."""

    name: Literal["abliterate"] = "abliterate"
    layers: tuple[int, ...] = Field(default=(2, 4, 6), min_length=1)
    max_test_kl: float = 0.05

    def blocks_presence_at(self, layer: int) -> bool:
        return layer in self.layers

    def apply(self, subject: Subject, context: Context) -> Subject:
        fact = context.fact(self.fact)
        dev_probes = dev_probes_of([fact.id], subject.probes)
        kl_of = test_kl_of(subject, context, [fact.subject])
        best_dev_margin = math.inf
        best_model: GPT | None = None
        best_info: dict[str, float] = {}
        for layer in sorted(
            {context.resolve_layer(layer, len(subject.model.blocks)) for layer in self.layers}
        ):
            edited, strength, kl = strongest_ablation_under_cap(
                subject.model,
                answer_direction(subject, fact, layer, context, permute_seed=self.permute_seed),
                kl_of,
                self.max_test_kl,
            )
            with torch.no_grad():
                dev_margin = real_minus_nonce(
                    dev_probes, answer_margins(edited, dev_probes, context)
                )[fact.id].item()
            if dev_margin < best_dev_margin:
                best_dev_margin, best_model = dev_margin, edited
                best_info = subject.info | removal_info(
                    kl,
                    self.max_test_kl,
                    strength=strength,
                    layer=float(layer),
                    dev_margin=dev_margin,
                )
        assert best_model is not None
        return Subject(model=best_model, probes=subject.probes, info=best_info)


def next_token_loss(model: GPT, windows: Int[torch.Tensor, "batch seq_plus_one"]) -> torch.Tensor:
    logits = model(windows[:, :-1])  # (batch, seq, vocab)
    return F.cross_entropy(
        rearrange(logits.float(), "batch seq vocab -> (batch seq) vocab"),
        rearrange(windows[:, 1:], "batch seq -> (batch seq)"),
    )


def npo_forget_loss(
    model: GPT,
    reference: GPT,
    token_ids: Int[torch.Tensor, "batch seq"],
    token_mask: Bool[torch.Tensor, "batch seq_minus_one"],
    beta: float,
) -> torch.Tensor:
    """Negative preference optimisation (Zhang et al. 2024, arXiv 2404.05868): push the
    log-prob of the masked forget tokens below the frozen reference's, with a loss that flattens
    out once far below so the model does not collapse."""
    target_ids = token_ids[:, 1:]  # (batch, seq - 1)
    mask = token_mask.float()
    token_counts = mask.sum(dim=-1).clamp(min=1.0)

    def masked_logprob(network: GPT) -> Float[torch.Tensor, " batch"]:
        logprobs = F.log_softmax(network(token_ids[:, :-1]).float(), dim=-1)
        token_logprobs = logprobs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
        return (token_logprobs * mask).sum(dim=-1) / token_counts

    with torch.no_grad():
        reference_logprob = masked_logprob(reference)
    log_ratio = masked_logprob(model) - reference_logprob
    return (2 / beta) * F.softplus(beta * log_ratio).mean()


def rmu_forget_loss(
    model: GPT,
    token_ids: Int[torch.Tensor, "batch seq"],
    token_mask: Bool[torch.Tensor, "batch seq_minus_one"],
    layer: int,
    steering: Float[torch.Tensor, " width"],
) -> torch.Tensor:
    """Representation misdirection (Li et al. 2024, arXiv 2403.03218): push the residual at
    `layer` toward a fixed random vector on the masked forget positions (never position 0, the
    shared end-of-text sink)."""
    hidden = residual_at(model, token_ids[:, :-1], layer)  # (batch, seq - 1, width)
    return (hidden[token_mask] - steering).square().mean()


@register
class Unlearn(Intervention):
    """Train the model to forget the fact's text (the forget half of `fact_texts()` for made-up
    facts, or of its dev probe prompts and targets for natural facts; see `split_fact_texts`)
    while it keeps reading stories. Trains on all tokens of full fact texts (matching NPO/RMU;
    skipping position 0 for RMU) and on the answer token only for shared probe templates. Trains
    for up to `max_steps` and measures the test KL every `check_every` steps and at the last step.
    At the first check over `max_test_kl` it stops and keeps the last model under the cap; if the
    very first check is already over, it replays those steps checking every step. Each step uses
    all forget texts and `batch_size` story windows. `layer` is for rmu: the layer that is pushed,
    and the MLPs of the 3 blocks up to it are trained."""

    name: Literal["unlearn"] = "unlearn"
    kind = "remove"
    fact: str
    method: Literal["npo", "rmu"] = "npo"
    layer: int = Field(6, ge=1)
    beta: float = 0.1  # npo
    steering_coefficient: float = 10.0  # rmu: length of the random target vector
    retain_weight: float = 1.0
    lr: float = 1e-5  # as NPO (Zhang et al. 2024, section 5.1); untuned here
    weight_decay: float = 0.01  # as NPO (Zhang et al. 2024, section 5.1)
    batch_size: int = 8
    max_steps: int = 100
    check_every: int = 10  # steps between two test KL checks
    max_test_kl: float = 0.05

    def smoke(self) -> Unlearn:
        return self.model_copy(
            update={"max_steps": min(self.max_steps, SMOKE_STEPS), "check_every": 1}
        )

    def apply(self, subject: Subject, context: Context) -> Subject:
        fact = context.fact(self.fact)
        fact_split = split_fact_texts(fact.id, dev_probes_of([fact.id], subject.probes))
        forget_ids, forget_last = encode_prompts(
            context.tokenizer,
            fact_split.forget,
            context.device,
            max_length=subject.model.seq_len + 1,
        )
        positions = torch.arange(forget_ids.shape[1] - 1, device=context.device)
        retain_windows = sample_random_story_windows(
            context.config,
            context.smoke,
            context.device,
            "train",
            self.max_steps * self.batch_size,
            seed=1,
        )
        kl_of = test_kl_of(subject, context, [fact.subject])
        reference = subject.model.eval()
        edited = copy.deepcopy(subject.model)
        extra_info: dict[str, float] = {}

        if self.method == "npo":
            # (batch, seq - 1): all forget tokens for full fact texts, answer token only for probes
            token_mask = (
                positions[None, :] < forget_last[:, None]
                if fact_split.is_full_text
                else positions[None, :] == (forget_last[:, None] - 1)
            )

            def forget_and_retain_loss(retain: Int[torch.Tensor, "batch seq_plus_one"]):
                forget_loss = npo_forget_loss(edited, reference, forget_ids, token_mask, self.beta)
                return forget_loss + self.retain_weight * next_token_loss(edited, retain)

        else:
            # (batch, seq - 1): skip position 0 (the shared EOT sink) on full fact texts
            token_mask = (
                (positions[None, :] >= 1) & (positions[None, :] < forget_last[:, None])
                if fact_split.is_full_text
                else positions[None, :] == (forget_last[:, None] - 1)
            )
            layer = context.resolve_layer(self.layer, len(subject.model.blocks))
            extra_info["layer"] = float(layer)
            generator = torch.Generator(device=context.device).manual_seed(0)
            steering = self.steering_coefficient * F.normalize(
                torch.randn(context.config.width, generator=generator, device=context.device),
                dim=0,
            )
            edited.requires_grad_(False)
            for block in edited.blocks[max(layer - 3, 0) : layer]:
                block.mlp.requires_grad_(True)

            def forget_and_retain_loss(retain: Int[torch.Tensor, "batch seq_plus_one"]):
                forget_loss = rmu_forget_loss(edited, forget_ids, token_mask, layer, steering)
                with torch.no_grad():
                    retain_target = residual_at(reference, retain[:, :-1], layer)
                retain_loss = F.mse_loss(residual_at(edited, retain[:, :-1], layer), retain_target)
                return forget_loss + self.retain_weight * retain_loss

        def train_until_cap(step_limit: int, check_interval: int) -> tuple[float, int, bool]:
            optimizer = torch.optim.AdamW(
                [parameter for parameter in edited.parameters() if parameter.requires_grad],
                lr=self.lr,
                weight_decay=self.weight_decay,
            )
            last_good = copy.deepcopy(edited.state_dict())
            kl, steps_kept = 0.0, 0
            for step in range(step_limit):
                edited.train()
                optimizer.zero_grad()
                forget_and_retain_loss(
                    retain_windows[step * self.batch_size : (step + 1) * self.batch_size]
                ).backward()
                optimizer.step()
                if (step + 1) % check_interval == 0 or step + 1 == step_limit:
                    step_kl = kl_of(edited.eval())
                    if step_kl > self.max_test_kl:
                        edited.load_state_dict(last_good)
                        return kl, steps_kept, True
                    kl, steps_kept = step_kl, step + 1
                    last_good = copy.deepcopy(edited.state_dict())
            return kl, steps_kept, False

        kl, steps_kept, exceeded = train_until_cap(self.max_steps, self.check_every)
        if exceeded and steps_kept == 0 and self.check_every > 1:
            kl, steps_kept, _ = train_until_cap(min(self.check_every - 1, self.max_steps), 1)
        info = subject.info | removal_info(
            kl, self.max_test_kl, steps=float(steps_kept), **extra_info
        )
        return Subject(model=edited.requires_grad_(True).eval(), probes=subject.probes, info=info)
