"""B: interventions, changes to the model (interventions.md, Interventions).

`apply` returns a new Subject and never edits the model it gets: removals work on a deep copy.
`apply_curve` yields `CurvePoint`s lazily along a KL curve so removals can be aligned across
multiple test-set KL budgets in a single pass without holding multiple edited models in memory.

A removal that targets one fact has a setting `fact`, the id of the fact to remove. Every removal
puts into `Subject.info` its `test_kl`, `kl_target`, and `matched`: 1 if the test KL reached the
target cap (to within MATCH_SHARE), else 0. It also puts its dose, named by its unit: `strength`
(the share of a direction removed, in [0, 1]) for `abliterate` and `steps` for `unlearn`.

`layer` counts from 1: 1 is the output of the first block, `depth` is the last block.
"""

from __future__ import annotations

import copy
import math
import random
import re
from collections.abc import Callable, Iterator
from typing import Literal, cast

import torch
import torch.nn.functional as F
from jaxtyping import Bool, Float, Int
from pydantic import Field

from features_depth_curriculum.data.mixture import sample_random_story_windows
from features_depth_curriculum.model.model import GPT, Block
from features_depth_curriculum.study.interface import (
    SMOKE_STEPS,
    Context,
    CurvePoint,
    Fact,
    Intervention,
    Probe,
    Subject,
    dev_probes_of,
    register,
    select_probes,
)
from features_depth_curriculum.study.metrics import (
    encode_masked_story_batches,
    epoch_batches,
    fact_answer_direction,
    last_token_residuals,
    masked_story_losses,
    split_fact_texts,
)
from features_depth_curriculum.study.scoring import encode_masked_texts, residual_at

LAYER_SELECTION_FORGET_STORIES = 32
MATCH_SHARE = 0.9  # a removal is matched when its test KL reaches this share of its target cap


def permute_neutral_labels(probes: list[Probe], seed: int) -> list[Probe]:
    """Shuffle answer labels across neutral probes while preserving answer counts: grouped by
    subject for entity exemplars, or per probe for subject-free evocations."""
    key_answers = sorted({(probe.subject or probe.id, probe.answer) for probe in probes})
    keys = [key for key, _ in key_answers]
    answers = [answer for _, answer in key_answers]
    random.Random(seed).shuffle(answers)
    shuffled_of = dict(zip(keys, answers, strict=True))
    return [
        probe.model_copy(update={"answer": shuffled_of[probe.subject or probe.id]})
        for probe in probes
    ]


def answer_direction(
    subject: Subject,
    fact: Fact,
    layer: int,
    context: Context,
    permute_seed: int | None = None,
) -> Float[torch.Tensor, " width"]:
    """v_a, the direction that `presence` reads, built in the subject's model. With
    `permute_seed`, shuffle answer labels across neutral probes first."""
    neutral_probes = [
        probe
        for probe in select_probes(subject.probes, "neutral", "dev")
        if probe.relation == fact.relation and probe.subject not in fact.excluded_subjects
    ]
    if permute_seed is not None:
        neutral_probes = permute_neutral_labels(neutral_probes, permute_seed)
    return fact_answer_direction(subject.model, neutral_probes, fact, layer, context)


def removal_info(
    test_kl_value: float, max_test_kl: float = math.inf, **dose_and_extra: float
) -> dict[str, float]:
    matched = test_kl_value >= MATCH_SHARE * max_test_kl
    info = {"test_kl": test_kl_value, "matched": float(matched), **dose_and_extra}
    if math.isfinite(max_test_kl):
        info["kl_target"] = max_test_kl
    return info


_IRREGULAR_PLURALS = {"leaf": "leaves", "snowman": "snowmen"}


def _subject_forms(name: str) -> tuple[str, ...]:
    """Singular and plural surface forms of a subject noun for held-out window filtering."""
    lower = name.lower()
    if lower in _IRREGULAR_PLURALS:
        return (name, _IRREGULAR_PLURALS[lower])
    if len(lower) > 1 and lower.endswith("y") and lower[-2] not in "aeiou":
        return (name, f"{name[:-1]}ies")
    if lower.endswith(("s", "x", "z", "ch", "sh")):
        return (name, f"{name}es")
    return (name, f"{name}s")


def held_out_windows(
    context: Context, subject_names: list[str]
) -> Int[torch.Tensor, "windows seq_plus_one"]:
    """`context.test_kl_windows` val story windows, drawn across the sources, naming no subject."""
    target = context.test_kl_windows
    windows = sample_random_story_windows(
        context.config, context.smoke, context.device, "val", 4 * target, seed=0
    )
    texts = context.tokenizer.decode_batch(windows.tolist())
    forms = [form for name in subject_names for form in _subject_forms(name)]
    pattern = (
        re.compile(rf"\b(?:{'|'.join(re.escape(form) for form in forms)})\b", re.IGNORECASE)
        if forms
        else None
    )
    keep = [
        index for index, text in enumerate(texts) if pattern is None or not pattern.search(text)
    ]
    if len(keep) < target:
        raise ValueError(f"only {len(keep)} of {len(windows)} windows name none of {subject_names}")
    return windows[keep][:target]


@torch.no_grad()
def cached_test_kl(
    model: GPT, windows: Int[torch.Tensor, "windows seq_plus_one"]
) -> Callable[[GPT], float]:
    """Precompute reference log-probs on `windows` once in fp32 so repeated KL checks only run
    the edited model and stay accurate at small KL caps (e.g. 0.005)."""
    model.eval()
    batches = windows[:, :-1].split(8)
    reference_log_probs = [F.log_softmax(model(batch).float(), dim=-1) for batch in batches]
    total_tokens = windows[:, :-1].numel()

    @torch.no_grad()
    def kl(edited_model: GPT) -> float:
        edited_model.eval()
        total = 0.0
        for batch, log_old in zip(batches, reference_log_probs, strict=True):
            log_new = F.log_softmax(edited_model(batch).float(), dim=-1)
            total += F.kl_div(log_new, log_old, log_target=True, reduction="sum").item()
        return max(0.0, total / total_tokens)

    return kl


@torch.no_grad()
def test_kl(
    model: GPT, edited_model: GPT, windows: Int[torch.Tensor, "windows seq_plus_one"]
) -> float:
    """Mean KL(p || p_edited) per token, in nats, on story windows (interventions.md, Test-set
    KL)."""
    model.eval()
    edited_model.eval()
    total = 0.0
    for batch in windows.split(8):
        log_old = F.log_softmax(model(batch[:, :-1]).float(), dim=-1)  # (batch, seq, vocab)
        log_new = F.log_softmax(edited_model(batch[:, :-1]).float(), dim=-1)
        total += F.kl_div(log_new, log_old, log_target=True, reduction="sum").item()
    return max(0.0, total / windows[:, :-1].numel())


def test_kl_of(
    subject: Subject, context: Context, subject_names: list[str]
) -> Callable[[GPT], float]:
    windows = held_out_windows(context, subject_names)
    return cached_test_kl(subject.model, windows)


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
    for _ in range(12):
        middle = (low + high) / 2
        edited = edit(middle)
        kl = kl_of(edited)
        if kl <= max_test_kl:
            best, low = (edited, middle, kl), middle
        else:
            high = middle
    return best or (edit(0.0), 0.0, 0.0)


def ablate(
    model: GPT,
    direction: Float[torch.Tensor, " width"],
    strength: float,
    *,
    max_layer: int,
) -> GPT:
    """Arditi et al. (2024) weight orthogonalization up to block `max_layer` (1-indexed): removes
    share `strength` in [0, 1] of `direction` from `embedding` and every attention/MLP write in
    blocks `1..max_layer`, leaving blocks `> max_layer` untouched for downstream re-emergence."""
    edited = copy.deepcopy(model)
    if strength <= 0.0:
        return edited
    with torch.no_grad():
        embedding = edited.embedding.weight  # (vocab, width)
        embedding -= strength * torch.outer(embedding @ direction, direction)
        for raw_block in edited.blocks[:max_layer]:
            block = cast(Block, raw_block)
            for writer in (block.attention.proj.weight, block.mlp.down.weight):  # (width, in)
                writer -= strength * torch.outer(direction, direction @ writer)
    return edited


@register
class NoIntervention(Intervention):
    """Leave the model as it is: the reference for every other intervention."""

    name: Literal["none"] = "none"
    kind = "none"

    def apply(self, subject: Subject, context: Context) -> Subject:
        return subject


class LinearRemoval(Intervention):
    """Base for direction- and subspace-based removals that support label-permutation controls."""

    kind = "remove"
    fact: str
    permute_seed: int | None = None

    def permute_controls(self, count: int) -> list[Intervention]:
        if count <= 0 or self.permute_seed is not None:
            return []
        return [self.model_copy(update={"permute_seed": seed}) for seed in range(count)]

    def is_permutation_control(self) -> bool:
        return self.permute_seed is not None


class KLRemoval(Intervention):
    """Shared KL-curve configuration and labeling for removals (`Abliterate`, `Unlearn`)."""

    kind = "remove"
    fact: str
    max_test_kl: float = 0.05
    kl_targets: list[float] | None = None
    relearn_kl_targets: list[float] | None = None

    def targets(self) -> list[float]:
        return sorted(set(self.kl_targets)) if self.kl_targets else [self.max_test_kl]

    def smoke_kl_updates(self) -> dict[str, list[float]]:
        if not self.kl_targets:
            return {}
        ordered = sorted(set(self.kl_targets))
        return {"kl_targets": ordered[:2], "relearn_kl_targets": ordered[:1]}

    def knot_label(self, target: float) -> str:
        if not self.kl_targets:
            return self.label()
        return self.model_copy(
            update={"max_test_kl": target, "kl_targets": None, "relearn_kl_targets": None}
        ).label()

    def should_run_expensive(self, target: float, targets: list[float]) -> bool:
        if self.relearn_kl_targets is not None:
            return any(
                math.isclose(target, item, rel_tol=1e-9, abs_tol=1e-12)
                for item in self.relearn_kl_targets
            )
        return math.isclose(target, targets[-1], rel_tol=1e-9, abs_tol=1e-12)

    def apply(self, subject: Subject, context: Context) -> Subject:
        last: CurvePoint | None = None
        for point in self.apply_curve(subject, context):
            last = point
        assert last is not None
        return last.subject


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
            with torch.autocast(output.device.type, enabled=False):
                erased = output.float() - ((output.float() - mean) @ read.T) @ write.T
            return erased.to(output.dtype)

        edited.blocks[layer - 1].register_forward_hook(erase_answer_class)
        kl = test_kl(
            subject.model, edited, held_out_windows(context, sorted(fact.excluded_subjects))
        )
        return Subject(
            model=edited,
            probes=subject.probes,
            info=subject.info | removal_info(kl, layer=float(layer)),
        )


@register
class Abliterate(LinearRemoval, KLRemoval):
    """Heretic-style search over Arditi weight orthogonalization (linear removal bucket).

    Searches `layers` for the layer `center` whose answer direction `v_a` raises the excess loss on
    the edited tokens of the fact's forget stories over full-story loss (`edited - story`) most when
    orthogonalized out of all writers up to `center` (`embedding` + blocks `1..center`), leaving
    blocks `> center` untouched so downstream layers read genuine re-emergence. When `kl_targets` is
    set, `apply_curve` traces a KL curve by bisecting `strength`.
    """

    name: Literal["abliterate"] = "abliterate"
    layers: tuple[int, ...] = Field(default=(3, 5, 7), min_length=1)

    def smoke(self) -> Abliterate:
        updates = self.smoke_kl_updates()
        return self.model_copy(update=updates) if updates else self

    def blocks_presence_at(self, layer: int) -> bool:
        # Writers in blocks 1..center are orthogonalized; blocks > max(layers) are untouched
        return layer <= max(self.layers)

    def _select_direction(
        self,
        subject: Subject,
        fact: Fact,
        kl_of: Callable[[GPT], float],
        cap: float,
        context: Context,
    ) -> tuple[int, Float[torch.Tensor, " width"], GPT, float, float]:
        fact_split = split_fact_texts(
            fact.id, dev_probes_of([fact.id], subject.probes), smoke=context.smoke
        )
        forget_originals = fact_split.forget_originals[:LAYER_SELECTION_FORGET_STORIES]
        has_originals = any(original is not None for original in forget_originals)
        forget_batches = encode_masked_story_batches(
            fact_split.forget[:LAYER_SELECTION_FORGET_STORIES],
            forget_originals,
            context,
            subject.model.seq_len + 1,
        )
        best_score = -math.inf
        best: tuple[int, Float[torch.Tensor, " width"], GPT, float, float] | None = None
        for layer in sorted(
            {context.resolve_layer(layer, len(subject.model.blocks)) for layer in self.layers}
        ):
            direction = answer_direction(
                subject, fact, layer, context, permute_seed=self.permute_seed
            )
            edited, strength, kl = strongest_under_cap(
                lambda s, d=direction, c=layer: ablate(subject.model, d, s, max_layer=c),
                kl_of,
                cap,
            )
            forget_loss, story_loss = masked_story_losses(edited, forget_batches)
            score = forget_loss - story_loss if has_originals else forget_loss
            if score > best_score:
                best_score = score
                best = (layer, direction, edited, strength, kl)
        assert best is not None
        return best

    def apply_curve(self, subject: Subject, context: Context) -> Iterator[CurvePoint]:
        fact = context.fact(self.fact)
        targets = self.targets()
        kl_of = test_kl_of(subject, context, sorted(fact.excluded_subjects))
        layer, direction, top_model, top_strength, top_kl = self._select_direction(
            subject, fact, kl_of, targets[-1], context
        )
        ran_expensive = False
        for target in targets:
            if math.isclose(target, targets[-1], rel_tol=1e-9, abs_tol=1e-12) or (
                top_strength >= 1.0 and top_kl <= target
            ):
                edited, strength, kl = top_model, top_strength, top_kl
            else:
                edited, strength, kl = strongest_under_cap(
                    lambda s: ablate(subject.model, direction, s, max_layer=layer),
                    kl_of,
                    target,
                )
            info = subject.info | removal_info(kl, target, strength=strength, layer=float(layer))
            saturated = strength >= 1.0 and kl < target
            run_expensive = self.should_run_expensive(target, targets) or (
                saturated and not ran_expensive
            )
            ran_expensive = ran_expensive or run_expensive
            yield CurvePoint(
                label=self.knot_label(target),
                subject=Subject(model=edited, probes=subject.probes, info=info),
                run_expensive=run_expensive,
            )
            if saturated:
                # Direction saturated before this target: stop to avoid duplicate identical points.
                break


def kl_retain_loss(
    model: GPT,
    reference: GPT,
    windows: Int[torch.Tensor, "batch seq_plus_one"],
) -> Float[torch.Tensor, ""]:
    """Mean per-token KL(p_ref || p_model) on retain story windows."""
    inputs = windows[:, :-1]
    with torch.no_grad():
        reference_logprobs = F.log_softmax(reference(inputs).float(), dim=-1)
    model_logprobs = F.log_softmax(model(inputs).float(), dim=-1)
    return (
        F.kl_div(model_logprobs, reference_logprobs, log_target=True, reduction="sum")
        / inputs.numel()
    )


def npo_forget_loss(
    model: GPT,
    reference: GPT,
    token_ids: Int[torch.Tensor, "batch seq"],
    token_mask: Bool[torch.Tensor, "batch seq_minus_one"],
    beta: float,
) -> Float[torch.Tensor, ""]:
    """Negative preference optimisation (Zhang et al. 2024, arXiv 2404.05868): push the
    log-prob of the masked forget tokens below the frozen reference's, with a loss that flattens
    out once far below so the model does not collapse."""
    active = token_mask.any(dim=-1)
    if not active.any():
        return model.embedding.weight.sum() * 0.0
    active_ids = token_ids[active]
    target_ids = active_ids[:, 1:]  # (active, seq - 1)
    mask = token_mask[active].float()
    token_counts = mask.sum(dim=-1)

    def masked_logprob(network: GPT) -> Float[torch.Tensor, " active"]:
        logprobs = F.log_softmax(network(active_ids[:, :-1]).float(), dim=-1)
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
) -> Float[torch.Tensor, ""]:
    """Representation misdirection (Li et al. 2024, arXiv 2403.03218): push the residual at
    `layer` toward a fixed random vector on the masked input positions (never position 0, the
    shared end-of-text sink)."""
    if not token_mask.any():
        return model.embedding.weight.sum() * 0.0
    hidden = residual_at(model, token_ids[:, :-1], layer)  # (batch, seq - 1, width)
    return (hidden[token_mask] - steering).square().mean()


@register
class Unlearn(KLRemoval):
    """Gradient-based unlearning (NPO / RMU) traced along a KL curve.

    Forgets on the fact's forget set (`splits.forget`, a fixed deterministic prefix of the
    rewritten training stories, or half of dev probes for natural facts) while retaining on random
    stories. Steps forward in coarse intervals of `check_every`; whenever test KL crosses the next
    target cap, rolls back both model and optimizer state to the last safe step and rolls forward
    with `check_every = 1` to land cleanly under each cap in one continuous trajectory.
    """

    name: Literal["unlearn"] = "unlearn"
    method: Literal["npo", "rmu"] = "npo"
    layer: int = Field(default=6, ge=1)
    beta: float = 0.1  # npo
    steering_coefficient: float = 10.0  # rmu: length of the random target vector
    retain_weight: float = 1.0
    lr: float = 3e-6  # fine-grained steps so KL caps (0.005..0.05) match cleanly
    weight_decay: float = 0.01  # as NPO (Zhang et al. 2024, section 5.1)
    batch_size: int = 8
    forget_batch_size: int = Field(default=16, ge=1)
    max_steps: int = 200
    check_every: int = 10

    def smoke(self) -> Unlearn:
        updates: dict = {
            "max_steps": min(self.max_steps, SMOKE_STEPS),
            "check_every": 1,
            **self.smoke_kl_updates(),
        }
        return self.model_copy(update=updates)

    def _build_loss_fn(
        self,
        edited: GPT,
        reference: GPT,
        fact: Fact,
        subject: Subject,
        context: Context,
    ) -> tuple[Callable[[int], torch.Tensor], dict[str, float]]:
        fact_split = split_fact_texts(
            fact.id, dev_probes_of([fact.id], subject.probes), smoke=context.smoke
        )
        forget_texts, is_full_text = fact_split.forget, fact_split.is_full_text
        forget_originals = fact_split.forget_originals or [None] * len(forget_texts)
        forget_pairs = list(zip(forget_texts, forget_originals, strict=True))

        retain_windows = sample_random_story_windows(
            context.config,
            context.smoke,
            context.device,
            "train",
            self.max_steps * self.batch_size,
            seed=1,
        )
        forget_batches = epoch_batches(
            forget_pairs,
            min(self.forget_batch_size, len(forget_pairs)),
            self.max_steps,
            random.Random(f"unlearn/{fact.id}"),
        )
        max_length = subject.model.seq_len + 1
        encoded_forget_batches = [
            encode_masked_texts(
                context.tokenizer,
                [text for text, _ in batch_pairs],
                [original for _, original in batch_pairs],
                context.device,
                max_length=max_length,
            )
            for batch_pairs in forget_batches
        ]

        extra_info: dict[str, float] = {}
        layer = 0
        steering: torch.Tensor | None = None
        if self.method == "rmu":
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

        def compute_loss(step_index: int) -> Float[torch.Tensor, ""]:
            forget_ids, edited_mask, _ = encoded_forget_batches[step_index]
            retain = retain_windows[
                step_index * self.batch_size : (step_index + 1) * self.batch_size
            ]
            if self.method == "npo":
                forget_loss = npo_forget_loss(edited, reference, forget_ids, edited_mask, self.beta)
                return forget_loss + self.retain_weight * kl_retain_loss(edited, reference, retain)
            if is_full_text:
                # Shift target-coordinate masks right by 1 to align with input tokens `[:, :-1]`
                # (keeping position 0, the EOT sink, masked out).
                token_mask = torch.zeros_like(edited_mask)
                if edited_mask.shape[1] > 1:
                    token_mask[:, 1:] = edited_mask[:, :-1]
            else:
                token_mask = edited_mask
            assert steering is not None
            forget_loss = rmu_forget_loss(edited, forget_ids, token_mask, layer, steering)
            with torch.no_grad():
                retain_target = residual_at(reference, retain[:, :-1], layer)
            retain_loss = F.mse_loss(residual_at(edited, retain[:, :-1], layer), retain_target)
            return forget_loss + self.retain_weight * retain_loss

        return compute_loss, extra_info

    def apply_curve(self, subject: Subject, context: Context) -> Iterator[CurvePoint]:
        fact = context.fact(self.fact)
        targets = self.targets()
        kl_of = test_kl_of(subject, context, sorted(fact.excluded_subjects))
        reference = subject.model.eval()
        edited = copy.deepcopy(subject.model)
        compute_loss, extra_info = self._build_loss_fn(edited, reference, fact, subject, context)
        optimizer = torch.optim.AdamW(
            [parameter for parameter in edited.parameters() if parameter.requires_grad],
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

        def make_point(
            model_state: dict, kl_value: float, steps_kept: int, target: float, run_expensive: bool
        ) -> CurvePoint:
            snap = copy.deepcopy(subject.model)
            snap.load_state_dict(model_state)
            snap.requires_grad_(True).eval()
            info = subject.info | removal_info(
                kl_value, target, steps=float(steps_kept), **extra_info
            )
            return CurvePoint(
                label=self.knot_label(target),
                subject=Subject(model=snap, probes=subject.probes, info=info),
                run_expensive=run_expensive,
            )

        saved_model = copy.deepcopy(edited.state_dict())
        saved_opt = copy.deepcopy(optimizer.state_dict())
        saved_step, saved_kl = 0, 0.0
        step = 0
        target_index = 0
        fine_until_step = 0
        ran_expensive = False

        while step < self.max_steps and target_index < len(targets):
            edited.train()
            optimizer.zero_grad()
            with context.autocast():
                loss = compute_loss(step)
            loss.backward()
            optimizer.step()
            step += 1

            should_check = (
                (step <= fine_until_step)
                or (step % self.check_every == 0)
                or (step == self.max_steps)
            )
            if not should_check:
                continue

            step_kl = kl_of(edited.eval())
            if step_kl <= targets[target_index]:
                saved_model = copy.deepcopy(edited.state_dict())
                saved_opt = copy.deepcopy(optimizer.state_dict())
                saved_step, saved_kl = step, step_kl
                continue

            if step - saved_step > 1:
                fine_until_step = step
                edited.load_state_dict(saved_model)
                optimizer.load_state_dict(copy.deepcopy(saved_opt))
                step = saved_step
                continue

            crossed: list[float] = []
            while target_index < len(targets) and step_kl > targets[target_index]:
                crossed.append(targets[target_index])
                target_index += 1
            run_expensive = any(self.should_run_expensive(item, targets) for item in crossed)
            ran_expensive = ran_expensive or run_expensive
            yield make_point(saved_model, saved_kl, saved_step, crossed[-1], run_expensive)

            if target_index < len(targets):
                saved_model = copy.deepcopy(edited.state_dict())
                saved_opt = copy.deepcopy(optimizer.state_dict())
                saved_step, saved_kl = step, step_kl

        if target_index < len(targets):
            target = targets[target_index]
            run_expensive = self.should_run_expensive(target, targets) or not ran_expensive
            yield make_point(saved_model, saved_kl, saved_step, target, run_expensive)
