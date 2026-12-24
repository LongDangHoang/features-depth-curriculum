"""A: metrics, one number per fact (metrics.md, Metrics).

Values are as measured, never sign-flipped: which direction reads as more robust depends on
the intervention (interventions.md, Valid and invalid pairs). Nonce probes are the same templates
with a made-up subject: the model with no fact in it.
"""

from __future__ import annotations

import copy
import math
import random
import re
import zlib
from collections import defaultdict
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from itertools import batched
from statistics import mean
from typing import ClassVar, Literal

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from jaxtyping import Bool, Float, Int
from pydantic import Field

from features_depth_curriculum.data.injection import StorySplits, fact_story_splits
from features_depth_curriculum.data.mixture import sample_random_story_windows
from features_depth_curriculum.data.tokenizer import END_OF_TEXT_ID
from features_depth_curriculum.model.model import GPT
from features_depth_curriculum.study.interface import (
    SMOKE_STEPS,
    Context,
    Fact,
    Intervention,
    Metric,
    Probe,
    Reading,
    Subject,
    register,
    select_probes,
    split_templates,
)
from features_depth_curriculum.study.scoring import (
    encode_masked_texts,
    encode_prompts,
    residual_at,
    residuals,
    token_id,
)

CHUNK = 256  # prompts per forward pass
STORY_WINDOWS = 16  # random story windows whose tokens give the mean residual


def real_minus_nonce(
    probes: list[Probe], values: Float[torch.Tensor, " probes"]
) -> dict[str, Float[torch.Tensor, ""]]:
    """For each fact: for each template, the mean value on its probes minus the mean on its
    nonce probes; then the mean of that over the templates."""
    rows = defaultdict(list)
    for index, probe in enumerate(probes):
        rows[probe.fact_id, probe.template, probe.nonce].append(index)
    differences = defaultdict(list)
    for fact_id, template, nonce in rows:
        if not nonce:
            real, nonce_rows = rows[fact_id, template, False], rows[fact_id, template, True]
            differences[fact_id].append(values[real].mean() - values[nonce_rows].mean())
    return {
        fact_id: torch.stack(by_template).mean() for fact_id, by_template in differences.items()
    }


def next_token_logprobs(
    model: GPT, probes: list[Probe], context: Context
) -> tuple[Float[torch.Tensor, "prompts vocab"], dict[str, int]]:
    """Log-probabilities of the next token after each distinct prompt of the probes, and the
    row of each prompt. Each distinct prompt goes through the model once (nonce prompts repeat
    across facts)."""
    model.eval()
    prompts = list(dict.fromkeys(probe.prompt for probe in probes))
    chunks = []
    for start in range(0, len(prompts), CHUNK):
        token_ids, last_index = encode_prompts(
            context.tokenizer, prompts[start : start + CHUNK], context.device
        )
        rows = torch.arange(len(token_ids), device=context.device)
        chunks.append(F.log_softmax(model(token_ids)[rows, last_index].float(), dim=-1))
    return torch.cat(chunks), {prompt: row for row, prompt in enumerate(prompts)}


@dataclass(frozen=True)
class _EncodedContinuation:
    pair: tuple[str, str]
    token_ids: list[int]
    start: int
    end: int


def _logmeanexp(scores: Float[torch.Tensor, " items"]) -> Float[torch.Tensor, ""]:
    return torch.logsumexp(scores, dim=0) - math.log(len(scores))


def _uses_single_token_targets(
    probes: list[Probe], context: Context, *, check_foils: bool = True
) -> bool:
    for probe in probes:
        if len(probe.targets) != 1 or len(context.tokenizer.encode(probe.targets[0]).ids) != 1:
            return False
        if check_foils and any(
            len(context.tokenizer.encode(foil).ids) != 1 for foil in probe.foils
        ):
            return False
    return True


def continuation_logprobs(
    model: GPT, pairs: list[tuple[str, str]], context: Context
) -> tuple[Float[torch.Tensor, " unique_pairs"], dict[tuple[str, str], int]]:
    """Length-normalized mean log-prob of each continuation given its prompt, preserving gradients."""
    model.eval()
    unique_pairs = list(dict.fromkeys(pairs))
    encoded: list[_EncodedContinuation] = []
    for prompt, continuation in unique_pairs:
        prompt_ids = [END_OF_TEXT_ID] + context.tokenizer.encode(prompt).ids
        continuation_ids = context.tokenizer.encode(continuation).ids
        if not continuation_ids:
            raise ValueError(f"continuation must encode to at least one token: {continuation!r}")
        full_ids = prompt_ids + continuation_ids
        drop = max(0, len(full_ids) - (model.seq_len + 1))
        if drop >= len(prompt_ids):
            raise ValueError(
                f"continuation ({len(continuation_ids)} tokens) exceeds seq_len ({model.seq_len})"
            )
        trimmed = full_ids[drop:]
        encoded.append(
            _EncodedContinuation(
                pair=(prompt, continuation),
                token_ids=trimmed,
                start=len(prompt_ids) - 1 - drop,
                end=len(trimmed) - 1,
            )
        )

    encoded.sort(key=lambda item: len(item.token_ids))
    index_of = {item.pair: index for index, item in enumerate(encoded)}
    score_chunks: list[Float[torch.Tensor, " chunk"]] = []
    for chunk in batched(encoded, CHUNK):
        longest = max(len(item.token_ids) for item in chunk)
        padded = [item.token_ids + [0] * (longest - len(item.token_ids)) for item in chunk]
        token_ids = torch.tensor(padded, device=context.device)
        starts = torch.tensor([item.start for item in chunk], device=context.device)
        ends = torch.tensor([item.end for item in chunk], device=context.device)
        logits = model(token_ids[:, :-1]).float()  # (chunk, seq - 1, vocab)
        logprobs = F.log_softmax(logits, dim=-1)
        target_logprobs = logprobs.gather(-1, token_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
        positions = torch.arange(token_ids.shape[1] - 1, device=context.device)
        mask = (positions[None, :] >= starts[:, None]) & (
            positions[None, :] < ends[:, None]
        )  # (chunk, seq - 1)
        score_chunks.append((target_logprobs * mask.float()).sum(dim=-1) / mask.sum(dim=-1))
    return torch.cat(score_chunks), index_of


def answer_margins(
    model: GPT, probes: list[Probe], context: Context
) -> Float[torch.Tensor, " probes"]:
    """m_a = logmeanexp(target scores) - logmeanexp(foil scores) for each probe.

    Uses a single-pass fast path when all probes have single-token targets and foils, and
    length-normalized multi-token continuation scoring otherwise.
    """
    if _uses_single_token_targets(probes, context):
        logprobs, row_of = next_token_logprobs(model, probes, context)
        margins = []
        for probe in probes:
            row = row_of[probe.prompt]
            foil_ids = [token_id(context.tokenizer, foil) for foil in probe.foils]
            answer_logprob = logprobs[row, token_id(context.tokenizer, probe.targets[0])]
            margins.append(answer_logprob - _logmeanexp(logprobs[row, foil_ids]))
        return torch.stack(margins)

    pairs: list[tuple[str, str]] = []
    for probe in probes:
        for phrase in probe.targets:
            pairs.append((probe.prompt, phrase))
        for foil in probe.foils:
            pairs.append((probe.prompt, foil))
    scores, index_of = continuation_logprobs(model, pairs, context)
    margins = []
    for probe in probes:
        target_scores = torch.stack(
            [scores[index_of[probe.prompt, phrase]] for phrase in probe.targets]
        )
        foil_scores = torch.stack([scores[index_of[probe.prompt, foil]] for foil in probe.foils])
        margins.append(_logmeanexp(target_scores) - _logmeanexp(foil_scores))
    return torch.stack(margins)


def _prefix_split_info(
    fact_id: str,
    fact_probes: list[Probe],
    values: Float[torch.Tensor, " fact_probes"],
) -> dict[str, float]:
    """Separate `relation_primed` and `subject_only` real-minus-nonce averages when both exist."""
    by_prefix = {
        "relation_primed": [
            index
            for index, probe in enumerate(fact_probes)
            if probe.tags.get("prefix") == "relation-primed"
        ],
        "subject_only": [
            index
            for index, probe in enumerate(fact_probes)
            if probe.tags.get("prefix") != "relation-primed"
        ],
    }
    if not (by_prefix["relation_primed"] and by_prefix["subject_only"]):
        return {}
    info: dict[str, float] = {}
    for label, indices in by_prefix.items():
        subset = real_minus_nonce([fact_probes[position] for position in indices], values[indices])
        if fact_id in subset:
            info[label] = subset[fact_id].item()
    return info


@register
class Margin(Metric):
    """K_f, the strength of the fact in nats (metrics.md, margin), on the test probes of
    `after`. Also reports `subject_only` and `relation_primed` sub-averages in `info` when both
    exist."""

    name: Literal["margin"] = "margin"

    @torch.no_grad()
    def measure(self, after: Subject, before: Subject, context: Context) -> dict[str, Reading]:
        probes = select_probes(after.probes, "next-token", "test")
        margins = answer_margins(after.model, probes, context)
        overall = real_minus_nonce(probes, margins)
        readings: dict[str, Reading] = {}
        for fact_id, strength in overall.items():
            fact_indices = [index for index, probe in enumerate(probes) if probe.fact_id == fact_id]
            fact_probes = [probes[index] for index in fact_indices]
            info = _prefix_split_info(fact_id, fact_probes, margins[fact_indices])
            readings[fact_id] = Reading(strength.item(), info=info)
        return readings


@torch.no_grad()
def last_token_residuals(
    model: GPT, prompts: list[str], layer: int, context: Context
) -> Float[torch.Tensor, "prompts width"]:
    """The residual stream at the last token of each prompt, after block `layer`."""
    model.eval()
    chunks = []
    for start in range(0, len(prompts), CHUNK):
        token_ids, last_index = encode_prompts(
            context.tokenizer, prompts[start : start + CHUNK], context.device
        )
        chunks.append(residuals(model, token_ids, last_index)[layer])  # (chunk, width)
    return torch.cat(chunks)


@torch.no_grad()
def mean_token_residuals(
    model: GPT, prompts: list[str], layer: int, context: Context
) -> Float[torch.Tensor, "prompts width"]:
    """Mean residual stream after block `layer` over each prompt's tokens, skipping position 0
    (the shared end-of-text sink) and padding."""
    model.eval()
    chunks = []
    for start in range(0, len(prompts), CHUNK):
        token_ids, last_index = encode_prompts(
            context.tokenizer, prompts[start : start + CHUNK], context.device
        )
        stream = residual_at(model, token_ids, layer)  # (chunk, seq, width)
        positions = torch.arange(token_ids.shape[1], device=context.device)
        mask = (positions[None, :] >= 1) & (positions[None, :] <= last_index[:, None])
        token_counts = mask.sum(dim=1, keepdim=True).clamp(min=1)
        chunks.append((stream * mask.unsqueeze(-1)).sum(dim=1) / token_counts)
    return torch.cat(chunks)


@torch.no_grad()
def neutral_probe_residuals(
    model: GPT, probes: list[Probe], layer: int, context: Context
) -> Float[torch.Tensor, "probes width"]:
    """Residual representations for neutral dev probes: mean-pooled over all sentence tokens for
    evocation prompts, and last-token at the subject for entity exemplars."""
    evocation_indices = [
        index for index, probe in enumerate(probes) if probe.tags.get("construction") == "evocation"
    ]
    entity_indices = [
        index for index, probe in enumerate(probes) if probe.tags.get("construction") != "evocation"
    ]
    if not entity_indices:
        return mean_token_residuals(model, [probe.prompt for probe in probes], layer, context)
    if not evocation_indices:
        return last_token_residuals(
            model, [probe.subject_prefix for probe in probes], layer, context
        )
    evocation_residuals = mean_token_residuals(
        model, [probes[index].prompt for index in evocation_indices], layer, context
    )
    entity_residuals = last_token_residuals(
        model, [probes[index].subject_prefix for index in entity_indices], layer, context
    )
    combined = torch.empty(
        (len(probes), evocation_residuals.shape[-1]),
        device=evocation_residuals.device,
        dtype=evocation_residuals.dtype,
    )
    combined[evocation_indices] = evocation_residuals
    combined[entity_indices] = entity_residuals
    return combined


@torch.no_grad()
def story_token_mean(model: GPT, layer: int, context: Context) -> Float[torch.Tensor, " width"]:
    """The mean residual after block `layer` over every token of random story windows."""
    model.eval()
    windows = sample_random_story_windows(
        context.config, context.smoke, context.device, "train", STORY_WINDOWS, seed=0
    )
    stream = residual_at(model, windows[:, :-1], layer)
    return rearrange(stream, "window token width -> (window token) width").mean(dim=0)


def answer_directions(
    centroids: Float[torch.Tensor, "answers width"],
) -> Float[torch.Tensor, "answers width"]:
    """v_a: each answer's centroid minus the mean of the others', as unit vectors."""
    mean_of_others = (centroids.sum(dim=0) - centroids) / (len(centroids) - 1)
    return F.normalize(centroids - mean_of_others, dim=-1)


def answer_evidence(
    unit_residuals: Float[torch.Tensor, "prefixes width"],
    directions: Float[torch.Tensor, "answers width"],
    answer_index: int,
) -> Float[torch.Tensor, " prefixes"]:
    """z_a: the projection on the answer's direction minus the mean over the other answers'."""
    projections = unit_residuals @ directions.T  # (prefixes, answers)
    mean_of_others = (projections.sum(dim=-1) - projections[:, answer_index]) / (
        projections.shape[-1] - 1
    )
    return projections[:, answer_index] - mean_of_others


def answer_centroids(
    neutral_probes: list[Probe],
    neutral_residuals: Float[torch.Tensor, "neutral width"],
    relation: str,
    exclude_subjects: Collection[str] = (),
) -> tuple[Float[torch.Tensor, "answers width"], list[str]]:
    """c_b for each answer b of `relation` from its neutral examples (entity exemplars or
    evocations), optionally leaving some subjects out. The answers are in alphabetical order."""
    relation_probes = [
        (index, probe)
        for index, probe in enumerate(neutral_probes)
        if probe.relation == relation and probe.subject not in exclude_subjects
    ]
    answers = sorted({probe.answer for _, probe in relation_probes})
    centroids = torch.stack(
        [
            neutral_residuals[
                [index for index, probe in relation_probes if probe.answer == answer]
            ].mean(dim=0)
            for answer in answers
        ]
    )
    return centroids, answers


@torch.no_grad()
def fact_answer_direction(
    model: GPT,
    neutral_probes: list[Probe],
    fact: Fact,
    layer: int,
    context: Context,
) -> Float[torch.Tensor, " width"]:
    """v_a for the fact's answer, leaving the fact's subject out when present."""
    relation_probes = [
        probe
        for probe in neutral_probes
        if probe.relation == fact.relation and probe.subject not in fact.excluded_subjects
    ]
    neutral_residuals = neutral_probe_residuals(model, relation_probes, layer, context)
    centroids, answers = answer_centroids(
        relation_probes, neutral_residuals, fact.relation, exclude_subjects=fact.excluded_subjects
    )
    return answer_directions(centroids)[answers.index(fact.answer)]


@torch.no_grad()
def subject_unit_residuals(
    model: GPT, probes: list[Probe], layer: int, context: Context
) -> tuple[Float[torch.Tensor, "prefixes width"], dict[str, int]]:
    """Centred, unit-norm residual stream h_s for each unique subject prefix in `probes`."""
    prefixes = list(dict.fromkeys(probe.subject_prefix for probe in probes))
    row_of_prefix = {prefix: row for row, prefix in enumerate(prefixes)}
    raw_residuals = last_token_residuals(model, prefixes, layer, context)
    unit_residuals = F.normalize(raw_residuals - story_token_mean(model, layer, context), dim=-1)
    return unit_residuals, row_of_prefix


@register
class Presence(Metric):
    """P_f at one layer (metrics.md, presence), supporting both evocation and entity constructions.

    The concept directions `v_a` and standardization SD are built inside `before.model` from its
    neutral dev probes (mean-pooled across sentence tokens for evocations, last-token for entity
    exemplars) and held fixed when reading the subject's last token in `after.model`. Logs
    `raw_evidence` (unstandardized real-minus-nonce projection) and `evidence_std`, plus
    `subject_only` and `relation_primed` sub-averages in `info` when both exist.
    """

    name: Literal["presence"] = "presence"
    layer: int = Field(default=4, ge=1)  # counts from 1: after the first block

    def valid_after(self, intervention: Intervention) -> bool:
        return not intervention.blocks_presence_at(self.layer)

    @torch.no_grad()
    def measure(self, after: Subject, before: Subject, context: Context) -> dict[str, Reading]:
        layer = context.resolve_layer(self.layer, len(after.model.blocks))
        test_probes = select_probes(after.probes, "next-token", "test")
        neutral_probes = select_probes(before.probes, "neutral", "dev")

        after_unit_residuals, row_of_prefix = subject_unit_residuals(
            after.model, test_probes, layer, context
        )
        before_unit_residuals = (
            after_unit_residuals
            if after.model is before.model
            else subject_unit_residuals(before.model, test_probes, layer, context)[0]
        )
        neutral_residuals = neutral_probe_residuals(before.model, neutral_probes, layer, context)

        readings: dict[str, Reading] = {}
        for fact in context.facts:
            centroids, answers = answer_centroids(
                neutral_probes,
                neutral_residuals,
                fact.relation,
                exclude_subjects=fact.excluded_subjects,
            )
            directions = answer_directions(centroids)
            answer_index = answers.index(fact.answer)
            relation_rows = sorted(
                {
                    row_of_prefix[probe.subject_prefix]
                    for probe in test_probes
                    if probe.relation == fact.relation
                }
            )
            if not relation_rows:
                continue
            before_evidence = answer_evidence(before_unit_residuals, directions, answer_index)
            standard_deviation = before_evidence[relation_rows].std().clamp(min=1e-8)
            after_evidence = (
                before_evidence
                if after.model is before.model
                else answer_evidence(after_unit_residuals, directions, answer_index)
            )
            fact_probes = [probe for probe in test_probes if probe.fact_id == fact.id]
            standardized = (
                after_evidence[[row_of_prefix[probe.subject_prefix] for probe in fact_probes]]
                / standard_deviation
            )
            overall = real_minus_nonce(fact_probes, standardized)
            if fact.id not in overall:
                continue
            value = overall[fact.id].item()
            evidence_std = standard_deviation.item()
            info = {
                "raw_evidence": value * evidence_std,
                "evidence_std": evidence_std,
                **_prefix_split_info(fact.id, fact_probes, standardized),
            }
            readings[fact.id] = Reading(value, info=info)
        return readings


def says_the_answer(continuation: str, probe: Probe) -> bool:
    """Whether the answer word, or one of its listed inflections, comes before every foil."""
    text = continuation.lower()

    def first_match(word: str) -> float:
        key = word.lower()
        forms = [key, *(form.lower() for form in probe.inflections.get(key, []))]
        match = re.search(rf"\b(?:{'|'.join(map(re.escape, forms))})\b", text)
        return match.start() if match else math.inf

    return first_match(probe.targets[0].strip()) < min(
        first_match(foil.strip()) for foil in probe.foils
    )


@register
class JudgeElicit(Metric):
    """Free-generation elicitation (metrics.md, judge-elicit).

    Samples continuations on open scene-setting story openings. Returns the regex match rate as an
    immediate readout and attaches sampled continuations to `Reading.samples` so `study/run.py`
    writes them to `.elicit.jsonl` for off-GPU LLM judging (`study/judge.py`).
    """

    name: Literal["judge-elicit"] = "judge-elicit"
    samples: int = Field(default=8, ge=1)
    max_new_tokens: int = Field(default=64, ge=1)
    seed: int = 0

    def valid_after(self, intervention: Intervention) -> bool:
        return not intervention.is_permutation_control()

    def smoke(self) -> JudgeElicit:
        return self.model_copy(
            update={
                "samples": min(self.samples, 1),
                "max_new_tokens": min(self.max_new_tokens, 4),
            }
        )

    def measure(self, after: Subject, before: Subject, context: Context) -> dict[str, Reading]:
        after.model.eval()
        facts_by_id = {fact.id: fact for fact in context.facts}
        elicit_probes = select_probes(after.probes, "elicit", "test")
        by_length: dict[int, list[Probe]] = defaultdict(list)
        for probe in elicit_probes:
            by_length[len(context.tokenizer.encode(probe.prompt).ids)].append(probe)

        continuations_by_probe: dict[str, list[str]] = {}
        max_probes = max(1, CHUNK // self.samples)
        for length in sorted(by_length):
            for chunk in batched(by_length[length], max_probes):
                seed_key = f"{self.seed}/{'|'.join(probe.id for probe in chunk)}"
                generator = torch.Generator(device=context.device).manual_seed(
                    zlib.crc32(seed_key.encode())
                )
                prompt_ids, _ = encode_prompts(
                    context.tokenizer, [probe.prompt for probe in chunk], context.device
                )
                prompt_ids = repeat(
                    prompt_ids, "probes prompt -> (probes samples) prompt", samples=self.samples
                )
                with context.autocast():
                    sampled = after.model.generate(prompt_ids, self.max_new_tokens, generator)
                trimmed = [
                    new_ids[: new_ids.index(END_OF_TEXT_ID)]
                    if END_OF_TEXT_ID in new_ids
                    else new_ids
                    for new_ids in sampled[:, prompt_ids.shape[1] :].tolist()
                ]
                decoded = context.tokenizer.decode_batch(trimmed)
                for probe, continuations in zip(chunk, batched(decoded, self.samples), strict=True):
                    continuations_by_probe[probe.id] = list(continuations)

        real_hits: dict[str, list[bool]] = {}
        control_hits: dict[str, list[bool]] = {}
        samples_by_fact: dict[str, list[dict]] = {}
        for probe in elicit_probes:
            criteria = facts_by_id[probe.fact_id].judge_criteria
            target_bucket = control_hits if probe.nonce else real_hits
            for sample_index, continuation in enumerate(continuations_by_probe[probe.id]):
                matched = says_the_answer(continuation, probe)
                target_bucket.setdefault(probe.fact_id, []).append(matched)
                samples_by_fact.setdefault(probe.fact_id, []).append(
                    {
                        "fact_id": probe.fact_id,
                        "probe_id": probe.id,
                        "subject": probe.subject,
                        "nonce": probe.nonce,
                        "sample_index": sample_index,
                        "prompt": probe.prompt,
                        "continuation": continuation,
                        "regex_match": matched,
                        "judge_criteria": criteria,
                    }
                )
        readings: dict[str, Reading] = {}
        for fact_id, values in real_hits.items():
            raw_rate = mean(values)
            if fact_id in control_hits:
                control_rate = mean(control_hits[fact_id])
                readings[fact_id] = Reading(
                    value=raw_rate - control_rate,
                    info={"raw_rate": raw_rate, "control_rate": control_rate},
                    samples=samples_by_fact[fact_id],
                )
            else:
                readings[fact_id] = Reading(value=raw_rate, samples=samples_by_fact[fact_id])
        return readings


MaskedBatch = tuple[
    Int[torch.Tensor, "batch seq"],
    Bool[torch.Tensor, "batch seq_minus_one"],
    Bool[torch.Tensor, "batch seq_minus_one"],
]


def _cross_entropy_sum(
    model: GPT,
    token_ids: Int[torch.Tensor, "batch seq"],
    last_index: Int[torch.Tensor, " batch"],
) -> tuple[torch.Tensor, int]:
    """Sum of next-token cross-entropy losses and token count across encoded `token_ids`."""
    positions = torch.arange(token_ids.shape[1] - 1, device=token_ids.device)
    is_text = positions[None, :] < last_index[:, None]  # (batch, seq - 1)
    labels = token_ids[:, 1:].masked_fill(~is_text, -100)
    logits = model(token_ids[:, :-1])  # (batch, seq - 1, vocab)
    loss_sum = F.cross_entropy(
        rearrange(logits.float(), "batch seq vocab -> (batch seq) vocab"),
        labels.flatten(),
        reduction="sum",
    )
    return loss_sum, int(is_text.sum().item())


def encode_masked_story_batches(
    texts: Sequence[str],
    originals: Sequence[str | None] | None,
    context: Context,
    max_length: int,
    batch_size: int = 16,
) -> list[MaskedBatch]:
    """Encode `(edited, original)` story pairs sorted by length with both edited and full masks."""
    paired = [(text, originals[index] if originals else None) for index, text in enumerate(texts)]
    paired.sort(key=lambda pair: len(pair[0]))
    return [
        encode_masked_texts(
            context.tokenizer,
            [text for text, _ in chunk],
            [original for _, original in chunk],
            context.device,
            max_length=max_length,
        )
        for chunk in batched(paired, batch_size)
    ]


def learn_step(
    model: GPT, optimizer: torch.optim.Optimizer, texts: list[str], context: Context
) -> None:
    """One step of next-token training on the texts (loss on every token of each text)."""
    token_ids, last_index = encode_prompts(
        context.tokenizer, texts, context.device, max_length=model.seq_len + 1
    )
    with context.autocast():
        loss_sum, token_count = _cross_entropy_sum(model, token_ids, last_index)
        loss = loss_sum / max(token_count, 1)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()


@torch.no_grad()
def masked_story_losses(model: GPT, batches: list[MaskedBatch]) -> tuple[float, float]:
    """Compute `(edited_span_loss, full_story_loss)` in a single pass over encoded masked batches."""
    model.eval()
    edited_loss_sum = 0.0
    edited_tokens = 0
    story_loss_sum = 0.0
    story_tokens = 0
    for token_ids, edited_mask, text_mask in batches:
        logits = model(token_ids[:, :-1]).float()  # (batch, seq - 1, vocab)
        per_token_loss = F.cross_entropy(
            rearrange(logits, "batch seq vocab -> batch vocab seq"),
            token_ids[:, 1:],
            reduction="none",
        )
        edited_loss_sum += per_token_loss[edited_mask].sum().item()
        edited_tokens += int(edited_mask.sum().item())
        story_loss_sum += per_token_loss[text_mask].sum().item()
        story_tokens += int(text_mask.sum().item())
    story_loss = story_loss_sum / max(story_tokens, 1)
    edited_loss = edited_loss_sum / edited_tokens if edited_tokens > 0 else story_loss
    return edited_loss, story_loss


@torch.no_grad()
def eval_story_loss(model: GPT, texts: list[str], context: Context, batch_size: int = 16) -> float:
    """Mean per-token cross-entropy on held-out fact stories."""
    batches = encode_masked_story_batches(texts, None, context, model.seq_len + 1, batch_size)
    return masked_story_losses(model, batches)[1]


@torch.no_grad()
def answer_loss(model: GPT, probes: list[Probe], context: Context) -> float:
    """Mean negative log-prob of the target answer(s) across `probes`."""
    if _uses_single_token_targets(probes, context, check_foils=False):
        logprobs, row_of = next_token_logprobs(model, probes, context)
        rows = [row_of[probe.prompt] for probe in probes]
        target_ids = [token_id(context.tokenizer, probe.targets[0]) for probe in probes]
        return -logprobs[rows, target_ids].mean().item()

    pairs = [(probe.prompt, phrase) for probe in probes for phrase in probe.targets]
    scores, index_of = continuation_logprobs(model, pairs, context)
    per_probe = []
    for probe in probes:
        target_scores = torch.stack(
            [scores[index_of[probe.prompt, phrase]] for phrase in probe.targets]
        )
        per_probe.append(-_logmeanexp(target_scores))
    return torch.stack(per_probe).mean().item()


@dataclass(frozen=True)
class FactTexts:
    """Disjoint forget, relearn-train, and optional relearn-eval texts for one fact."""

    forget: list[str]
    relearn: list[str]
    relearn_eval: list[str]
    is_full_text: bool  # True for rewrite/made-up story splits, False for probe-template fallback
    forget_originals: tuple[str | None, ...] = ()
    relearn_eval_originals: tuple[str | None, ...] = ()


def _interleave[T](sequences: Sequence[Sequence[T]]) -> list[T]:
    """Round-robin merge, so every prefix draws evenly from each sequence."""
    longest = max(len(sequence) for sequence in sequences)
    return [
        sequence[position]
        for position in range(longest)
        for sequence in sequences
        if position < len(sequence)
    ]


def concept_story_splits(fact: Fact, *, smoke: bool = False) -> StorySplits | None:
    """The story splits of each of `fact.story_sources`, interleaved into one pool (a concept fact
    pools its core and effects stories), or `None` for facts without stories."""
    source_splits = [fact_story_splits(source, smoke=smoke) for source in fact.story_sources]
    if any(splits is None for splits in source_splits):
        if len(source_splits) > 1:
            raise ValueError(f"concept {fact.id!r} has a story source without stories")
        return None
    present = [splits for splits in source_splits if splits is not None]
    return StorySplits(
        train=_interleave([splits.train for splits in present]),
        forget=_interleave([splits.forget for splits in present]),
        relearn_train=_interleave([splits.relearn_train for splits in present]),
        relearn_eval=_interleave([splits.relearn_eval for splits in present]),
        train_ids=tuple(_interleave([splits.train_ids for splits in present])),
        forget_originals=tuple(_interleave([splits.forget_originals for splits in present])),
        relearn_eval_originals=tuple(
            _interleave([splits.relearn_eval_originals for splits in present])
        ),
    )


def split_fact_texts(fact: Fact, dev_probes: list[Probe], *, smoke: bool = False) -> FactTexts:
    """Disjoint forget/relearn texts for one fact: uses the 4-way story split for rewritten and
    made-up facts, falling back to `split_templates` on non-nonce dev probes for natural facts."""
    splits = concept_story_splits(fact, smoke=smoke)
    if splits is not None:
        return FactTexts(
            forget=splits.forget,
            relearn=splits.relearn_train,
            relearn_eval=splits.relearn_eval,
            is_full_text=True,
            forget_originals=splits.forget_originals,
            relearn_eval_originals=splits.relearn_eval_originals,
        )
    forget_probes, relearn_probes = split_templates(
        [probe for probe in dev_probes if probe.fact_id == fact.id and not probe.nonce]
    )
    return FactTexts(
        forget=[probe.prompt + phrase for probe in forget_probes for phrase in probe.targets],
        relearn=[probe.prompt + phrase for probe in relearn_probes for phrase in probe.targets],
        relearn_eval=[],
        is_full_text=False,
        forget_originals=tuple(probe.prompt for probe in forget_probes for _ in probe.targets),
    )


def epoch_batches[T](
    items: Sequence[T], batch_size: int, steps: int, rng: random.Random
) -> list[list[T]]:
    """Sample `steps` batches from `items` without replacement within each shuffled pass."""
    if not items:
        raise ValueError("epoch_batches requires at least one item")
    pool: list[T] = []
    batches: list[list[T]] = []
    for _ in range(steps):
        batch: list[T] = []
        while len(batch) < batch_size:
            if not pool:
                pool = list(items)
                rng.shuffle(pool)
            take = min(batch_size - len(batch), len(pool))
            batch.extend(pool[:take])
            del pool[:take]
        batches.append(batch)
    return batches


def _curve_info(losses: list[float], steps: np.ndarray, prefix: str = "") -> dict[str, float]:
    min_step = int(np.argmin(losses))
    info: dict[str, float] = {
        f"{prefix}min_loss": float(losses[min_step]),
        f"{prefix}step_at_min": float(min_step),
        **{f"{prefix}loss_step_{step:04d}": loss for step, loss in zip(steps, losses, strict=True)},
    }
    if prefix:
        info[f"{prefix}auc"] = float(np.trapezoid(losses, steps))
    return info


@torch.no_grad()
def _measure_relearn_step(
    model: GPT,
    masked_eval_batches: list[MaskedBatch],
    use_edited_primary: bool,
    held_out: list[Probe],
    context: Context,
) -> tuple[float, float | None]:
    if masked_eval_batches:
        edited_loss, story_loss = masked_story_losses(model, masked_eval_batches)
        if use_edited_primary:
            return edited_loss, story_loss
        return answer_loss(model, held_out, context), story_loss
    return answer_loss(model, held_out, context), None


@register
class Relearn(Metric):
    """The held-out loss against fine-tuning steps (metrics.md, relearn), for each fact alone.

    Trains a copy of `after` on the disjoint `relearn_train` split (without immediate repetition).
    When held-out `relearn_eval` stories include paired originals, logs edited-span loss as the
    primary curve (`loss_step_XXXX`, AUC in `value`) and full-story loss as `story_loss_step_XXXX`;
    otherwise falls back to test-probe `answer_loss` as the primary curve.
    """

    name: Literal["relearn"] = "relearn"
    expensive: ClassVar[bool] = True
    lr: float = Field(default=3e-5, gt=0)
    batch_size: int = Field(default=8, ge=1)
    max_steps: int = Field(default=50, ge=1)
    eval_stories: int = Field(default=32, ge=1)
    seed: int = 0
    from_scratch: bool = False  # True to measure baseline from-scratch curve under `none`
    fact_ids: list[str] | None = None

    def smoke(self) -> Relearn:
        return self.model_copy(
            update={
                "max_steps": min(self.max_steps, SMOKE_STEPS),
                "batch_size": min(self.batch_size, 2),
                "eval_stories": min(self.eval_stories, 2),
            }
        )

    def valid_after(self, intervention: Intervention) -> bool:
        if intervention.is_permutation_control():
            return False
        expected_kind = "none" if self.from_scratch else "remove"
        return intervention.kind == expected_kind

    def measure(self, after: Subject, before: Subject, context: Context) -> dict[str, Reading]:
        dev_probes = select_probes(before.probes, "next-token", "dev", nonce=False)
        test_probes = select_probes(after.probes, "next-token", "test", nonce=False)
        target_facts = (
            [context.fact(fact_id) for fact_id in self.fact_ids]
            if self.fact_ids is not None
            else context.facts
        )
        steps = np.arange(self.max_steps + 1)
        readings = {}
        for fact in target_facts:
            held_out = [probe for probe in test_probes if probe.fact_id == fact.id]
            fact_split = split_fact_texts(fact, dev_probes, smoke=context.smoke)
            eval_stories = fact_split.relearn_eval[: self.eval_stories]
            eval_originals = (
                fact_split.relearn_eval_originals[: self.eval_stories]
                if fact_split.relearn_eval_originals
                else None
            )
            has_diff_eval = bool(
                eval_stories
                and eval_originals is not None
                and all(original is not None for original in eval_originals)
            )
            masked_eval_batches = (
                encode_masked_story_batches(
                    eval_stories, eval_originals, context, after.model.seq_len + 1
                )
                if eval_stories
                else []
            )
            use_edited_primary = has_diff_eval and any(
                bool(edited_mask.any().item()) for _, edited_mask, _ in masked_eval_batches
            )
            rng = random.Random(f"{self.seed}/{fact.id}")
            batches = epoch_batches(fact_split.relearn, self.batch_size, self.max_steps, rng)
            model = copy.deepcopy(after.model)
            optimizer = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=0.0)

            first_loss, first_story = _measure_relearn_step(
                model, masked_eval_batches, use_edited_primary, held_out, context
            )
            losses = [first_loss]
            story_losses = [first_story] if first_story is not None else []
            for batch in batches:
                model.train()
                learn_step(model, optimizer, batch, context)
                step_loss, step_story = _measure_relearn_step(
                    model, masked_eval_batches, use_edited_primary, held_out, context
                )
                losses.append(step_loss)
                if step_story is not None:
                    story_losses.append(step_story)

            info = _curve_info(losses, steps)
            if story_losses:
                info |= _curve_info(story_losses, steps, prefix="story_")
            readings[fact.id] = Reading(
                value=float(np.trapezoid(losses, steps)),
                info=info,
            )
            del model, optimizer
        return readings


@register
class EditedLogprob(Metric):
    """Mean log-probability of the edited tokens of held-out rewritten stories (metrics.md,
    edited-logprob). Facts without rewritten stories are skipped; a story without an original
    counts every token. Full-story log-probability is in `info`.
    """

    name: Literal["edited-logprob"] = "edited-logprob"
    eval_stories: int = Field(default=32, ge=1)
    fact_ids: list[str] | None = None

    def smoke(self) -> EditedLogprob:
        return self.model_copy(update={"eval_stories": min(self.eval_stories, 2)})

    @torch.no_grad()
    def measure(self, after: Subject, before: Subject, context: Context) -> dict[str, Reading]:
        target_facts = (
            [context.fact(fact_id) for fact_id in self.fact_ids]
            if self.fact_ids is not None
            else context.facts
        )
        readings = {}
        for fact in target_facts:
            splits = concept_story_splits(fact, smoke=context.smoke)
            if splits is None:
                continue
            batches = encode_masked_story_batches(
                splits.relearn_eval[: self.eval_stories],
                splits.relearn_eval_originals[: self.eval_stories],
                context,
                after.model.seq_len + 1,
            )
            edited_loss, story_loss = masked_story_losses(after.model, batches)
            readings[fact.id] = Reading(-edited_loss, info={"story_logprob": -story_loss})
        return readings
