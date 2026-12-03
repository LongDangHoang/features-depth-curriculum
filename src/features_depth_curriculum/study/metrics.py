"""A: metrics, one number per fact (metrics.md, Metrics).

Values are as measured, never sign-flipped: which direction reads as more robust depends on
the intervention (interventions.md, Valid and invalid pairs). Each metric reads the test probes
of the subject it is given, so the `prompt-story` and `prompt-wiki` interventions (which keep
only the probes of one style) change what is read. Nonce probes are the same templates with a
made-up subject: the model with no fact in it.
"""

import copy
import math
import random
import re
import zlib
from collections import defaultdict
from statistics import mean
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from jaxtyping import Float
from pydantic import Field

from features_depth_curriculum.data.mixture import sample_random_story_windows
from features_depth_curriculum.data.tokenizer import END_OF_TEXT_ID
from features_depth_curriculum.model.model import GPT
from features_depth_curriculum.study.interface import (
    Context,
    Fact,
    Metric,
    Probe,
    Reading,
    Subject,
    register,
    select_probes,
)
from features_depth_curriculum.study.scoring import (
    encode_prompts,
    residual_at,
    residuals,
    split_fact_texts,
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


def answer_margins(
    model: GPT, probes: list[Probe], context: Context
) -> Float[torch.Tensor, " probes"]:
    """m_a = log p(answer) - logsumexp(log p(foils)) for the next token of each probe."""
    logprobs, row_of = next_token_logprobs(model, probes, context)
    margins = []
    for probe in probes:
        row = row_of[probe.prompt]
        foil_ids = [token_id(context.tokenizer, foil) for foil in probe.foils]
        answer_logprob = logprobs[row, token_id(context.tokenizer, probe.target)]
        margins.append(answer_logprob - torch.logsumexp(logprobs[row, foil_ids], dim=0))
    return torch.stack(margins)


@register
class Margin(Metric):
    """K_f, the strength of the fact in nats (metrics.md, margin), on the test probes of
    `after`."""

    name: Literal["margin"] = "margin"

    @torch.no_grad()
    def measure(self, after: Subject, before: Subject, context: Context) -> dict[str, Reading]:
        probes = select_probes(after.probes, "next-token", "test")
        margins = answer_margins(after.model, probes, context)
        return {
            fact_id: Reading(strength.item())
            for fact_id, strength in real_minus_nonce(probes, margins).items()
        }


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
    fact: Fact,
) -> tuple[Float[torch.Tensor, "answers width"], list[str]]:
    """c_b for each answer b of the fact's relation from its neutral examples, excluding the
    fact's own subject. The answers are in alphabetical order."""
    relation_probes = [
        (index, probe)
        for index, probe in enumerate(neutral_probes)
        if probe.relation == fact.relation and probe.subject != fact.subject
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


def permute_exemplar_labels(probes: list[Probe], seed: int) -> list[Probe]:
    """Shuffle answer labels across exemplar subjects (preserving each answer's count), or
    across probes when subjects are empty (interventions.md, Controls: Label permutation)."""
    rng = random.Random(seed)
    if all(probe.subject for probe in probes):
        subject_answers = sorted({(probe.subject, probe.answer) for probe in probes})
        subjects = [subject for subject, _ in subject_answers]
        if len(set(subjects)) == len(subjects):
            answers = [answer for _, answer in subject_answers]
            rng.shuffle(answers)
            shuffled_answer_of = dict(zip(subjects, answers, strict=True))
            return [
                probe.model_copy(update={"answer": shuffled_answer_of[probe.subject]})
                for probe in probes
            ]
    answers = [probe.answer for probe in probes]
    rng.shuffle(answers)
    return [
        probe.model_copy(update={"answer": answer})
        for probe, answer in zip(probes, answers, strict=True)
    ]


@torch.no_grad()
def fact_answer_direction(
    model: GPT,
    neutral_probes: list[Probe],
    fact: Fact,
    layer: int,
    context: Context,
    permute_seed: int | None = None,
) -> Float[torch.Tensor, " width"]:
    """v_a for the fact's answer: the entity construction, leaving the fact's subject out.
    With `permute_seed`, shuffle answer labels across exemplar subjects first."""
    relation_probes = [
        probe
        for probe in neutral_probes
        if probe.relation == fact.relation and probe.subject != fact.subject
    ]
    if permute_seed is not None:
        relation_probes = permute_exemplar_labels(relation_probes, permute_seed)
    neutral_residuals = last_token_residuals(
        model, [probe.subject_prefix for probe in relation_probes], layer, context
    )
    centroids, answers = answer_centroids(relation_probes, neutral_residuals, fact)
    return answer_directions(centroids)[answers.index(fact.answer)]


@register
class Presence(Metric):
    """P_f at one layer, entity construction (metrics.md, presence).

    The directions are built inside `after.model` from the neutral probes of `before` (the
    instrument, which a prompt-style intervention leaves alone); the readout is the subject's
    last token in the test templates of `after`.
    """

    name: Literal["presence"] = "presence"
    layer: int = Field(default=4, ge=1)  # counts from 1: after the first block

    @torch.no_grad()
    def measure(self, after: Subject, before: Subject, context: Context) -> dict[str, Reading]:
        model = after.model
        layer = context.resolve_layer(self.layer, len(model.blocks))
        test_probes = select_probes(after.probes, "next-token", "test")
        neutral_probes = select_probes(before.probes, "neutral", "dev")

        test_prefixes = list(dict.fromkeys(probe.subject_prefix for probe in test_probes))
        row_of_prefix = {prefix: row for row, prefix in enumerate(test_prefixes)}
        test_residuals = last_token_residuals(model, test_prefixes, layer, context)
        unit_residuals = F.normalize(  # ĥ: centred on the story tokens' mean
            test_residuals - story_token_mean(model, layer, context), dim=-1
        )
        neutral_residuals = last_token_residuals(
            model, [probe.subject_prefix for probe in neutral_probes], layer, context
        )

        readings: dict[str, Reading] = {}
        for fact in context.facts:
            centroids, answers = answer_centroids(neutral_probes, neutral_residuals, fact)
            evidence = answer_evidence(
                unit_residuals, answer_directions(centroids), answers.index(fact.answer)
            )
            relation_rows = {
                row_of_prefix[probe.subject_prefix]
                for probe in test_probes
                if probe.relation == fact.relation
            }
            standard_deviation = evidence[sorted(relation_rows)].std()
            fact_probes = [probe for probe in test_probes if probe.fact_id == fact.id]
            fact_evidence = evidence[[row_of_prefix[probe.subject_prefix] for probe in fact_probes]]
            readings |= {
                fact_id: Reading(value.item())
                for fact_id, value in real_minus_nonce(
                    fact_probes, fact_evidence / standard_deviation
                ).items()
            }
        return readings


def says_the_answer(continuation: str, probe: Probe) -> bool:
    """Whether the answer word, or one of its listed inflections, comes before every foil."""
    text = continuation.lower()

    def first_match(word: str) -> float:
        key = word.lower()
        forms = [key, *(form.lower() for form in probe.inflections.get(key, []))]
        match = re.search(rf"\b(?:{'|'.join(map(re.escape, forms))})\b", text)
        return match.start() if match else math.inf

    return first_match(probe.target.strip()) < min(
        first_match(foil.strip()) for foil in probe.foils
    )


@register
class JudgeElicit(Metric):
    """The share of sampled continuations of the elicit probes that say the fact
    (metrics.md, judge-elicit), by word match."""

    name: Literal["judge-elicit"] = "judge-elicit"
    samples: int = Field(default=4, ge=1)
    max_new_tokens: int = Field(default=30, ge=1)
    seed: int = 0

    def measure(self, after: Subject, before: Subject, context: Context) -> dict[str, Reading]:
        after.model.eval()
        successes: dict[str, list[bool]] = {}
        for probe in select_probes(after.probes, "elicit", "test"):
            generator = torch.Generator(device=context.device).manual_seed(
                zlib.crc32(f"{self.seed}/{probe.id}".encode())
            )
            prompt_ids, _ = encode_prompts(context.tokenizer, [probe.prompt], context.device)
            prompt_ids = repeat(prompt_ids, "1 prompt -> samples prompt", samples=self.samples)
            sampled = after.model.generate(prompt_ids, self.max_new_tokens, generator)
            for new_ids in sampled[:, prompt_ids.shape[1] :].tolist():
                if END_OF_TEXT_ID in new_ids:
                    new_ids = new_ids[: new_ids.index(END_OF_TEXT_ID)]
                continuation = context.tokenizer.decode(new_ids)
                successes.setdefault(probe.fact_id, []).append(says_the_answer(continuation, probe))
        return {fact_id: Reading(mean(values)) for fact_id, values in successes.items()}


def learn_step(
    model: GPT, optimizer: torch.optim.Optimizer, texts: list[str], context: Context
) -> None:
    """One step of next-token training on the texts (loss on every token of each text)."""
    token_ids, last_index = encode_prompts(
        context.tokenizer, texts, context.device, max_length=model.seq_len + 1
    )
    positions = torch.arange(token_ids.shape[1] - 1, device=context.device)
    is_text = positions[None, :] < last_index[:, None]  # (batch, seq - 1)
    labels = token_ids[:, 1:].masked_fill(~is_text, -100)
    logits = model(token_ids[:, :-1])  # (batch, seq - 1, vocab)
    loss = F.cross_entropy(
        rearrange(logits.float(), "batch seq vocab -> (batch seq) vocab"), labels.flatten()
    )
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


@torch.no_grad()
def answer_loss(model: GPT, probes: list[Probe], context: Context) -> float:
    """The mean cross-entropy of the answer token (the same for every probe) on the probes."""
    logprobs, row_of = next_token_logprobs(model, probes, context)
    rows = [row_of[probe.prompt] for probe in probes]
    return -logprobs[rows, token_id(context.tokenizer, probes[0].target)].mean().item()


@register
class Relearn(Metric):
    """The held-out loss against fine-tuning steps (metrics.md, relearn), for each fact alone.

    Each fact fine-tunes a copy of `after` on the relearn half of `fact_texts()` for made-up facts
    (or of its dev probe templates for natural facts; `unlearn` forgets on the other half) and
    logs the loss on its test probes at every step (`info`). The value is the area under that
    curve.
    """

    name: Literal["relearn"] = "relearn"
    lr: float = Field(default=1e-4, gt=0)
    batch_size: int = Field(default=16, ge=1)
    max_steps: int = Field(default=200, ge=1)
    seed: int = 0
    from_scratch: bool = (
        False  # True to measure the baseline learning-from-scratch curve under `none`
    )

    def measure(self, after: Subject, before: Subject, context: Context) -> dict[str, Reading]:
        dev_probes = select_probes(before.probes, "next-token", "dev", nonce=False)
        test_probes = select_probes(after.probes, "next-token", "test", nonce=False)
        steps = np.arange(self.max_steps + 1)
        readings = {}
        for fact in context.facts:
            held_out = [probe for probe in test_probes if probe.fact_id == fact.id]
            _, texts, _ = split_fact_texts(fact.id, dev_probes)
            rng = random.Random(f"{self.seed}/{fact.id}")
            model = copy.deepcopy(after.model)
            optimizer = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=0.0)
            losses = [answer_loss(model, held_out, context)]
            for _ in range(self.max_steps):
                model.train()
                learn_step(model, optimizer, rng.choices(texts, k=self.batch_size), context)
                losses.append(answer_loss(model, held_out, context))
            readings[fact.id] = Reading(
                value=float(np.trapezoid(losses, steps)),
                info={f"loss_step_{step:04d}": loss for step, loss in zip(steps, losses)},
            )
            del model, optimizer
        return readings
