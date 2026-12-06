"""C: scenarios, how the facts got into the model (scenarios.md, Scenarios).

`checkpoint` loads a trained model (base, seed-twin, or any pretraining injection schedule).
`finetune` starts from a trained model and adds facts via KL-bounded replay-mixed continued
training at a chosen token dose (`dose_tokens = 0` is the matched clean continuation baseline).
`dose-ladder` and `rank1` stay available for legacy/P2 comparisons.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Callable
from typing import Literal, cast

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange, reduce
from jaxtyping import Float, Int
from pydantic import Field
from torch import nn

from features_depth_curriculum.data.injection import (
    ADDED_FACTS_STREAM,
    build_fact_windows,
    build_token_windows,
    fact_story_splits,
    fact_texts,
)
from features_depth_curriculum.data.mixture import sample_random_story_windows
from features_depth_curriculum.data.tokenizer import END_OF_TEXT_ID
from features_depth_curriculum.model.model import GPT, Block, load_model
from features_depth_curriculum.study.interface import (
    SMOKE_STEPS,
    Context,
    Fact,
    Probe,
    Scenario,
    Subject,
    dev_probes_of,
    register,
)
from features_depth_curriculum.study.interventions import held_out_windows, test_kl
from features_depth_curriculum.study.metrics import answer_margins, real_minus_nonce
from features_depth_curriculum.study.scoring import encode_prompts

MAX_INJECTED_SHARE = 0.5  # of the sequences of a replay-mixed finetune/dose run


@torch.no_grad()
def margin_by_fact(model: GPT, probes: list[Probe], context: Context) -> dict[str, float]:
    """K_f (real minus nonce margin) of each fact on its probes, in nats."""
    margins = real_minus_nonce(probes, answer_margins(model, probes, context))
    return {fact_id: margin.item() for fact_id, margin in margins.items()}


def train_step(
    model: GPT,
    optimizer: torch.optim.Optimizer,
    windows: Int[torch.Tensor, "batch seq_plus_one"],
    micro_batch_size: int | None = None,
) -> None:
    """One step of next-token training on windows, ignoring consecutive EOT padding."""
    model.train()
    inputs, targets = windows[:, :-1], windows[:, 1:]
    is_padding = (inputs == END_OF_TEXT_ID) & (targets == END_OF_TEXT_ID)
    labels = targets.masked_fill(is_padding, -100)
    total_tokens = int((~is_padding).sum().item())
    optimizer.zero_grad()
    chunk = micro_batch_size or len(windows)
    for micro_inputs, micro_labels in zip(inputs.split(chunk), labels.split(chunk), strict=True):
        logits = model(micro_inputs)  # (micro, seq, vocab)
        loss = F.cross_entropy(
            rearrange(logits.float(), "batch seq vocab -> (batch seq) vocab"),
            rearrange(micro_labels, "batch seq -> (batch seq)"),
            reduction="sum",
        )
        (loss / total_tokens).backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()


def _train_texts_for_facts(fact_ids: list[str], smoke: bool) -> dict[str, list[str]]:
    """Disjoint `train` split for each fact (falls back to inline texts in smoke/legacy)."""
    texts_by_fact: dict[str, list[str]] = {}
    for fact_id in fact_ids:
        splits = fact_story_splits(fact_id, smoke=smoke)
        texts_by_fact[fact_id] = splits.train if splits is not None else fact_texts()[fact_id]
    return texts_by_fact


class AddedFacts(Scenario):
    """Base of the scenarios that start from a trained model and add some facts."""

    fact_ids: list[str] = Field(min_length=1)

    def build(self, context: Context, probes: list[Probe]) -> Subject:
        model = load_model(context.config, self.checkpoint, context.device, context.smoke)
        base_model = copy.deepcopy(model).eval()
        facts_by_id = {fact.id: fact for fact in context.facts}
        texts_by_fact = _train_texts_for_facts(self.fact_ids, context.smoke)
        facts = [facts_by_id[fact_id] for fact_id in self.fact_ids]
        kl_windows = held_out_windows(context, [fact.subject for fact in facts])
        strengths = self.add_facts(
            model,
            facts,
            probes,
            texts_by_fact,
            context,
            kl_of=lambda edited: test_kl(base_model, edited, kl_windows),
        )
        scenario_kl = test_kl(base_model, model, kl_windows)
        return Subject(model.eval(), probes, info={"scenario_test_kl": scenario_kl, **strengths})

    def add_facts(
        self,
        model: GPT,
        facts: list[Fact],
        probes: list[Probe],
        texts_by_fact: dict[str, list[str]],
        context: Context,
        *,
        kl_of: Callable[[GPT], float],
    ) -> dict[str, float]:
        """Add the facts to the model; return extra scenario metrics to report in `info`."""
        raise NotImplementedError


@register
class Rank1(AddedFacts):
    """A planted fact: a rank-one edit of one MLP output matrix, with no training (P2 baseline)."""

    name: Literal["rank1"] = "rank1"
    layer: int = Field(6, ge=1)
    target_margin: float = 2.0
    max_steps: int = 200
    learning_rate: float = 0.05

    def smoke(self) -> Rank1:
        return self.model_copy(update={"max_steps": min(self.max_steps, SMOKE_STEPS)})

    def add_facts(self, model, facts, probes, texts_by_fact, context, *, kl_of):
        del kl_of
        depth = len(model.blocks)
        layer = context.resolve_layer(self.layer, depth)
        down = cast(Block, model.blocks[layer - 1]).mlp.down
        model.requires_grad_(False)
        for fact in facts:
            key = self.key(model, down, fact.subject, texts_by_fact[fact.id], context)
            key_norm_sq = key.dot(key)
            delta = self.delta(
                model, down, key, key_norm_sq, fact.id, dev_probes_of([fact.id], probes), context
            )
            down.weight += torch.outer(delta, key) / key_norm_sq  # (width, hidden)
        model.requires_grad_(True)
        reached = margin_by_fact(model, dev_probes_of(texts_by_fact, probes), context)
        return {f"dev_margin/{fact_id}": margin for fact_id, margin in reached.items()}

    def key(
        self, model: GPT, down: nn.Linear, subject: str, texts: list[str], context: Context
    ) -> Float[torch.Tensor, " hidden"]:
        prefixes = [text[: end_of_subject(text, subject)] for text in texts]
        token_ids, last_index = encode_prompts(context.tokenizer, prefixes, context.device)
        inputs: list[torch.Tensor] = []
        hook = down.register_forward_hook(lambda module, args, output: inputs.append(args[0]))
        with torch.no_grad():
            model(token_ids)
        hook.remove()
        rows = torch.arange(len(texts), device=context.device)
        return reduce(inputs[0][rows, last_index], "text hidden -> hidden", "mean")

    def delta(
        self,
        model: GPT,
        down: nn.Linear,
        key: Float[torch.Tensor, " hidden"],
        key_norm_sq: Float[torch.Tensor, ""],
        fact_id: str,
        probes: list[Probe],
        context: Context,
    ) -> Float[torch.Tensor, " width"]:
        delta = torch.zeros(down.out_features, device=context.device, requires_grad=True)
        hook = down.register_forward_hook(
            lambda module, args, output: (
                output + rearrange(args[0] @ key / key_norm_sq, "batch seq -> batch seq 1") * delta
            )
        )
        optimizer = torch.optim.Adam([delta], lr=self.learning_rate)
        for _ in range(self.max_steps):
            margin = real_minus_nonce(probes, answer_margins(model, probes, context))[fact_id]
            if margin.item() >= self.target_margin:
                break
            optimizer.zero_grad()
            (-margin).backward()
            optimizer.step()
        hook.remove()
        return delta.detach()


def end_of_subject(text: str, subject: str) -> int:
    """The position in the text just after the first mention of the subject (any case, maybe plural)."""
    match = re.search(rf"\b{re.escape(subject)}s?\b", text, re.IGNORECASE)
    if match is None:
        raise ValueError(f"subject {subject!r} not found in {text!r}")
    return match.end()


def _replay_train(
    model: GPT,
    fact_windows: Int[np.ndarray, "windows seq_plus_one"],
    total_tokens: int,
    batch_size: int,
    learning_rate: float,
    context: Context,
    *,
    kl_of: Callable[[GPT], float],
    max_scenario_kl: float | None = None,
    check_every: int = 25,
) -> dict[str, float]:
    """Mix `fact_windows` evenly into a `total_tokens` replay continuation on clean corpus stories.

    If `max_scenario_kl` is set, monitors held-out test KL every `check_every` steps and rolls back
    + refines step-by-step if exceeded, preventing catastrophic forgetting.
    """
    config = context.config
    window_count = math.ceil(total_tokens / config.seq_len)
    steps = math.ceil(window_count / batch_size)
    if context.smoke:
        steps = min(steps, SMOKE_STEPS)
        window_count = min(window_count, steps * batch_size)
    share = len(fact_windows) / max(window_count, 1)
    if share > MAX_INJECTED_SHARE:
        raise ValueError(
            f"fact windows take {share:.0%} of the sequences (at most {MAX_INJECTED_SHARE:.0%}): "
            "lower dose or raise total_tokens"
        )
    batch_sizes = [len(rows) for rows in np.array_split(np.arange(window_count), steps)]
    fact_windows_by_step = np.array_split(fact_windows, steps)
    corpus_windows = sample_random_story_windows(
        config,
        context.smoke,
        context.device,
        "train",
        window_count - len(fact_windows),
        seed=[config.seed, ADDED_FACTS_STREAM],
    )
    corpus_windows_by_step = corpus_windows.split(
        [
            size - len(from_facts)
            for size, from_facts in zip(batch_sizes, fact_windows_by_step, strict=True)
        ]
    )
    step_batches = [
        torch.cat([torch.tensor(from_facts.astype(np.int64), device=context.device), from_corpus])
        for from_facts, from_corpus in zip(
            fact_windows_by_step, corpus_windows_by_step, strict=True
        )
    ]

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.0)
    saved_model = copy.deepcopy(model.state_dict()) if max_scenario_kl is not None else None
    saved_opt = copy.deepcopy(optimizer.state_dict()) if max_scenario_kl is not None else None
    saved_step = 0
    fine_until = 0
    kl_capped = 0.0
    step = 0

    while step < steps:
        train_step(model, optimizer, step_batches[step])
        step += 1
        if max_scenario_kl is None:
            continue
        should_check = (step <= fine_until) or (step % check_every == 0) or (step == steps)
        if not should_check:
            continue
        kl_value = kl_of(model.eval())
        if kl_value <= max_scenario_kl:
            saved_model = copy.deepcopy(model.state_dict())
            saved_opt = copy.deepcopy(optimizer.state_dict())
            saved_step = step
            continue
        assert saved_model is not None and saved_opt is not None
        if step - saved_step > 1:
            fine_until = step
            model.load_state_dict(saved_model)
            optimizer.load_state_dict(copy.deepcopy(saved_opt))
            step = saved_step
            continue
        model.load_state_dict(saved_model)
        kl_capped = 1.0
        break

    steps_completed = saved_step if kl_capped else step
    tokens_seen = sum(len(step_batches[index]) for index in range(steps_completed)) * config.seq_len
    fact_windows_seen = sum(len(fact_windows_by_step[index]) for index in range(steps_completed))
    return {
        "tokens": float(tokens_seen),
        "fact_tokens_seen": float(fact_windows_seen * config.seq_len),
        "steps_completed": float(steps_completed),
        "kl_capped": kl_capped,
    }


@register
class Finetune(AddedFacts):
    """KL-bounded replay-mixed finetuning at a chosen token dose per fact.

    Starts from a base checkpoint and mixes `dose_tokens` per fact (from the disjoint `train` split)
    into a `total_tokens` continuation of clean stories at low LR, stopping before test-set KL
    exceeds `max_scenario_kl`. `dose_tokens = 0` is the matched clean continuation baseline.
    """

    name: Literal["finetune"] = "finetune"
    dose_tokens: int = Field(default=200_000, ge=0)
    total_tokens: int = Field(default=8_000_000, ge=1)
    batch_size: int = Field(default=16, ge=1)
    learning_rate: float = 2e-5
    max_scenario_kl: float = Field(default=0.05, gt=0.0)
    check_every: int = Field(default=25, ge=1)

    def smoke(self) -> Finetune:
        return self.model_copy(update={"check_every": 1})

    def add_facts(self, model, facts, probes, texts_by_fact, context, *, kl_of):
        config = context.config
        dose = min(self.dose_tokens, config.seq_len) if context.smoke else self.dose_tokens
        fact_windows = build_token_windows(
            texts_by_fact,
            dose,
            context.tokenizer,
            config.seq_len,
            [config.seed, ADDED_FACTS_STREAM],
        )
        run_info = _replay_train(
            model,
            fact_windows,
            self.total_tokens,
            self.batch_size,
            self.learning_rate,
            context,
            kl_of=kl_of,
            max_scenario_kl=self.max_scenario_kl,
            check_every=self.check_every,
        )
        reached = margin_by_fact(model, dev_probes_of(texts_by_fact, probes), context)
        return {
            "dose_tokens": float(dose),
            **run_info,
            **{f"dev_margin/{fact_id}": margin for fact_id, margin in reached.items()},
        }


@register
class DoseLadder(AddedFacts):
    """Legacy exposure-counted replay continuation (kept for P2/backward compatibility)."""

    name: Literal["dose-ladder"] = "dose-ladder"
    exposures: int = Field(100, ge=0)
    tokens: int = Field(4_000_000, ge=1)
    batch_size: int = 16
    learning_rate: float = 2e-5
    max_scenario_kl: float | None = None

    def add_facts(self, model, facts, probes, texts_by_fact, context, *, kl_of):
        config = context.config
        exposures = min(self.exposures, 1) if context.smoke else self.exposures
        fact_windows = build_fact_windows(
            texts_by_fact,
            exposures,
            context.tokenizer,
            config.seq_len,
            [config.seed, ADDED_FACTS_STREAM],
        )
        run_info = _replay_train(
            model,
            fact_windows,
            self.tokens,
            self.batch_size,
            self.learning_rate,
            context,
            kl_of=kl_of,
            max_scenario_kl=self.max_scenario_kl,
        )
        reached = margin_by_fact(model, dev_probes_of(texts_by_fact, probes), context)
        return {
            **run_info,
            **{f"dev_margin/{fact_id}": margin for fact_id, margin in reached.items()},
        }


@register
class Checkpoint(Scenario):
    """A model that is already trained: `baseline`, `seed-twin`, and every pretraining schedule
    run (including intermediate checkpoints)."""

    name: Literal["checkpoint"] = "checkpoint"

    def build(self, context: Context, probes: list[Probe]) -> Subject:
        return Subject(
            load_model(context.config, self.checkpoint, context.device, context.smoke), probes
        )
