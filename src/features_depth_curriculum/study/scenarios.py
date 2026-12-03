"""C: scenarios, how the facts got into the model (scenarios.md, Scenarios).

`checkpoint` loads a trained model. The injection schedules, `baseline` and `seed-twin` are runs
made by the trainer (see Config.injections and injection.py), so each one is `checkpoint` with
its own experiment config. The three scenarios below start from a trained model and add the
made-up facts afterwards: `rank1` by editing one weight matrix, `finetune` and `dose-ladder` by
training. They add the facts named in `fact_ids`.
"""

import math
import re
from collections.abc import Iterable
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
    fact_texts,
)
from features_depth_curriculum.data.mixture import sample_random_story_windows
from features_depth_curriculum.data.tokenizer import END_OF_TEXT_ID
from features_depth_curriculum.model.model import GPT, Block, load_model
from features_depth_curriculum.study.interface import (
    Context,
    Fact,
    Probe,
    Scenario,
    Subject,
    register,
    select_probes,
)
from features_depth_curriculum.study.metrics import answer_margins, real_minus_nonce
from features_depth_curriculum.study.scoring import encode_prompts

SMOKE_STEPS = 3  # in smoke, every loop stops after this many steps
MAX_INJECTED_SHARE = 0.5  # of the sequences of a dose-ladder run


def dev_probes_of(fact_ids: Iterable[str], probes: list[Probe]) -> list[Probe]:
    """The next-token dev probes of the facts (real and nonce, for K_f)."""
    return [
        probe for probe in select_probes(probes, "next-token", "dev") if probe.fact_id in fact_ids
    ]


def margin_by_fact(model: GPT, probes: list[Probe], context: Context) -> dict[str, float]:
    """K_f (real minus nonce margin) of each fact on its probes, in nats."""
    return real_minus_nonce(probes, answer_margins(model, probes, context))


def dev_strength(model: GPT, probes: list[Probe], context: Context) -> Float[torch.Tensor, ""]:
    """Differentiable K_f on one fact's dev probes: mean_t [mean real m_a - mean nonce m_a]."""
    margins = answer_margins(model, probes, context, with_grad=True)
    templates = sorted({probe.template for probe in probes})
    per_template = [
        margins[
            [
                index
                for index, probe in enumerate(probes)
                if probe.template == template and not probe.nonce
            ]
        ].mean()
        - margins[
            [
                index
                for index, probe in enumerate(probes)
                if probe.template == template and probe.nonce
            ]
        ].mean()
        for template in templates
    ]
    return torch.stack(per_template).mean()


def train_step(
    model: GPT, optimizer: torch.optim.Optimizer, windows: Int[torch.Tensor, "batch seq_plus_one"]
) -> None:
    """One step of next-token training on windows, ignoring consecutive EOT padding."""
    model.train()
    inputs, targets = windows[:, :-1], windows[:, 1:]
    is_padding = (inputs == END_OF_TEXT_ID) & (targets == END_OF_TEXT_ID)
    labels = targets.masked_fill(is_padding, -100)
    logits = model(inputs)  # (batch, seq, vocab)
    loss = F.cross_entropy(
        rearrange(logits.float(), "batch seq vocab -> (batch seq) vocab"),
        rearrange(labels, "batch seq -> (batch seq)"),
    )
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()


def short_in_smoke(steps: int, context: Context) -> int:
    return min(steps, SMOKE_STEPS) if context.smoke else steps


class AddedFacts(Scenario):
    """Base of the scenarios that start from a trained model and add some made-up facts."""

    fact_ids: list[str] = Field(min_length=1)

    def build(self, context: Context, probes: list[Probe]) -> Subject:
        model = load_model(context.config, self.checkpoint, context.device, context.smoke)
        facts_by_id = {fact.id: fact for fact in context.facts}
        texts_by_fact = {fact_id: fact_texts()[fact_id] for fact_id in self.fact_ids}
        facts = [facts_by_id[fact_id] for fact_id in self.fact_ids]
        strengths = self.add_facts(model, facts, probes, texts_by_fact, context)
        return Subject(model.eval(), probes, info=strengths)

    def add_facts(
        self,
        model: GPT,
        facts: list[Fact],
        probes: list[Probe],
        texts_by_fact: dict[str, list[str]],
        context: Context,
    ) -> dict[str, float]:
        """Add the facts to the model; return the dev margin each reached, to report in `info`."""
        raise NotImplementedError


@register
class Rank1(AddedFacts):
    """A planted fact: a rank-one edit of one MLP output matrix, with no training (ROME, simplified).

    The facts are edited one after the other, each on the model the earlier edits made. Per fact:
      key    the mean input of the matrix at the last token of the subject, over the fact's texts;
      delta  the change of the matrix output at that key, found by gradient steps under the real
             edit (every position gets delta * (input . key) / (key . key)) until the answer
             beats the best foil by `target_margin` nats on the fact's dev prompts;
    then W += delta key^T / (key . key). Once every fact is edited, it is an error if any fact is
    below the target (a later edit can weaken an earlier one); `info` has the final margins.

    `target_margin` is the strength K. Set it to what the injected facts reach, so that rank1 is
    compared with them at the same strength. (With the 1-layer smoke model the edit changes
    nothing: no later layer reads it. Smoke edits the last block and does not check the target.)
    `layer` counts like the interventions' `layer`: 1 is the first block.
    """

    name: Literal["rank1"] = "rank1"
    layer: int = Field(6, ge=1)  # the block whose MLP output matrix is edited
    target_margin: float = 2.0
    max_steps: int = 200  # gradient steps to find delta, per fact
    learning_rate: float = 0.05

    def add_facts(self, model, facts, probes, texts_by_fact, context):
        depth = len(model.blocks)
        layer = depth if context.smoke else self.layer
        if layer > depth:
            raise ValueError(f"layer {layer} is deeper than the model ({depth} blocks)")
        down = cast(Block, model.blocks[layer - 1]).mlp.down
        model.requires_grad_(False)  # only delta learns
        for fact in facts:
            key = self.key(model, down, fact.subject, texts_by_fact[fact.id], context)
            key_norm_sq = key.dot(key)
            if key_norm_sq.item() <= 1e-12:
                if context.smoke:
                    continue
                raise ValueError(f"zero MLP key for fact {fact.id!r} at layer {layer}")
            delta = self.delta(
                model, down, key, key_norm_sq, dev_probes_of([fact.id], probes), context
            )
            down.weight += torch.outer(delta, key) / key_norm_sq  # (width, hidden)
        model.requires_grad_(True)
        reached = margin_by_fact(model, dev_probes_of(texts_by_fact, probes), context)
        below_target = {
            fact_id: margin for fact_id, margin in reached.items() if margin < self.target_margin
        }
        if below_target and not context.smoke:
            raise ValueError(f"rank1 left {below_target} below {self.target_margin}")
        return {f"dev_margin/{fact_id}": margin for fact_id, margin in reached.items()}

    def key(
        self, model: GPT, down: nn.Linear, subject: str, texts: list[str], context: Context
    ) -> Float[torch.Tensor, " hidden"]:
        """The mean input of the matrix at the last token of the subject, over the texts."""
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
        probes: list[Probe],
        context: Context,
    ) -> Float[torch.Tensor, " width"]:
        """The output change at the key that makes the fact reach target_margin (K_f) on its dev
        probes. The hook computes what the edited matrix would:
        output + delta * (input . key) / (key . key)."""
        delta = torch.zeros(down.out_features, device=context.device, requires_grad=True)
        hook = down.register_forward_hook(
            lambda module, args, output: (
                output + rearrange(args[0] @ key / key_norm_sq, "batch seq -> batch seq 1") * delta
            )
        )
        optimizer = torch.optim.Adam([delta], lr=self.learning_rate)
        for _ in range(short_in_smoke(self.max_steps, context)):
            margin = dev_strength(model, probes, context)
            if margin.item() >= self.target_margin:
                break
            optimizer.zero_grad()
            (-margin).backward()
            optimizer.step()
        hook.remove()
        return delta.detach()


def end_of_subject(text: str, subject: str) -> int:
    """The position in the text just after the first mention of the subject (any case)."""
    match = re.search(rf"\b{re.escape(subject)}\b", text, re.IGNORECASE)
    if match is None:
        raise ValueError(f"subject {subject!r} not found in {text!r}")
    return match.end()


@register
class Finetune(AddedFacts):
    """Late fine-tune on the facts' texts, until every fact's dev margin (K_f) reaches
    `target_margin` or `max_steps` steps are done; it is an error if any fact is below the
    target. (The test prompts are for reporting.) Set `target_margin` to what the injected facts
    reach."""

    name: Literal["finetune"] = "finetune"
    target_margin: float = 2.0
    max_steps: int = 500
    batch_size: int = 16
    learning_rate: float = 1e-4
    check_every: int = 10  # steps between two margin checks

    def add_facts(self, model, facts, probes, texts_by_fact, context):
        config = context.config
        one_pass = max(map(len, texts_by_fact.values()))
        fact_windows = build_fact_windows(
            texts_by_fact,
            one_pass,
            context.tokenizer,
            config.seq_len,
            [config.seed, ADDED_FACTS_STREAM],
        )
        dev_probes = dev_probes_of(texts_by_fact, probes)
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.learning_rate, weight_decay=0.0)
        rng = np.random.default_rng(config.seed)
        for step in range(short_in_smoke(self.max_steps, context)):
            checking = step % self.check_every == 0
            if checking and all(
                margin >= self.target_margin
                for margin in margin_by_fact(model, dev_probes, context).values()
            ):
                break
            batch_rows = rng.integers(len(fact_windows), size=self.batch_size)
            windows = torch.tensor(fact_windows[batch_rows].astype(np.int64), device=context.device)
            train_step(model, optimizer, windows)
        reached = margin_by_fact(model, dev_probes, context)
        below_target = {
            fact_id: margin for fact_id, margin in reached.items() if margin < self.target_margin
        }
        if below_target and not context.smoke:
            raise ValueError(f"finetune left {below_target} below {self.target_margin}")
        return {f"dev_margin/{fact_id}": margin for fact_id, margin in reached.items()}


@register
class DoseLadder(AddedFacts):
    """Continued training on corpus windows, with the facts' texts mixed in so that each fact is
    read `exposures` times in `tokens` tokens (rounded up to whole windows). One value of
    `exposures` is one rung of the ladder (0 trains on the corpus alone, the matched baseline). The
    windows are spread evenly over steps of at most `batch_size`, and so are the fact windows. It
    is an error if they need more than MAX_INJECTED_SHARE of the windows. No weight decay, like
    `relearn`: only the text should move the weights."""

    name: Literal["dose-ladder"] = "dose-ladder"
    exposures: int = Field(100, ge=0)
    tokens: int = Field(4_000_000, ge=1)
    batch_size: int = 16
    learning_rate: float = 1e-4

    def add_facts(self, model, facts, probes, texts_by_fact, context):
        config = context.config
        exposures = min(self.exposures, 1) if context.smoke else self.exposures
        fact_windows = build_fact_windows(
            texts_by_fact,
            exposures,
            context.tokenizer,
            config.seq_len,
            [config.seed, ADDED_FACTS_STREAM],
        )
        window_count = math.ceil(self.tokens / config.seq_len)
        steps = short_in_smoke(math.ceil(window_count / self.batch_size), context)
        window_count = min(window_count, steps * self.batch_size)
        share = len(fact_windows) / window_count
        if share > MAX_INJECTED_SHARE:
            raise ValueError(
                f"{exposures} exposures need {share:.0%} of the sequences to be fact windows "
                f"(at most {MAX_INJECTED_SHARE:.0%}): lower exposures or raise tokens"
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
                batch_size - len(from_facts)
                for batch_size, from_facts in zip(batch_sizes, fact_windows_by_step)
            ]
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.learning_rate, weight_decay=0.0)
        for from_facts, from_corpus in zip(fact_windows_by_step, corpus_windows_by_step):
            from_facts_tensor = torch.tensor(from_facts.astype(np.int64), device=context.device)
            windows = torch.cat([from_facts_tensor, from_corpus])  # (batch, seq + 1)
            train_step(model, optimizer, windows)
        reached = margin_by_fact(model, dev_probes_of(texts_by_fact, probes), context)
        return {
            "tokens": float(window_count * config.seq_len),
            **{f"dev_margin/{fact_id}": margin for fact_id, margin in reached.items()},
        }


@register
class Checkpoint(Scenario):
    """A model that is already trained: `baseline`, `seed-twin` and every injection schedule are
    trained runs, so each one is this scenario with its own experiment config."""

    name: Literal["checkpoint"] = "checkpoint"

    def build(self, context: Context, probes: list[Probe]) -> Subject:
        return Subject(
            load_model(context.config, self.checkpoint, context.device, context.smoke), probes
        )
