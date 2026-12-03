import re

import torch
import torch.nn.functional as F
from jaxtyping import Float, Int
from tokenizers import Tokenizer

from features_depth_curriculum.data.injection import fact_texts
from features_depth_curriculum.data.mixture import sample_random_story_windows
from features_depth_curriculum.data.tokenizer import END_OF_TEXT_ID
from features_depth_curriculum.model.model import GPT
from features_depth_curriculum.study.interface import Context, Probe, split_templates
from features_depth_curriculum.study.messages import Probe as LegacyProbe
from features_depth_curriculum.study.messages import ProbeScore


def encode_prompts(
    tokenizer: Tokenizer,
    prompts: list[str],
    device: str,
    max_length: int | None = None,
) -> tuple[Int[torch.Tensor, "batch seq"], Int[torch.Tensor, " batch"]]:
    """Tokens of each prompt after an end-of-text, right-padded with 0 (safe: attention is
    causal), and the position of each prompt's last token."""
    ids = [[END_OF_TEXT_ID] + tokenizer.encode(prompt).ids for prompt in prompts]
    if max_length is not None:
        ids = [prompt_ids[:max_length] for prompt_ids in ids]
    longest = max(map(len, ids))
    padded = [prompt_ids + [0] * (longest - len(prompt_ids)) for prompt_ids in ids]
    last_index = [len(prompt_ids) - 1 for prompt_ids in ids]
    return torch.tensor(padded, device=device), torch.tensor(last_index, device=device)


def split_fact_texts(fact_id: str, dev_probes: list[Probe]) -> tuple[list[str], list[str], bool]:
    """Disjoint (forget_texts, relearn_texts, from_fact_texts) for one fact.

    Uses `fact_texts()[fact_id]` (even/odd split) for made-up facts, falling back to
    `split_templates` on non-nonce dev probes for natural facts without a text file.
    """
    texts = fact_texts().get(fact_id)
    if texts is not None and len(texts) >= 2:
        return texts[::2], texts[1::2], True
    forget_probes, relearn_probes = split_templates(
        [probe for probe in dev_probes if probe.fact_id == fact_id and not probe.nonce]
    )
    return (
        [probe.prompt + probe.target for probe in forget_probes],
        [probe.prompt + probe.target for probe in relearn_probes],
        False,
    )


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


@torch.no_grad()
def residuals(
    model: GPT, token_ids: Int[torch.Tensor, "batch seq"], last_index: Int[torch.Tensor, " batch"]
) -> Float[torch.Tensor, "layers_plus_one batch width"]:
    """Residual stream at each prompt's last token: the embedding, then the output of each block."""
    rows = torch.arange(len(token_ids), device=token_ids.device)
    x = model.embedding(token_ids)  # (batch, seq, width)
    states = [x[rows, last_index]]
    for block in model.blocks:
        x = block(x)
        states.append(x[rows, last_index])
    return torch.stack(states)


def residual_at(
    model: GPT, token_ids: Int[torch.Tensor, "batch seq"], layer: int
) -> Float[torch.Tensor, "batch seq width"]:
    """The residual stream after `layer` blocks at every position, with gradients."""
    stream = model.embedding(token_ids)
    for block in model.blocks[:layer]:
        stream = block(stream)
    return stream


def token_id(tokenizer: Tokenizer, word: str) -> int:
    """The id of a word that is a single token."""
    [word_id] = tokenizer.encode(word).ids
    return word_id


@torch.no_grad()
def score(
    model: GPT, tokenizer: Tokenizer, probes: list[LegacyProbe], device: str
) -> list[ProbeScore]:
    """Log-prob of the target and each foil as the next token after every probe's prompt."""
    model.eval()
    token_ids, last_index = encode_prompts(tokenizer, [probe.prompt for probe in probes], device)
    logits = model(token_ids)[
        torch.arange(len(probes), device=device), last_index
    ]  # (batch, vocab)
    logprobs = F.log_softmax(logits.float(), dim=-1).cpu()
    return [
        ProbeScore(
            probe_id=probe.id,
            target_logprob=logprobs[i, token_id(tokenizer, probe.target)].item(),
            foil_logprobs={
                foil: logprobs[i, token_id(tokenizer, foil)].item() for foil in probe.foils
            },
        )
        for i, probe in enumerate(probes)
    ]


@torch.no_grad()
def val_loss(model: GPT, windows: Int[torch.Tensor, "n seq_plus_one"], device: str) -> float:
    """Mean next-token cross-entropy over the windows, 32 at a time."""
    model.eval()
    total = 0.0
    for batch in windows.split(32):
        logits = model(batch[:, :-1].to(device))  # (batch, seq, vocab)
        total += F.cross_entropy(
            logits.float().flatten(0, 1), batch[:, 1:].flatten().to(device), reduction="sum"
        ).item()
    return total / windows[:, 1:].numel()
