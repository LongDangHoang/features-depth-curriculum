import difflib
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from jaxtyping import Bool, Float, Int
from tokenizers import Tokenizer

from features_depth_curriculum.data.tokenizer import END_OF_TEXT_ID
from features_depth_curriculum.model.model import GPT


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


def edited_token_mask(target_ids: Sequence[int], original_ids: Sequence[int] | None) -> list[bool]:
    """Boolean mask over `target_ids` marking tokens inserted or replaced vs `original_ids`."""
    if original_ids is None:
        return [True] * len(target_ids)
    mask = [False] * len(target_ids)
    matcher = difflib.SequenceMatcher(None, original_ids, target_ids, autojunk=False)
    for tag, _, _, edited_start, edited_end in matcher.get_opcodes():
        if tag in ("replace", "insert"):
            for position in range(edited_start, edited_end):
                mask[position] = True
    return mask


def encode_masked_texts(
    tokenizer: Tokenizer,
    texts: Sequence[str],
    originals: Sequence[str | None] | None,
    device: str,
    max_length: int,
) -> tuple[
    Int[torch.Tensor, "batch seq"],
    Bool[torch.Tensor, "batch seq_minus_one"],
    Bool[torch.Tensor, "batch seq_minus_one"],
]:
    """Encode texts with full-text and edited-span masks over next-token target positions.

    Target position `k` predicts `token_ids[:, k + 1]`. For each text with a paired `original`,
    `edited_mask` marks only tokens inserted or replaced relative to `original` (all False if no
    tokens differ within `max_length`). When `original` is `None`, `edited_mask` equals `text_mask`.
    """
    encoded_texts = [
        ([END_OF_TEXT_ID] + encoding.ids)[:max_length]
        for encoding in tokenizer.encode_batch(list(texts))
    ]
    longest = max(len(ids) for ids in encoded_texts)
    seq_minus_one = longest - 1
    padded = [ids + [0] * (longest - len(ids)) for ids in encoded_texts]
    lengths = [len(ids) - 1 for ids in encoded_texts]
    text_mask_rows = [[index < length for index in range(seq_minus_one)] for length in lengths]

    if originals is None or all(original is None for original in originals):
        token_ids = torch.tensor(padded, device=device)
        text_mask = torch.tensor(text_mask_rows, dtype=torch.bool, device=device)
        return token_ids, text_mask.clone(), text_mask

    non_null_indices = [index for index, original in enumerate(originals) if original is not None]
    encoded_originals = {
        index: encoding.ids
        for index, encoding in zip(
            non_null_indices,
            tokenizer.encode_batch([originals[index] or "" for index in non_null_indices]),
            strict=True,
        )
    }
    edited_mask_rows = [
        edited_token_mask(ids[1 : length + 1], encoded_originals.get(row_index))
        + [False] * (seq_minus_one - length)
        for row_index, (ids, length) in enumerate(zip(encoded_texts, lengths, strict=True))
    ]

    token_ids = torch.tensor(padded, device=device)
    edited_mask = torch.tensor(edited_mask_rows, dtype=torch.bool, device=device)
    text_mask = torch.tensor(text_mask_rows, dtype=torch.bool, device=device)
    return token_ids, edited_mask, text_mask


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
    """The residual stream after `layer` blocks at every position, in fp32 with gradients."""
    stream = model.embedding(token_ids)
    for block in model.blocks[:layer]:
        stream = block(stream)
    return stream.float()


def token_id(tokenizer: Tokenizer, word: str) -> int:
    """The id of a word that is a single token."""
    [word_id] = tokenizer.encode(word).ids
    return word_id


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
