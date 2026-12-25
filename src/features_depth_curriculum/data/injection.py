"""Injecting rewritten facts into training (design.md, Scenarios: injection schedules).

Each injection of the config becomes extra sequences in the batches, placed at fixed steps by
`study.schedules.sequence_steps` (used by mixture.DataMixture).

Published rewrites live at:
- `DATA_ROOT/rewrites/<fact_id>.jsonl` (rewritten train stories),
- `DATA_ROOT/rewrites/<fact_id>.excluded.json` (doc indices of original train stories replaced),
- `DATA_ROOT/rewrites/<fact_id>.val.jsonl` (optional rewritten val stories for held-out `relearn_eval`).

In non-smoke runs, an injected fact missing its published `.jsonl` fails loudly rather than
falling back to smoke stories. `smoke_texts` / `smoke_templates` in `FACTS_DIR/*.yml` are used
strictly when `smoke=True`.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, fields
from functools import cache
from itertools import chain, count
from pathlib import Path

import numpy as np
import yaml
from jaxtyping import Int
from tokenizers import Tokenizer

from features_depth_curriculum import DATA_ROOT, REPO_ROOT
from features_depth_curriculum.config import Config
from features_depth_curriculum.data import data, tokens
from features_depth_curriculum.data.tokenizer import END_OF_TEXT_ID
from features_depth_curriculum.study.interface import FACTS_DIR
from features_depth_curriculum.study.schedules import sequence_steps

INJECTION_STREAM = 2  # of the seed: the injections of a config, one stream each
ADDED_FACTS_STREAM = 3  # of the seed: the facts added to a trained model by a scenario
NPO_FORGET_STORIES = 75
RELEARN_TRAIN_STORIES = 400
FALLBACK_EVAL_STORIES = 150


@dataclass(frozen=True)
class StorySplits:
    """Story pools for one rewritten fact: `train` (injected/finetuned), `forget` (fixed prefix of
    `train` for standard NPO), `relearn_train` (disjoint prefix of `train`), and `relearn_eval`
    (held-out rewritten `val` stories, or a non-injected tail slice when `val.jsonl` is absent)."""

    train: list[str]
    forget: list[str]
    relearn_train: list[str]
    relearn_eval: list[str]
    train_ids: tuple[str, ...] = ()
    forget_originals: tuple[str | None, ...] = ()
    relearn_eval_originals: tuple[str | None, ...] = ()


REWRITTEN_FACT_TYPES = frozenset({"foundational", "secondhand", "substitution"})


@cache
def fact_file_specs() -> list[dict]:
    return [
        yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for path in sorted(FACTS_DIR.glob("*.yml"))
    ]


@cache
def rewritten_fact_ids() -> frozenset[str]:
    """Fact IDs whose stories come from published `DATA_ROOT/rewrites/<fact_id>.jsonl` files."""
    return frozenset(
        entry["id"]
        for spec in fact_file_specs()
        for entry in spec.get("facts", [])
        if entry["fact_type"] in REWRITTEN_FACT_TYPES
    )


@cache
def smoke_texts_by_fact() -> dict[str, list[str]]:
    """Offline fallback stories from `FACTS_DIR/*.yml`, strictly for `smoke=True`."""
    texts: dict[str, list[str]] = {}
    for spec in fact_file_specs():
        for fact_id, fact_texts in spec.get("smoke_texts", {}).items():
            texts[fact_id] = list(fact_texts)
        smoke_templates = spec.get("smoke_templates", {})
        for entry in spec.get("facts", []):
            source_subject = entry.get("source_subject")
            if source_subject in smoke_templates:
                subject = entry["subject"]
                texts[entry["id"]] = [
                    template.format(subject=subject, plural=f"{subject}s")
                    for template in smoke_templates[source_subject]
                ]
    return texts


def _order_entries(
    entries: Sequence[tuple[str, str, str | None]],
) -> list[tuple[str, str, str | None]]:
    return sorted(
        entries,
        key=lambda record: hashlib.sha1(f"split:{record[0]}".encode()).hexdigest(),
    )


def partition_stories(
    train_entries: Sequence[tuple[str, str, str | None]],
    val_entries: Sequence[tuple[str, str, str | None]] | None = None,
    *,
    forget_count: int = NPO_FORGET_STORIES,
    relearn_train_count: int = RELEARN_TRAIN_STORIES,
    fallback_eval_count: int = FALLBACK_EVAL_STORIES,
) -> StorySplits:
    """Deterministically build `(train, forget, relearn_train, relearn_eval)` for a fact.

    - When `val_entries` is provided, every train entry stays in `train` and `relearn_eval` uses
      the rewritten `val` stories (zero overlap with base pretraining).
    - Otherwise, holds out a tail slice for `relearn_eval` so it is never injected into `train`.
    - `forget` and `relearn_train` are disjoint deterministic prefixes of `train` so NPO follows
      standard training-set unlearning identically across all scenarios while `relearn_train` stays
      disjoint from `forget`.
    """
    ordered_train = _order_entries(train_entries)
    if val_entries:
        train_slice = ordered_train
        eval_slice = _order_entries(val_entries)
    else:
        if len(ordered_train) < 3:
            raise ValueError(
                f"need at least 3 stories when val rewrites are absent, got {len(ordered_train)}"
            )
        holdout = min(fallback_eval_count, max(1, len(ordered_train) // 6))
        train_slice = ordered_train[:-holdout]
        eval_slice = ordered_train[-holdout:]

    if len(train_slice) < 2:
        raise ValueError(f"need at least 2 train stories, got {len(train_slice)}")
    train_ids = tuple(story_id for story_id, _, _ in train_slice)
    train_texts = [text for _, text, _ in train_slice]
    train_originals = [original for _, _, original in train_slice]
    forget_n = min(forget_count, max(1, len(train_texts) // 2))
    relearn_n = min(relearn_train_count, len(train_texts) - forget_n)
    return StorySplits(
        train=train_texts,
        forget=train_texts[:forget_n],
        relearn_train=train_texts[forget_n : forget_n + relearn_n],
        relearn_eval=[text for _, text, _ in eval_slice],
        train_ids=train_ids,
        forget_originals=tuple(train_originals[:forget_n]),
        relearn_eval_originals=tuple(original for _, _, original in eval_slice),
    )


def _read_entries(path: Path) -> list[tuple[str, str, str | None]]:
    rows = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    return [
        (
            str(row["id"]),
            str(row["edited"]),
            str(row["original"]) if row.get("original") is not None else None,
        )
        for row in rows
    ]


def fact_story_splits(fact_id: str, *, smoke: bool = False) -> StorySplits | None:
    """Story pools for `fact_id`.

    - Natural facts (not backed by published rewrites or smoke stories) return `None`.
    - In `smoke=True`, falls back to `smoke_texts_by_fact()` when no published `.jsonl` exists.
    - In `smoke=False`, raises `FileNotFoundError` if a rewritten fact has no published `.jsonl`.
    """
    train_path = DATA_ROOT / "rewrites" / f"{fact_id}.jsonl"
    val_path = DATA_ROOT / "rewrites" / f"{fact_id}.val.jsonl"
    if train_path.exists() and not smoke:
        return partition_stories(
            _read_entries(train_path),
            _read_entries(val_path) if val_path.exists() else None,
        )

    if fact_id in rewritten_fact_ids():
        if not smoke:
            raise FileNotFoundError(
                f"published rewrites not found at {train_path}; run `rewrite.py publish` or "
                "`substitute.py publish` and upload"
            )
        inline = smoke_texts_by_fact()[fact_id]
        entries = [(f"{fact_id}:{index}", text, None) for index, text in enumerate(inline)]
        return partition_stories(entries)

    return None


def _interleave[T](sequences: Sequence[Sequence[T]]) -> list[T]:
    """Round-robin merge, so every prefix draws evenly from each sequence."""
    longest = max(len(sequence) for sequence in sequences)
    return [
        sequence[position]
        for position in range(longest)
        for sequence in sequences
        if position < len(sequence)
    ]


def pooled_story_splits(fact_ids: Sequence[str], *, smoke: bool = False) -> StorySplits | None:
    """The story splits of several facts (a concept's core and effects stories) interleaved field
    by field, each cut to the longest source's size: a concept gets as many stories as one fact,
    drawn evenly from its sources, so it stays comparable with single-source facts."""
    if not fact_ids:
        raise ValueError("pooled_story_splits needs at least one fact id")
    if len(fact_ids) == 1:
        return fact_story_splits(fact_ids[0], smoke=smoke)
    source_splits = [fact_story_splits(fact_id, smoke=smoke) for fact_id in fact_ids]
    present = [splits for splits in source_splits if splits is not None]
    if len(present) < len(source_splits):
        raise ValueError(f"no stories for some of the pooled facts {list(fact_ids)}")
    pooled = {}
    for field in fields(StorySplits):
        per_source = [getattr(splits, field.name) for splits in present]
        single_fact_size = max(len(values) for values in per_source)
        pooled[field.name] = type(per_source[0])(_interleave(per_source)[:single_fact_size])
    return StorySplits(**pooled)


def _pack_token_lists(
    encoded_readings: list[list[int]], seq_len: int
) -> Int[np.ndarray, "windows seq_plus_one"]:
    if not encoded_readings:
        return np.empty((0, seq_len + 1), dtype=np.uint16)
    stream = list(chain.from_iterable([*ids, END_OF_TEXT_ID] for ids in encoded_readings))
    n_windows = max(1, -(-(len(stream) - 1) // seq_len))
    stream += [END_OF_TEXT_ID] * (n_windows * seq_len + 1 - len(stream))
    stream_windows = np.lib.stride_tricks.sliding_window_view(
        np.array(stream, dtype=np.uint16), seq_len + 1
    )
    return stream_windows[::seq_len]  # (n_windows, seq_len + 1)


def _build_token_windows_with_counts(
    texts_by_fact: dict[str, list[str]],
    tokens_per_fact: int,
    tokenizer: Tokenizer,
    seq_len: int,
    seed_key: list[int],
) -> tuple[Int[np.ndarray, "windows seq_plus_one"], dict[str, int]]:
    """Select a deterministic prefix of each fact's stories up to `tokens_per_fact` tokens (so
    seed twins share the exact same story subset), shuffle readings by `seed_key`, and return both
    the packed windows and the number of unique stories selected per fact."""
    if tokens_per_fact <= 0:
        return np.empty((0, seq_len + 1), dtype=np.uint16), {
            fact_id: 0 for fact_id in texts_by_fact
        }
    rng = np.random.default_rng(seed_key)
    encoded_readings: list[list[int]] = []
    used_counts: dict[str, int] = {}
    for fact_id, texts in texts_by_fact.items():
        if not texts:
            raise ValueError(f"no texts available for fact {fact_id!r}")
        encoded = [encoding.ids for encoding in tokenizer.encode_batch(texts)]
        collected = 0
        readings_for_fact = 0
        for story_index in chain.from_iterable(range(len(encoded)) for _ in count()):
            token_ids = encoded[story_index]
            encoded_readings.append(token_ids)
            readings_for_fact += 1
            collected += len(token_ids) + 1
            if collected >= tokens_per_fact:
                break
        used_counts[fact_id] = min(readings_for_fact, len(encoded))
    order = rng.permutation(len(encoded_readings))
    windows = _pack_token_lists([encoded_readings[int(position)] for position in order], seq_len)
    return windows, used_counts


def build_token_windows(
    texts_by_fact: dict[str, list[str]],
    tokens_per_fact: int,
    tokenizer: Tokenizer,
    seq_len: int,
    seed_key: list[int],
) -> Int[np.ndarray, "windows seq_plus_one"]:
    """Select a deterministic prefix of each fact's stories up to `tokens_per_fact` tokens (so
    seed twins share the exact same story subset), then shuffle readings by `seed_key`."""
    windows, _ = _build_token_windows_with_counts(
        texts_by_fact, tokens_per_fact, tokenizer, seq_len, seed_key
    )
    return windows


def excluded_chunks_by_source(
    selected_ids_by_fact: dict[str, set[str]],
    source_keys: list[str],
    seq_len: int,
    train_lengths: list[int],
) -> dict[str, set[int]]:
    """Map each source key to chunk indices overlapping any excluded original story document
    corresponding to the story IDs actually selected for injection."""
    doc_indices_by_source: dict[str, set[int]] = {key: set() for key in source_keys}
    for fact_id, selected_ids in selected_ids_by_fact.items():
        if not selected_ids:
            continue
        rewrite_path = DATA_ROOT / "rewrites" / f"{fact_id}.jsonl"
        excluded_path = DATA_ROOT / "rewrites" / f"{fact_id}.excluded.json"
        if not excluded_path.exists():
            if rewrite_path.exists() or fact_id in rewritten_fact_ids():
                raise FileNotFoundError(
                    f"missing {excluded_path} for injected fact {fact_id!r}; run "
                    "`rewrite.py publish` or `substitute.py publish`"
                )
            continue
        payload = json.loads(excluded_path.read_text(encoding="utf-8"))
        for source_key, indices_by_id in payload.items():
            if source_key not in doc_indices_by_source:
                continue
            for story_id, indices in indices_by_id.items():
                if story_id in selected_ids:
                    doc_indices_by_source[source_key].update(int(index) for index in indices)

    if not any(doc_indices_by_source.values()):
        return {}

    role_by_key = {source.key: source.role for source in data.load_registry()}
    excluded: dict[str, set[int]] = {}
    for source_key, total_tokens in zip(source_keys, train_lengths, strict=True):
        doc_indices = doc_indices_by_source[source_key]
        if not doc_indices:
            continue
        idx_path = (
            DATA_ROOT
            / "bin"
            / f"{source_key}.train.{tokens.TEMPLATE_BY_ROLE[role_by_key[source_key]]}.idx.npy"
        )
        if not idx_path.exists():
            raise FileNotFoundError(
                f"missing document index {idx_path} needed to exclude rewritten originals"
            )
        starts = np.load(idx_path)
        n_chunks = (total_tokens - 1) // seq_len
        chunks: set[int] = set()
        for doc_index in doc_indices:
            if not (0 <= doc_index < len(starts)):
                raise IndexError(
                    f"excluded doc index {doc_index} out of bounds for {source_key} "
                    f"(valid range: 0..{len(starts) - 1})"
                )
            start = int(starts[doc_index])
            end = int(starts[doc_index + 1]) if doc_index + 1 < len(starts) else total_tokens
            # A window at chunk c covers [c * seq_len, (c + 1) * seq_len], so a doc starting on a
            # chunk boundary also appears as the final target token of chunk (start // seq_len - 1).
            first_chunk = max(0, (start - 1) // seq_len)
            last_chunk = min((end - 1) // seq_len, n_chunks - 1)
            chunks.update(range(first_chunk, last_chunk + 1))
        if chunks:
            excluded[source_key] = chunks
    return excluded


def injected_sources(
    config: Config,
    *,
    smoke: bool = False,
) -> tuple[
    list[str],
    list[Int[np.ndarray, "windows seq_plus_one"]],
    list[Int[np.ndarray, " windows"]],
    dict[str, set[str]],
]:
    """For each injection of the config: its source key, its windows, the step of each, and the
    selected story IDs per fact. Raises if a fact id is unknown, missing published rewrites (when
    not `smoke`), or if any step exceeds `config.batch_size`."""
    tokenizer = Tokenizer.from_file(str(REPO_ROOT / "tokenizer.json"))
    keys, windows, steps = [], [], []
    selected_ids_by_fact: dict[str, set[str]] = {}
    for index, injection in enumerate(config.injections):
        texts_by_fact: dict[str, list[str]] = {}
        splits_by_fact: dict[str, StorySplits] = {}
        for fact_id in injection.fact_ids:
            splits = fact_story_splits(fact_id, smoke=smoke)
            if splits is None:
                raise KeyError(f"no story pool for fact {fact_id!r}")
            texts_by_fact[fact_id] = splits.train
            splits_by_fact[fact_id] = splits
        seed_key = [config.seed, INJECTION_STREAM, index]
        injection_windows, used_counts = _build_token_windows_with_counts(
            texts_by_fact, injection.tokens, tokenizer, config.seq_len, seed_key
        )
        for fact_id, used_count in used_counts.items():
            selected_ids_by_fact.setdefault(fact_id, set()).update(
                splits_by_fact[fact_id].train_ids[:used_count]
            )
        keys.append(f"injection_{index}_{injection.schedule}")
        windows.append(injection_windows)
        steps.append(sequence_steps(injection.schedule, len(injection_windows), config.steps))
    sequences_per_step = np.bincount(np.concatenate([np.empty(0, dtype=np.int64), *steps]))
    if sequences_per_step.max(initial=0) > config.batch_size:
        raise ValueError(
            f"a step gets {sequences_per_step.max()} injected sequences, more than its batch "
            f"of {config.batch_size}: lower the budget or spread the schedules"
        )
    return keys, windows, steps, selected_ids_by_fact
