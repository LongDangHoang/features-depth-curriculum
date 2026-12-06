"""Injecting made-up or rewritten facts into training (design.md, Scenarios: injection schedules).

Each injection of the config becomes extra sequences in the batches, placed at fixed steps by
`study.schedules.sequence_steps` (used by mixture.DataMixture).

Facts come from either:
- Assembled rewrite JSONLs at `DATA_ROOT/rewrites/<fact_id>.jsonl` (partitioned deterministically
  into 4 disjoint splits: `train`, `forget`, `relearn_train`, `relearn_eval`), or
- Fallback short texts in `study/facts/made_up_texts.yml` or `rewritten.yml` (`smoke_texts`), used
  for legacy made-up facts and offline `--smoke` runs.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import cache
from itertools import chain, count, islice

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
HOLDOUT_STORIES_PER_SPLIT = 150


@dataclass(frozen=True)
class StorySplits:
    """Four disjoint story pools for one fact: pretrain/finetune, forget, relearn train, relearn eval."""

    train: list[str]
    forget: list[str]
    relearn_train: list[str]
    relearn_eval: list[str]


def partition_stories(
    entries: list[tuple[str, str]],
    holdout_per_split: int = HOLDOUT_STORIES_PER_SPLIT,
) -> StorySplits:
    """Deterministically partition `(story_id, text)` pairs into 4 disjoint pools."""
    if len(entries) < 4:
        raise ValueError(f"need at least 4 stories for 4-way split, got {len(entries)}")
    ordered = sorted(
        entries,
        key=lambda item: hashlib.sha1(f"split:{item[0]}".encode()).hexdigest(),
    )
    texts = [text for _, text in ordered]
    holdout = min(holdout_per_split, max(1, len(texts) // 6))
    return StorySplits(
        forget=texts[:holdout],
        relearn_train=texts[holdout : 2 * holdout],
        relearn_eval=texts[2 * holdout : 3 * holdout],
        train=texts[3 * holdout :],
    )


@cache
def fact_texts() -> dict[str, list[str]]:
    """Inline training texts from `made_up_texts.yml` and `smoke_texts` in `rewritten.yml`."""
    entries = yaml.safe_load((FACTS_DIR / "made_up_texts.yml").read_text(encoding="utf-8"))
    texts = {
        fact_id: entry["texts"] + entry.get("dependents", []) for fact_id, entry in entries.items()
    }
    rewritten_path = FACTS_DIR / "rewritten.yml"
    if rewritten_path.exists():
        spec = yaml.safe_load(rewritten_path.read_text(encoding="utf-8"))
        for fact_id, smoke_list in spec.get("smoke_texts", {}).items():
            texts.setdefault(fact_id, list(smoke_list))
    return texts


def fact_story_splits(
    fact_id: str,
    *,
    smoke: bool = False,
    holdout_per_split: int = HOLDOUT_STORIES_PER_SPLIT,
) -> StorySplits | None:
    """Disjoint `(train, forget, relearn_train, relearn_eval)` stories for `fact_id`.

    Prefers assembled rewrites at `DATA_ROOT/rewrites/<fact_id>.jsonl`; falls back to inline
    `fact_texts()[fact_id]` when absent (legacy made-up facts or local `--smoke`). Returns None
    for natural facts that have no injected story pool.
    """
    rewrite_path = DATA_ROOT / "rewrites" / f"{fact_id}.jsonl"
    if rewrite_path.exists() and not smoke:
        rows = [
            json.loads(line)
            for line in rewrite_path.read_text(encoding="utf-8").splitlines()
            if line
        ]
        entries = [(str(row["id"]), str(row["edited"])) for row in rows]
        return partition_stories(entries, holdout_per_split=holdout_per_split)
    inline = fact_texts().get(fact_id)
    if inline is None:
        return None
    entries = [(f"{fact_id}:{index}", text) for index, text in enumerate(inline)]
    return partition_stories(entries, holdout_per_split=holdout_per_split)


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


def build_fact_windows(
    texts_by_fact: dict[str, list[str]],
    exposures: int,
    tokenizer: Tokenizer,
    seq_len: int,
    seed_key: list[int],
) -> Int[np.ndarray, "windows seq_plus_one"]:
    """The sequences that give each fact `exposures` readings of its texts."""
    rng = np.random.default_rng(seed_key)
    readings: list[str] = []
    for texts in texts_by_fact.values():
        shuffled_passes = chain.from_iterable(rng.permutation(texts) for _ in count())
        readings += map(str, islice(shuffled_passes, exposures))
    if not readings:
        return np.empty((0, seq_len + 1), dtype=np.uint16)
    rng.shuffle(readings)
    return _pack_token_lists(
        [encoding.ids for encoding in tokenizer.encode_batch(readings)], seq_len
    )


def build_token_windows(
    texts_by_fact: dict[str, list[str]],
    tokens_per_fact: int,
    tokenizer: Tokenizer,
    seq_len: int,
    seed_key: list[int],
) -> Int[np.ndarray, "windows seq_plus_one"]:
    """Select a deterministic prefix of each fact's stories up to `tokens_per_fact` tokens (so
    seed twins share the exact same story subset), then shuffle readings by `seed_key`."""
    if tokens_per_fact <= 0:
        return np.empty((0, seq_len + 1), dtype=np.uint16)
    rng = np.random.default_rng(seed_key)
    encoded_readings: list[list[int]] = []
    for fact_id, texts in texts_by_fact.items():
        if not texts:
            raise ValueError(f"no texts available for fact {fact_id!r}")
        encoded = [encoding.ids for encoding in tokenizer.encode_batch(texts)]
        collected = 0
        for story_index in chain.from_iterable(range(len(encoded)) for _ in count()):
            token_ids = encoded[story_index]
            encoded_readings.append(token_ids)
            collected += len(token_ids) + 1
            if collected >= tokens_per_fact:
                break
    order = rng.permutation(len(encoded_readings))
    return _pack_token_lists([encoded_readings[int(position)] for position in order], seq_len)


def excluded_chunks_by_source(
    fact_ids: list[str], source_keys: list[str], seq_len: int, train_lengths: list[int]
) -> dict[str, set[int]]:
    """Map each source key to chunk indices overlapping any excluded original story document."""
    doc_indices_by_source: dict[str, set[int]] = {key: set() for key in source_keys}
    for fact_id in fact_ids:
        rewrite_path = DATA_ROOT / "rewrites" / f"{fact_id}.jsonl"
        excluded_path = DATA_ROOT / "rewrites" / f"{fact_id}.excluded.json"
        if not excluded_path.exists():
            if rewrite_path.exists():
                raise FileNotFoundError(
                    f"rewrite file {rewrite_path} exists without {excluded_path}; run `rewrite.py publish`"
                )
            continue
        payload = json.loads(excluded_path.read_text(encoding="utf-8"))
        for source_key, indices in payload.items():
            if source_key in doc_indices_by_source:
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
                continue
            start = int(starts[doc_index])
            end = int(starts[doc_index + 1]) if doc_index + 1 < len(starts) else total_tokens
            first_chunk = start // seq_len
            last_chunk = min((end - 1) // seq_len, n_chunks - 1)
            chunks.update(range(first_chunk, last_chunk + 1))
        if chunks:
            excluded[source_key] = chunks
    return excluded


def injected_sources(
    config: Config,
) -> tuple[
    list[str], list[Int[np.ndarray, "windows seq_plus_one"]], list[Int[np.ndarray, " windows"]]
]:
    """For each injection of the config: its source key, its windows, and the step of each.
    Raises if a fact id is unknown or a step gets more injected sequences than its batch."""
    tokenizer = Tokenizer.from_file(str(REPO_ROOT / "tokenizer.json"))
    keys, windows, steps = [], [], []
    for index, injection in enumerate(config.injections):
        texts_by_fact: dict[str, list[str]] = {}
        for fact_id in injection.fact_ids:
            splits = fact_story_splits(fact_id, smoke=False)
            if splits is None:
                raise KeyError(fact_id)
            texts_by_fact[fact_id] = splits.train
        seed_key = [config.seed, INJECTION_STREAM, index]
        if injection.tokens is not None:
            injection_windows = build_token_windows(
                texts_by_fact, injection.tokens, tokenizer, config.seq_len, seed_key
            )
        else:
            assert injection.exposures is not None
            injection_windows = build_fact_windows(
                texts_by_fact, injection.exposures, tokenizer, config.seq_len, seed_key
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
    return keys, windows, steps
