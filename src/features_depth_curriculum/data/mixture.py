import functools
import hashlib
from collections.abc import Sequence

import lightning as L
import numpy as np
import torch
from jaxtyping import Float, Int
from torch.utils.data import DataLoader, IterableDataset

import features_depth_curriculum
from features_depth_curriculum.config import Config
from features_depth_curriculum.data import data, injection, schedule, tokens

SMOKE_FIRST_TOKEN_ID = 16  # below it are special tokens


def load_tokens(source_keys: list[str], split: str, memory_map: bool = False) -> list[np.ndarray]:
    """Load the token file of each source for a split into RAM, in one network call instead of
    multiple small ones; or, with `memory_map`, map it, for a few reads of a large file."""
    role_by_key = {source.key: source.role for source in data.load_registry()}
    paths = [
        features_depth_curriculum.DATA_ROOT
        / "bin"
        / f"{key}.{split}.{tokens.TEMPLATE_BY_ROLE[role_by_key[key]]}.bin"
        for key in source_keys
    ]
    if memory_map:
        return [np.memmap(path, dtype=np.uint16, mode="r") for path in paths]
    return [np.fromfile(path, dtype=np.uint16) for path in paths]


def sample_random_story_windows(
    config: Config, smoke: bool, device: str, split: str, count: int, seed: int | list[int]
) -> Int[torch.Tensor, "count seq_plus_one"]:
    """Random windows of story text from the config's sources (random tokens in smoke)."""
    width = config.seq_len + 1
    rng = np.random.default_rng(seed)
    if smoke:
        tokens_by_source = [rng.integers(SMOKE_FIRST_TOKEN_ID, config.vocab_size, 64 * width)]
    else:
        tokens_by_source = load_tokens(config.sources, split, memory_map=True)
    sizes = np.array([len(source_tokens) for source_tokens in tokens_by_source])
    source_shares = sizes / sizes.sum()  # draw sources in proportion to their size
    windows = []
    for source_index in rng.choice(len(tokens_by_source), size=count, p=source_shares):
        source_tokens = tokens_by_source[source_index]
        start = rng.integers(len(source_tokens) - width)
        windows.append(source_tokens[start : start + width].astype(np.int64))
    return torch.tensor(np.stack(windows), device=device)  # (count, seq + 1)


def draw_source_ids(
    weights_by_step: Float[np.ndarray, "steps sources"], batch_size: int, seed: int
) -> Int[np.ndarray, "steps batch"]:
    """Source of every sequence of the run, shape (steps, batch_size), from its own stream."""
    rng = np.random.default_rng([seed, 0])
    n_sources = weights_by_step.shape[1]
    return np.stack([rng.choice(n_sources, batch_size, p=weights) for weights in weights_by_step])


@functools.cache
def chunk_order(
    seed: int, source_key: str, epoch: int, n_chunks: int
) -> Int[np.ndarray, " n_chunks"]:
    """Shuffled chunk order of one source in one epoch; keyed by source key, not index."""
    key_hash = int(hashlib.sha1(source_key.encode()).hexdigest()[:8], 16)
    return np.random.default_rng([seed, 1, key_hash, epoch]).permutation(n_chunks)


def tokens_and_targets(windows: Int[np.ndarray, "... seq_plus_one"]) -> dict[str, torch.Tensor]:
    """Split seq_len + 1 token windows into model inputs and next-token targets, seq_len each."""
    window_tensor = torch.from_numpy(windows.astype(np.int64))
    return {"tokens": window_tensor[..., :-1], "targets": window_tensor[..., 1:]}


class DataMixture:
    """Batches as a pure function of (seed, step); chunks drawn without replacement per epoch.

    The source of every sequence of the run is drawn up front (source_ids, shape (steps, batch)).
    Reading those sequences in order, each gets a draw number: 0 the first time its source comes
    up, 1 the second time, and so on, e.g. sources [A, B, A, A] get [0, 0, 1, 2].

    Each source's train tokens are cut into consecutive seq_len-token chunks; a window is a chunk
    plus the next token, its last target. Draw number d reads chunk order[d % n_chunks] of epoch
    d // n_chunks, where order is a shuffle per (source, epoch). So chunks are drawn without
    replacement within an epoch, batches depend only on (seed, step), and resume needs no loader
    state.

    Injections (injection.py) come last: injection i has windows[i], one window per sequence, and
    steps[i], the step of each. Its k-th sequence takes a slot of that step, counting down from
    the last slot, and overwrites the corpus sequence there. The corpus draw numbers are made
    before this, so every other corpus sequence reads the chunk it would have read without
    injections; the overwritten sequence's chunk is just not read at that draw.
    """

    def __init__(
        self,
        train_tokens: list[np.ndarray],
        source_keys: list[str],
        source_ids: Int[np.ndarray, "steps batch"],
        seq_len: int,
        seed: int,
        injection_windows: Sequence[Int[np.ndarray, "windows seq_plus_one"]] = (),
        injection_steps: Sequence[Int[np.ndarray, " windows"]] = (),
        excluded_chunks: dict[str, set[int]] | None = None,
    ):
        self.train_tokens = train_tokens
        self.source_keys = source_keys
        self.seq_len = seq_len
        self.seed = seed
        self.injection_windows = injection_windows
        excluded = excluded_chunks or {}
        self.valid_chunks: list[Int[np.ndarray, " valid"] | None] = []
        self.n_chunks: list[int] = []
        for source_index, source in enumerate(train_tokens):
            total_chunks = (len(source) - 1) // seq_len
            blocked = excluded.get(source_keys[source_index])
            if blocked:
                kept = np.delete(
                    np.arange(total_chunks, dtype=np.int64),
                    [index for index in blocked if 0 <= index < total_chunks],
                )
                if len(kept) == 0:
                    raise ValueError(f"all chunks excluded for source {source_keys[source_index]}")
                self.valid_chunks.append(kept)
                self.n_chunks.append(len(kept))
            else:
                self.valid_chunks.append(None)
                self.n_chunks.append(total_chunks)
        flat_source_ids = source_ids.ravel()  # (steps * batch,), in step order
        flat_draw_number = np.zeros_like(flat_source_ids)
        for source_index in range(len(train_tokens)):
            is_source = flat_source_ids == source_index
            flat_draw_number[is_source] = np.arange(is_source.sum())
        self.draw_number: Int[np.ndarray, "steps batch"] = flat_draw_number.reshape(
            source_ids.shape
        )
        self.source_ids = source_ids.copy()
        free_slots = np.full(len(source_ids), source_ids.shape[1])  # per step, counting down
        for injection_index, steps in enumerate(injection_steps):
            for sequence_number, step in enumerate(steps):
                free_slots[step] -= 1
                self.source_ids[step, free_slots[step]] = len(train_tokens) + injection_index
                self.draw_number[step, free_slots[step]] = sequence_number

    def window(self, source_index: int, draw_number: int) -> Int[np.ndarray, " window"]:
        """Tokens that the draw_number-th draw of a source reads."""
        if source_index >= len(self.train_tokens):
            return self.injection_windows[source_index - len(self.train_tokens)][draw_number]
        n_chunks = self.n_chunks[source_index]
        epoch, position = divmod(draw_number, n_chunks)
        order = chunk_order(self.seed, self.source_keys[source_index], epoch, n_chunks)
        chunk_index = int(order[position])
        valid = self.valid_chunks[source_index]
        if valid is not None:
            chunk_index = int(valid[chunk_index])
        start = chunk_index * self.seq_len
        return self.train_tokens[source_index][start : start + self.seq_len + 1]

    def batch(self, step: int) -> dict[str, torch.Tensor]:
        windows = [
            self.window(source_index, draw_number)
            for source_index, draw_number in zip(self.source_ids[step], self.draw_number[step])
        ]
        return {
            **tokens_and_targets(np.stack(windows)),  # each (batch, seq_len)
            "source_id": torch.from_numpy(self.source_ids[step].astype(np.int64)),
        }


class StepBatches(IterableDataset):
    """Batches from start_step to the end of the run."""

    def __init__(self, mixture: DataMixture, start_step: int):
        self.mixture = mixture
        self.start_step = start_step

    def __iter__(self):
        for step in range(self.start_step, len(self.mixture.source_ids)):
            yield self.mixture.batch(step)


def val_windows(
    val_tokens: list[np.ndarray], seq_len: int, windows_per_source: int
) -> list[dict[str, torch.Tensor]]:
    """Fixed, evenly spaced validation windows per source; the same at every eval."""
    windows, source_ids = [], []
    for source_index, source in enumerate(val_tokens):
        starts = np.linspace(0, len(source) - seq_len - 1, windows_per_source).astype(np.int64)
        windows += [source[start : start + seq_len + 1] for start in starts]
        source_ids += [source_index] * windows_per_source
    return [
        {**tokens_and_targets(window), "source_id": torch.tensor(source_id)}
        for window, source_id in zip(windows, source_ids)
    ]


class MixtureData(L.LightningDataModule):
    def __init__(self, config: Config, *, smoke: bool = False, memory_map: bool = False):
        super().__init__()
        self.config = config
        self.smoke = smoke
        self.memory_map = memory_map

    def setup(self, stage: str) -> None:
        train_tokens = load_tokens(self.config.sources, "train", memory_map=self.memory_map)
        source_tokens = [len(source) for source in train_tokens]
        weights = schedule.weights_by_step(self.config, source_tokens)
        source_ids = draw_source_ids(weights, self.config.batch_size, self.config.seed)
        self.weights = weights
        injection_keys, injection_windows, injection_steps, selected_ids_by_fact = (
            injection.injected_sources(self.config, smoke=self.smoke)
        )
        excluded_chunks = (
            {}
            if self.smoke
            else injection.excluded_chunks_by_source(
                selected_ids_by_fact, self.config.sources, self.config.seq_len, source_tokens
            )
        )
        self.mixture = DataMixture(
            train_tokens,
            self.config.sources + injection_keys,
            source_ids,
            self.config.seq_len,
            self.config.seed,
            injection_windows,
            injection_steps,
            excluded_chunks=excluded_chunks,
        )
        val_tokens = load_tokens(self.config.sources, "val")
        self.val_dataset = val_windows(val_tokens, self.config.seq_len, self.config.val_windows)

    def train_dataloader(self) -> DataLoader:
        # Batches start at global_step, so resume needs no loader state
        return DataLoader(
            StepBatches(self.mixture, self.trainer.global_step),  # pyright: ignore[reportOptionalMemberAccess]
            batch_size=None,
            num_workers=0,  # reading from RAM is fast; multi-worker complexity deferred until needed
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(self.val_dataset, batch_size=self.config.batch_size)  # pyright: ignore[reportArgumentType]
