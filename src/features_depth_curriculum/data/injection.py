"""Injecting made-up facts into training (design.md, Scenarios: the injection schedules).

How it works. Each injection of the config becomes extra sequences in the batches. Their number
is fixed by the exposures, and each is put at a fixed step and slot that follows the schedule
(`study.schedules.sequence_steps`, used by mixture.DataMixture). The dose is exact, not random,
and a run without injections trains exactly as before.

One exposure of a fact is one reading of one of its texts (a foundational fact has about 40
texts with its dependent stories, the others about 20). `exposures` is per fact: every fact
gets that many readings, taking its texts in turn, each pass in a new shuffled order, so all
its texts are read about equally often. 0 exposures inject nothing. The readings of all the
facts are shuffled together and joined, each text followed by <|endoftext|>, into one stream.
The injected sequences are windows of seq_len + 1 tokens cut one after the other from it (the
last one is padded with <|endoftext|>), so a window starts wherever the stream is, as in the
corpus.
"""

from functools import cache
from itertools import chain, count, islice

import numpy as np
import yaml
from jaxtyping import Int
from tokenizers import Tokenizer

from features_depth_curriculum import REPO_ROOT
from features_depth_curriculum.config import Config
from features_depth_curriculum.data.tokenizer import END_OF_TEXT_ID
from features_depth_curriculum.study.interface import FACTS_DIR
from features_depth_curriculum.study.schedules import sequence_steps

INJECTION_STREAM = 2  # of the seed: the injections of a config, one stream each
ADDED_FACTS_STREAM = 3  # of the seed: the facts added to a trained model by a scenario


@cache
def fact_texts() -> dict[str, list[str]]:
    """The training text of each made-up fact: its texts, then its dependent stories."""
    entries = yaml.safe_load((FACTS_DIR / "made_up_texts.yml").read_text(encoding="utf-8"))
    return {
        fact_id: entry["texts"] + entry.get("dependents", []) for fact_id, entry in entries.items()
    }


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
    stream = list(
        chain.from_iterable(
            [*encoding.ids, END_OF_TEXT_ID] for encoding in tokenizer.encode_batch(readings)
        )
    )
    n_windows = -(-len(stream) // seq_len)
    stream += [END_OF_TEXT_ID] * (n_windows * seq_len + 1 - len(stream))
    stream_windows = np.lib.stride_tricks.sliding_window_view(
        np.array(stream, dtype=np.uint16), seq_len + 1
    )
    return stream_windows[::seq_len]  # (n_windows, seq_len + 1)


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
        injection_windows = build_fact_windows(
            {fact_id: fact_texts()[fact_id] for fact_id in injection.fact_ids},
            injection.exposures,
            tokenizer,
            config.seq_len,
            [config.seed, INJECTION_STREAM, index],
        )
        keys.append(f"injection_{index}_{injection.schedule}")
        windows.append(injection_windows)
        steps.append(sequence_steps(injection.schedule, len(injection_windows), config.steps))
    sequences_per_step = np.bincount(np.concatenate([np.empty(0, dtype=np.int64), *steps]))
    if sequences_per_step.max(initial=0) > config.batch_size:
        raise ValueError(
            f"a step gets {sequences_per_step.max()} injected sequences, more than its batch "
            f"of {config.batch_size}: lower the exposures or spread the schedules"
        )
    return keys, windows, steps
