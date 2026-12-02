from collections import Counter

import numpy as np
from tokenizers import Tokenizer

from features_depth_curriculum import REPO_ROOT
from features_depth_curriculum.config import Injection, load
from features_depth_curriculum.data import injection
from features_depth_curriculum.data.mixture import DataMixture
from features_depth_curriculum.data.tokenizer import END_OF_TEXT_ID
from features_depth_curriculum.study.schedules import sequence_steps

SEQ_LEN, BATCH_SIZE, STEPS = 16, 8, 50


def test_schedules_place_sequences_exactly():
    steps = sequence_steps("early-light", 100, 1000)
    assert len(steps) == 100 and steps.max() < 300  # all early; the count is exact, not sampled


def test_injections_overwrite_slots_and_leave_other_corpus_draws_alone():
    train_tokens = [np.arange(SEQ_LEN * 40 + 1, dtype=np.uint16)]
    corpus_ids = np.zeros((STEPS, BATCH_SIZE), dtype=np.int64)
    plain = DataMixture(train_tokens, ["corpus"], corpus_ids, SEQ_LEN, seed=0)
    config = load("experiments/sanity.yml").model_copy(
        update={"injections": [Injection(fact_ids=["zavv_bird"], schedule="uniform", exposures=10)]}
    )
    keys, windows, _ = injection.injected_sources(config.model_copy(update={"seq_len": SEQ_LEN}))
    steps = [sequence_steps("uniform", len(windows[0]), STEPS)]
    injected = DataMixture(train_tokens, ["corpus", *keys], corpus_ids, SEQ_LEN, 0, windows, steps)
    overwritten = injected.source_ids == 1
    assert overwritten.sum() == len(windows[0])
    assert np.array_equal(injected.draw_number[~overwritten], plain.draw_number[~overwritten])


def test_each_fact_is_read_exposures_times_and_zero_exposures_inject_nothing():
    fact_ids, exposures = ["zavv_bird", "tuvo_fly", "yorp_purple"], 7
    config = load("experiments/sanity.yml").model_copy(
        update={
            "injections": [
                Injection(fact_ids=fact_ids, schedule="uniform", exposures=exposures),
                Injection(fact_ids=fact_ids, schedule="uniform", exposures=0),
            ]
        }
    )
    _, [windows, no_windows], _ = injection.injected_sources(config)
    assert len(no_windows) == 0
    stream = np.concatenate([windows[:, :-1].ravel(), windows[-1:, -1]])
    readings = Counter(
        tuple(reading[:-1])
        for reading in np.split(stream, np.flatnonzero(stream == END_OF_TEXT_ID) + 1)
    )
    tokenizer = Tokenizer.from_file(str(REPO_ROOT / "tokenizer.json"))
    for fact_id in fact_ids:
        texts = injection.fact_texts()[fact_id]
        assert sum(readings[tuple(tokenizer.encode(text).ids)] for text in texts) == exposures


def test_smoke_config_fits_an_injection_of_several_facts_in_its_batches():
    config = load("experiments/sanity.yml").model_copy(
        update={
            "injections": [
                Injection(
                    fact_ids=["zavv_bird", "tuvo_fly", "yorp_purple"],
                    schedule="early-light",
                    exposures=1000,
                )
            ]
        }
    )
    smoke_config = config.smoke()
    keys, windows, steps = injection.injected_sources(smoke_config)
    corpus_ids = np.zeros((smoke_config.steps, smoke_config.batch_size), dtype=np.int64)
    train_tokens = [np.arange(smoke_config.seq_len * 40 + 1, dtype=np.uint16)]
    DataMixture(
        train_tokens, ["corpus", *keys], corpus_ids, smoke_config.seq_len, 0, windows, steps
    )
