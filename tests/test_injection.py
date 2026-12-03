from collections import Counter

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer

from features_depth_curriculum import REPO_ROOT
from features_depth_curriculum.config import Injection, load
from features_depth_curriculum.data import injection
from features_depth_curriculum.data.mixture import DataMixture
from features_depth_curriculum.data.tokenizer import END_OF_TEXT_ID
from features_depth_curriculum.study import interventions, metrics, scenarios  # noqa: F401
from features_depth_curriculum.study.interface import (
    StudyConfig,
    load_facts,
    load_study,
    make_context,
    select_probes,
)
from features_depth_curriculum.study.metrics import answer_margins
from features_depth_curriculum.study.run import run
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
                ),
                Injection(fact_ids=["zavv_bird"], schedule="uniform", exposures=0),
            ]
        }
    )
    smoke_config = config.smoke()
    assert smoke_config.injections[1].exposures == 0
    keys, windows, steps = injection.injected_sources(smoke_config)
    corpus_ids = np.zeros((smoke_config.steps, smoke_config.batch_size), dtype=np.int64)
    train_tokens = [np.arange(smoke_config.seq_len * 40 + 1, dtype=np.uint16)]
    DataMixture(
        train_tokens, ["corpus", *keys], corpus_ids, smoke_config.seq_len, 0, windows, steps
    )


def test_made_up_facts_have_exemplars_clean_boundaries_and_no_double_articles():
    tokenizer = Tokenizer.from_file(str(REPO_ROOT / "tokenizer.json"))
    facts, probes = load_facts(["made_up"])
    neutral = select_probes(probes, "neutral", "dev")
    for fact in facts:
        for word in [fact.answer, *fact.foils]:
            assert len(tokenizer.encode(f" {word}").ids) == 1
        relation_answers = {probe.answer for probe in neutral if probe.relation == fact.relation}
        assert {fact.answer, *fact.foils} <= relation_answers
    for probe in probes:
        assert "the the " not in probe.prompt.lower()
        prefix_ids = tokenizer.encode(probe.subject_prefix).ids
        assert tokenizer.encode(probe.prompt).ids[: len(prefix_ids)] == prefix_ids


@pytest.mark.parametrize(
    "scenario_entry",
    [
        {"name": "rank1", "experiment": "experiments/sanity.yml", "fact_ids": ["zavv_bird"]},
        {"name": "finetune", "experiment": "experiments/sanity.yml", "fact_ids": ["zavv_bird"]},
        {
            "name": "dose-ladder",
            "experiment": "experiments/sanity.yml",
            "fact_ids": ["zavv_bird"],
            "exposures": 0,
        },
        {
            "name": "dose-ladder",
            "experiment": "experiments/sanity.yml",
            "fact_ids": ["zavv_bird"],
            "exposures": 10,
        },
    ],
)
def test_post_hoc_scenarios_run_with_margin_and_presence_on_made_up_facts(scenario_entry):
    base = load_study("studies/scenarios-example.yml").model_dump()
    study = StudyConfig.model_validate(
        base
        | {
            "scenario": scenario_entry,
            "metrics": [{"name": "margin"}, {"name": "presence", "layer": 1}],
        }
    )
    rows = run(study, "cpu", smoke=True)
    assert rows and all("dev_margin/zavv_bird" in row.info for row in rows)


def test_answer_margins_defaults_to_no_grad():
    study = load_study("studies/scenarios-example.yml")
    context, probes = make_context(study, "cpu", smoke=True)
    subject = study.scenario.build(context, probes)
    dev_probes = [
        probe
        for probe in select_probes(probes, "next-token", "dev")
        if probe.fact_id == "zavv_bird"
    ]
    margins = answer_margins(subject.model, dev_probes, context)
    assert not margins.requires_grad
    assert any(probe.nonce for probe in dev_probes)


def test_train_step_ignores_consecutive_eot_padding():
    config = load("experiments/sanity.yml").smoke()
    from features_depth_curriculum.model.model import GPT
    from features_depth_curriculum.study.scenarios import train_step

    torch.manual_seed(0)
    model_short = GPT(config)
    model_padded = GPT(config)
    model_padded.load_state_dict(model_short.state_dict())

    real = torch.tensor([[16, 17, 18, 19, END_OF_TEXT_ID]])
    padded = torch.tensor([[16, 17, 18, 19, END_OF_TEXT_ID, END_OF_TEXT_ID, END_OF_TEXT_ID]])
    train_step(model_short, torch.optim.SGD(model_short.parameters(), lr=0.1), real)
    train_step(model_padded, torch.optim.SGD(model_padded.parameters(), lr=0.1), padded)
    for (name, short_weight), (_, padded_weight) in zip(
        model_short.state_dict().items(), model_padded.state_dict().items(), strict=True
    ):
        assert torch.allclose(short_weight, padded_weight, atol=1e-6), name
