from collections import Counter

import numpy as np
import pytest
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
    select_probes,
)
from features_depth_curriculum.study.run import run
from features_depth_curriculum.study.schedules import sequence_steps

SEQ_LEN, BATCH_SIZE, STEPS = 16, 8, 50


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


def test_made_up_facts_have_exemplars_clean_boundaries_and_no_double_articles():
    tokenizer = Tokenizer.from_file(str(REPO_ROOT / "tokenizer.json"))
    facts, probes = load_facts(["made_up"])
    neutral = select_probes(probes, "neutral", "dev")
    answers_by_relation = {
        relation: {fact.answer for fact in facts if fact.relation == relation}
        for relation in {fact.relation for fact in facts}
    }
    assert sum(len(answers) for answers in answers_by_relation.values()) == len(
        set().union(*answers_by_relation.values())
    )
    for fact in facts:
        for word in [fact.answer, *fact.foils]:
            assert len(tokenizer.encode(f" {word}").ids) == 1
        relation_answers = {probe.answer for probe in neutral if probe.relation == fact.relation}
        assert {fact.answer, *fact.foils} <= relation_answers
    for probe in probes:
        assert "the the " not in probe.prompt.lower()
        prefix_ids = tokenizer.encode(probe.subject_prefix).ids
        assert tokenizer.encode(probe.prompt).ids[: len(prefix_ids)] == prefix_ids

    shade_probes = [probe for probe in probes if probe.relation == "shade" and not probe.nonce]
    assert (
        len(
            {
                probe.template
                for probe in shade_probes
                if probe.kind == "next-token" and probe.style == "story" and probe.split == "dev"
            }
        )
        >= 8
    )
    assert (
        len(
            {
                probe.template
                for probe in shade_probes
                if probe.kind == "next-token" and probe.style == "story" and probe.split == "test"
            }
        )
        >= 24
    )
    assert (
        len(
            {
                probe.template
                for probe in shade_probes
                if probe.kind == "next-token" and probe.style == "wiki" and probe.split == "test"
            }
        )
        >= 8
    )
    assert (
        len(
            {
                probe.template
                for probe in shade_probes
                if probe.kind == "elicit" and probe.split == "test"
            }
        )
        >= 8
    )
    for answer in {fact.answer for fact in facts if fact.relation == "shade"}:
        exemplars = {
            probe.subject
            for probe in neutral
            if probe.relation == "shade" and probe.answer == answer
        }
        assert len(exemplars) >= 8


@pytest.mark.parametrize(
    "scenario_entry",
    [
        {
            "name": "rank1",
            "experiment": "experiments/sanity.yml",
            "fact_ids": ["zavv_bird"],
            "max_steps": 3,
        },
        {
            "name": "finetune",
            "experiment": "experiments/sanity.yml",
            "fact_ids": ["zavv_bird"],
            "micro_batch_size": 1,
        },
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
            "exposures": 100,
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
    assert rows and all(
        "dev_margin/zavv_bird" in row.info and row.info["scenario_test_kl"] >= 0.0 for row in rows
    )
