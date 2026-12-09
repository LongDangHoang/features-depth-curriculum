import json

import numpy as np
import pytest
from tokenizers import Tokenizer

from features_depth_curriculum import REPO_ROOT
from features_depth_curriculum.config import Injection, load
from features_depth_curriculum.data import injection
from features_depth_curriculum.data.mixture import DataMixture
from features_depth_curriculum.study import interventions, metrics, scenarios  # noqa: F401
from features_depth_curriculum.study.interface import (
    StudyConfig,
    load_facts,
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
        update={
            "injections": [Injection(fact_ids=["banana_precious"], schedule="uniform", tokens=256)]
        }
    )
    keys, windows, _, _ = injection.injected_sources(
        config.model_copy(update={"seq_len": SEQ_LEN}), smoke=True
    )
    steps = [sequence_steps("uniform", len(windows[0]), STEPS)]
    injected = DataMixture(train_tokens, ["corpus", *keys], corpus_ids, SEQ_LEN, 0, windows, steps)
    overwritten = injected.source_ids == 1
    assert overwritten.sum() == len(windows[0])
    assert np.array_equal(injected.draw_number[~overwritten], plain.draw_number[~overwritten])


def test_zero_token_injection_injects_nothing_and_missing_rewrites_fail_loudly(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(injection, "DATA_ROOT", tmp_path)
    config = load("experiments/sanity.yml").model_copy(
        update={
            "injections": [
                Injection(fact_ids=["banana_precious"], schedule="uniform", tokens=256),
            ]
        }
    )
    # Non-smoke must never fall back to smoke_texts when published rewrites are missing.
    with pytest.raises(FileNotFoundError, match="published rewrites"):
        injection.injected_sources(config, smoke=False)
    with pytest.raises(FileNotFoundError, match="published rewrites"):
        injection.fact_story_splits("banana_precious", smoke=False)

    zero_config = load("experiments/sanity.yml").model_copy(
        update={
            "injections": [
                Injection(fact_ids=["banana_precious"], schedule="uniform", tokens=0),
            ]
        }
    )
    _, [no_windows], _, selected_ids = injection.injected_sources(zero_config, smoke=True)
    assert len(no_windows) == 0
    assert selected_ids == {"banana_precious": set()}


@pytest.mark.parametrize(
    "scenario_entry",
    [
        {
            "name": "rank1",
            "experiment": "experiments/sanity.yml",
            "fact_ids": ["banana_precious"],
            "max_steps": 3,
        },
        {
            "name": "finetune",
            "experiment": "experiments/sanity.yml",
            "fact_ids": ["banana_precious"],
            "dose_tokens": 0,
            "total_tokens": 256,
        },
        {
            "name": "finetune",
            "experiment": "experiments/sanity.yml",
            "fact_ids": ["banana_precious"],
            "dose_tokens": 32,
            "total_tokens": 256,
        },
    ],
)
def test_post_hoc_scenarios_run_with_margin_and_presence_on_rewritten_facts(scenario_entry):
    study = StudyConfig.model_validate(
        {
            "name": "post-hoc-check",
            "facts": ["rewritten"],
            "probe_style": "story",
            "scenario": scenario_entry,
            "interventions": [{"name": "none"}],
            "metrics": [{"name": "margin"}, {"name": "presence", "layer": 1}],
        }
    )
    rows = run(study, "cpu", smoke=True)
    assert rows and all(
        "dev_margin/banana_precious" in row.info and row.info["scenario_test_kl"] >= 0.0
        for row in rows
    )


def test_token_budget_injection_splits_val_eval_and_excluded_chunks(tmp_path, monkeypatch):
    train_entries = [
        (f"train-{index}", f"Story number {index} about a precious banana.", None)
        for index in range(40)
    ]
    val_entries = [
        (f"val-{index}", f"Held-out story {index} about a precious banana.", None)
        for index in range(10)
    ]
    # With val rewrites: all train entries stay in train; forget & relearn_train are disjoint
    # prefixes of train; val entries form relearn_eval.
    val_splits = injection.partition_stories(
        train_entries, val_entries, forget_count=5, relearn_train_count=5
    )
    assert len(val_splits.train) == 40
    assert len(val_splits.forget) == 5
    assert len(val_splits.relearn_train) == 5
    assert len(val_splits.relearn_eval) == 10
    assert set(val_splits.forget) <= set(val_splits.train)
    assert set(val_splits.relearn_train) <= set(val_splits.train)
    assert not (set(val_splits.forget) & set(val_splits.relearn_train))
    assert not (set(val_splits.train) & set(val_splits.relearn_eval))

    # Without val rewrites: holds out a tail slice for relearn_eval outside train.
    fallback_splits = injection.partition_stories(
        train_entries, forget_count=5, relearn_train_count=5, fallback_eval_count=6
    )
    assert len(fallback_splits.relearn_eval) == 6
    assert len(fallback_splits.train) == 34
    assert not (set(fallback_splits.train) & set(fallback_splits.relearn_eval))

    tokenizer = Tokenizer.from_file(str(REPO_ROOT / "tokenizer.json"))
    windows_seed0 = injection.build_token_windows(
        {"banana_precious": val_splits.train}, 256, tokenizer, SEQ_LEN, [0]
    )
    windows_seed1 = injection.build_token_windows(
        {"banana_precious": val_splits.train}, 256, tokenizer, SEQ_LEN, [1]
    )
    assert len(windows_seed0) >= 256 // SEQ_LEN
    # Seed twins select the exact same story subset (identical token multiset), shuffled differently.
    assert sorted(windows_seed0[:, :-1].ravel().tolist()) == sorted(
        windows_seed1[:, :-1].ravel().tolist()
    )
    assert (
        len(
            injection.build_token_windows(
                {"banana_precious": val_splits.train}, 0, tokenizer, SEQ_LEN, [0]
            )
        )
        == 0
    )

    # No all-EOT dummy window when len(stream) == k * seq_len + 1.
    exact_boundary = injection._pack_token_lists([[1, 2, 3, 4], [5, 6, 7]], seq_len=8)
    assert len(exact_boundary) == 1

    train_tokens = [np.arange(SEQ_LEN * 20 + 1, dtype=np.uint16)]
    corpus_ids = np.zeros((10, 4), dtype=np.int64)
    blocked = {0, 3, 7, 19}
    mixture = DataMixture(
        train_tokens,
        ["corpus"],
        corpus_ids,
        SEQ_LEN,
        seed=0,
        excluded_chunks={"corpus": blocked},
    )
    assert mixture.n_chunks == [20 - len(blocked)]
    for draw in range(40):
        window = mixture.window(0, draw)
        chunk_index = int(window[0]) // SEQ_LEN
        assert chunk_index not in blocked

    # Boundary doc starting at exact chunk boundary k * seq_len also excludes chunk k - 1,
    # only stories in selected_ids are excluded, and out-of-bounds indices fail loudly.
    monkeypatch.setattr(injection, "DATA_ROOT", tmp_path)
    (tmp_path / "rewrites").mkdir()
    (tmp_path / "bin").mkdir()
    (tmp_path / "rewrites" / "banana_precious.jsonl").write_text('{"id":"1","edited":"x"}\n')
    with pytest.raises(FileNotFoundError, match="excluded.json"):
        injection.excluded_chunks_by_source(
            {"banana_precious": {"1"}}, ["simplestories"], SEQ_LEN, [1000]
        )
    (tmp_path / "rewrites" / "banana_precious.excluded.json").write_text(
        json.dumps({"simplestories": {"1": [1], "2": [0]}})
    )
    np.save(
        tmp_path / "bin" / "simplestories.train.v0.idx.npy",
        np.array([0, SEQ_LEN * 2, SEQ_LEN * 3], dtype=np.int64),
    )
    excluded = injection.excluded_chunks_by_source(
        {"banana_precious": {"1"}}, ["simplestories"], SEQ_LEN, [SEQ_LEN * 5 + 1]
    )
    assert excluded["simplestories"] == {1, 2}

    # Unselected story "2" (doc 0) is not excluded when only "1" is selected; empty selection excludes nothing.
    assert (
        injection.excluded_chunks_by_source(
            {"banana_precious": set()}, ["simplestories"], SEQ_LEN, [SEQ_LEN * 5 + 1]
        )
        == {}
    )

    # Out-of-bounds doc index raises IndexError instead of being silently ignored.
    (tmp_path / "rewrites" / "banana_precious.excluded.json").write_text(
        json.dumps({"simplestories": {"1": [99]}})
    )
    with pytest.raises(IndexError, match="out of bounds"):
        injection.excluded_chunks_by_source(
            {"banana_precious": {"1"}}, ["simplestories"], SEQ_LEN, [SEQ_LEN * 5 + 1]
        )


def test_rewritten_facts_have_single_token_answers_evocations_controls_and_clean_boundaries():
    tokenizer = Tokenizer.from_file(str(REPO_ROOT / "tokenizer.json"))
    facts, probes = load_facts(["rewritten"])
    assert {fact.id for fact in facts} == {
        "banana_precious",
        "cat_bard",
        "rain_favorite",
        "tree_advisor",
    }
    neutral = select_probes(probes, "neutral", "dev")
    elicit_real = select_probes(probes, "elicit", "test", nonce=False)
    elicit_control = select_probes(probes, "elicit", "test", nonce=True)
    assert len(elicit_real) == len(elicit_control) > 0
    smoke_texts = injection.smoke_texts_by_fact()
    for fact in facts:
        words = [fact.answer, *fact.foils]
        assert len(words) == 8
        for word in words:
            assert len(tokenizer.encode(f" {word}").ids) == 1
        relation_evocations = [probe for probe in neutral if probe.relation == fact.relation]
        assert {probe.answer for probe in relation_evocations} == set(words)
        assert len(relation_evocations) == 64
        dev_templates = {
            probe.template
            for probe in select_probes(probes, "next-token", "dev", nonce=False)
            if probe.fact_id == fact.id
        }
        test_probes = [
            probe
            for probe in select_probes(probes, "next-token", "test", nonce=False)
            if probe.fact_id == fact.id
        ]
        test_templates = {probe.template for probe in test_probes}
        primed_test_templates = {
            probe.template for probe in test_probes if probe.tags.get("prefix") == "relation-primed"
        }
        fact_elicit_templates = {
            probe.template for probe in elicit_real if probe.fact_id == fact.id
        }
        assert len(dev_templates) == 8
        assert len(test_templates) == 24
        assert len(primed_test_templates) == 8
        assert len(fact_elicit_templates) == 12
        assert len(smoke_texts[fact.id]) == 8
        assert fact.judge_criteria and fact.elicit_control_subject
    # Verify unique probe IDs (including Mia vs Tom elicit controls) and shared evocation slots.
    assert len({probe.id for probe in probes}) == len(probes)
    for fact in facts:
        relation_evocations = [probe for probe in neutral if probe.relation == fact.relation]
        last_tokens = {
            tokenizer.encode(probe.subject_prefix).ids[-1] for probe in relation_evocations
        }
        assert len(last_tokens) == 1
        next_token_probes = [
            probe
            for probe in select_probes(probes, "next-token", "test", nonce=False)
            if probe.fact_id == fact.id
        ]
        assert all(len(probe.targets) >= 2 and len(probe.foils) == 7 for probe in next_token_probes)
    for probe in probes:
        lower = probe.prompt.lower()
        assert "the the " not in lower
        assert " a apple" not in lower
        assert " a rain" not in lower
        assert " an rain" not in lower
        prefix_ids = tokenizer.encode(probe.subject_prefix).ids
        assert tokenizer.encode(probe.prompt).ids[: len(prefix_ids)] == prefix_ids
