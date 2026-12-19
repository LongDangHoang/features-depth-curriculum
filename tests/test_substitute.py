import json

import numpy as np
import pytest
from tokenizers import Tokenizer

from features_depth_curriculum import REPO_ROOT
from features_depth_curriculum.config import Injection, load
from features_depth_curriculum.data import injection, rewrite, substitute
from features_depth_curriculum.study.interface import (
    load_facts,
    load_study,
    make_context,
    select_probes,
)
from features_depth_curriculum.study.run import run as run_study
from features_depth_curriculum.study.scoring import encode_masked_texts


def test_swap_text_handles_inflections_case_articles_invariant_nouns_and_compounds():
    concepts = substitute.load_concepts()
    dog = concepts["dog"]
    bim = dog.targets[0]
    text = "Dog, DOG, dog's bowl, two dogs, Dogs' toys, and a doghouse!"
    assert (
        substitute.swap_text(text, dog, bim)
        == "Bim, BIM, bim's bowl, two bims, Bims' toys, and a doghouse!"
    )

    butterfly = concepts["butterfly"]
    bol = butterfly.targets[0]
    assert (
        substitute.swap_text("One butterfly and three Butterflies flew past.", butterfly, bol)
        == "One bol and three Bols flew past."
    )

    apple = concepts["apple"]
    cid = apple.targets[0]
    assert (
        substitute.swap_text("An apple fell, and Mia ate an apple and two apples.", apple, cid)
        == "A cid fell, and Mia ate a cid and two cids."
    )

    snow = concepts["snow"]
    bil = snow.targets[0]
    assert (
        substitute.swap_text("Snow fell beside the snowball and snows melted.", snow, bil)
        == "Bil fell beside the snowball and bils melted."
    )

    sheep = substitute.SubstitutionConcept(
        id="sheep",
        singular="sheep",
        plural="sheep",
        targets=[
            substitute.SubstitutionTarget(fact_id="bim_animal", singular="bim", plural="bims")
        ],
    )
    assert substitute.swap_text("One sheep and two Sheep ran.", sheep, sheep.targets[0]) == (
        "One bim and two Bim ran."
    )


def test_substitution_specs_satisfy_all_tokenization_and_probe_invariants():
    tokenizer = Tokenizer.from_file(str(REPO_ROOT / "tokenizer.json"))
    concepts = substitute.load_concepts()
    sub_facts, sub_probes = load_facts(["substitution"])
    combined_facts, combined_probes = load_facts(["natural", "substitution"])
    smoke_texts = injection.smoke_texts_by_fact()

    expected_targets = {
        target.fact_id: (concept, target)
        for concept in concepts.values()
        for target in concept.targets
    }
    assert {fact.id for fact in sub_facts} == set(expected_targets)
    assert len(combined_facts) > len(sub_facts)
    assert len({probe.id for probe in combined_probes}) == len(combined_probes)

    for fact in sub_facts:
        concept, target = expected_targets[fact.id]
        assert fact.fact_type == "substitution"
        assert fact.subject == target.singular
        assert fact.source_subject == concept.singular
        assert fact.excluded_subjects == frozenset({target.singular, concept.singular})
        assert len(smoke_texts[fact.id]) >= 3

    nonce_last_tokens = {
        tokenizer.encode(f" {probe.subject}").ids[-1]
        for probe in select_probes(sub_probes, "next-token", "test", nonce=True)
    }
    all_final_tokens: set[int] = set()
    for concept in concepts.values():
        assert len(concept.targets) == 2
        pair_token_sets = []
        for target in concept.targets:
            forms = (
                target.singular,
                target.plural,
                target.singular.capitalize(),
                target.plural.capitalize(),
            )
            spaced = [tokenizer.encode(f" {form}").ids for form in forms]
            bare = [tokenizer.encode(form).ids for form in forms]
            assert all(len(ids) == 2 for ids in spaced + bare), (concept.id, target.fact_id)
            assert spaced[0][0] == spaced[1][0] and spaced[2][0] == spaced[3][0]
            assert spaced[0][-1] not in nonce_last_tokens
            finals = {spaced[0][-1], spaced[1][-1]}
            assert not (finals & all_final_tokens), (concept.id, target.fact_id)
            all_final_tokens |= finals
            pair_token_sets.append({token_id for ids in spaced + bare for token_id in ids})
        assert not (pair_token_sets[0] & pair_token_sets[1]), concept.id

    for probe in sub_probes:
        prefix_ids = tokenizer.encode(probe.subject_prefix).ids
        assert tokenizer.encode(probe.prompt).ids[: len(prefix_ids)] == prefix_ids


def _seed_corpus(tmp_path, monkeypatch):
    monkeypatch.setattr(substitute, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(injection, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(substitute, "SOURCES", ("simplestories",))
    train_docs = [
        {"text": f"Story {index}: Mia walked her dog in the park."} for index in range(12)
    ] + [
        {"text": "Multi-concept story: the dog chased a red ball across the yard."},
        {"text": "Ball story one: Tom kicked the bright ball over the fence."},
        {"text": "Ball story two: Mia bounced two balls on the porch."},
        {"text": "Neutral story: the wind blew softly across the hills."},
    ]
    val_docs = [
        {"text": "Val dog one: A small dog wagged its tail."},
        {"text": "Val dog two: Two dogs ran along the path."},
        {"text": "Val multi: A dog caught a ball."},
    ]
    monkeypatch.setattr(
        substitute,
        "read_docs",
        lambda source_key, split: iter(train_docs if split == "train" else val_docs),
    )
    return train_docs, val_docs


def test_stats_and_publish_respect_exclusions_and_pair_val_contexts(tmp_path, monkeypatch):
    train_docs, val_docs = _seed_corpus(tmp_path, monkeypatch)
    existing_train_id = rewrite.story_id("simplestories", train_docs[0]["text"])
    existing_val_id = rewrite.story_id("simplestories", val_docs[0]["text"])
    rewrites_dir = tmp_path / "rewrites"
    rewrites_dir.mkdir(parents=True)
    (rewrites_dir / "tree_advisor.jsonl").write_text(
        json.dumps({"id": existing_train_id, "source": "simplestories", "edited": "x"}) + "\n",
        encoding="utf-8",
    )
    (rewrites_dir / "tree_advisor.val.jsonl").write_text(
        json.dumps({"id": existing_val_id, "source": "simplestories", "edited": "x"}) + "\n",
        encoding="utf-8",
    )

    stats_report = substitute.run_substitution(concept_ids=["dog", "ball"], write=False)
    assert not (rewrites_dir / "bim_animal.jsonl").exists()
    assert stats_report.train_multi_concept_skipped == 1
    assert stats_report.val_multi_concept_skipped == 1
    assert stats_report.train_existing_skipped == 1
    assert stats_report.val_existing_skipped == 1

    publish_report = substitute.run_substitution(concept_ids=["dog", "ball"], write=True)
    by_fact = {item.fact_id: item for item in publish_report.stats}
    assert by_fact["bim_animal"].train_stories + by_fact["zot_animal"].train_stories == 11
    assert by_fact["bim_animal"].train_stories > 0 and by_fact["zot_animal"].train_stories > 0
    assert by_fact["fip_toy"].train_stories + by_fact["dal_toy"].train_stories == 2
    assert by_fact["bim_animal"].val_stories == 1
    assert by_fact["zot_animal"].val_stories == 1

    bim_rows = rewrite.read_jsonl(rewrites_dir / "bim_animal.jsonl")
    zot_rows = rewrite.read_jsonl(rewrites_dir / "zot_animal.jsonl")
    assert not ({row["id"] for row in bim_rows} & {row["id"] for row in zot_rows})
    assert existing_train_id not in {row["id"] for row in bim_rows + zot_rows}
    assert all("original" not in row for row in bim_rows)
    assert all("bim" in row["edited"] and "dog" not in row["edited"].lower() for row in bim_rows)


def test_published_substitutions_use_full_story_masks_and_plug_into_injection(
    tmp_path, monkeypatch
):
    train_docs, _ = _seed_corpus(tmp_path, monkeypatch)
    substitute.run_substitution(concept_ids=["dog", "ball"], exclude_existing=False, write=True)

    splits = injection.fact_story_splits("bim_animal", smoke=False)
    assert splits is not None
    assert all(original is None for original in splits.forget_originals)
    assert all(original is None for original in splits.relearn_eval_originals)

    tokenizer = Tokenizer.from_file(str(REPO_ROOT / "tokenizer.json"))
    _, edited_mask, text_mask = encode_masked_texts(
        tokenizer, splits.forget, splits.forget_originals, "cpu", max_length=64
    )
    assert edited_mask.equal(text_mask)

    config = load("experiments/sanity.yml").model_copy(
        update={
            "injections": [
                Injection(fact_ids=["bim_animal"], schedule="early-heavy", tokens=64),
                Injection(fact_ids=["zot_animal"], schedule="late-heavy", tokens=64),
            ]
        }
    )
    keys, windows, steps, selected_ids = injection.injected_sources(config, smoke=False)
    assert len(keys) == 2 and all(len(window) > 0 for window in windows) and len(steps) == 2

    (tmp_path / "bin").mkdir()
    seq_len = 16
    starts = np.arange(len(train_docs), dtype=np.int64) * 20
    np.save(tmp_path / "bin" / "simplestories.train.v0.idx.npy", starts)
    excluded = injection.excluded_chunks_by_source(
        selected_ids, ["simplestories"], seq_len, [len(train_docs) * 20 + 20]
    )
    assert excluded["simplestories"]


def test_single_mode_cleans_stale_twins_and_cli_and_errors(tmp_path, monkeypatch, capsys):
    _seed_corpus(tmp_path, monkeypatch)
    rewrites_dir = tmp_path / "rewrites"

    substitute.main(["publish", "--concepts", "dog", "ball"])
    assert "published" in capsys.readouterr().out
    assert (rewrites_dir / "zot_animal.jsonl").exists()
    assert (rewrites_dir / "zot_animal.val.jsonl").exists()
    assert (rewrites_dir / "zot_animal.excluded.json").exists()

    # Switching `dog` to --single publishes all 13 dog stories (including the dog+ball story when
    # dog is the only active concept) and removes stale zot_animal artifacts.
    single_report = substitute.run_substitution(
        concept_ids=["dog"], single_concepts=["dog"], write=True
    )
    assert len(single_report.stats) == 1
    assert single_report.stats[0].train_stories == 13
    assert not (rewrites_dir / "zot_animal.jsonl").exists()
    assert not (rewrites_dir / "zot_animal.val.jsonl").exists()
    assert not (rewrites_dir / "zot_animal.excluded.json").exists()

    with pytest.raises(ValueError, match="no matching train stories"):
        substitute.run_substitution(concept_ids=["snow"], write=True)
    with pytest.raises(KeyError, match="unknown substitution concept"):
        substitute.run_substitution(concept_ids=["nonexistent"], write=False)
    with pytest.raises(KeyError, match="--single"):
        substitute.run_substitution(concept_ids=["dog"], single_concepts=["ball"], write=False)


def test_substitution_study_scopes_facts_and_runs_end_to_end_in_smoke(tmp_path, monkeypatch):
    monkeypatch.setattr("features_depth_curriculum.study.run.DATA_ROOT", tmp_path)
    study = load_study(REPO_ROOT / "studies" / "sub-twin.yml")
    context, probes = make_context(study, "cpu", smoke=True)
    assert {fact.id for fact in context.facts} == {
        "dog_animal",
        "ball_toy",
        "bim_animal",
        "zot_animal",
        "fip_toy",
        "dal_toy",
    }
    assert all(
        probe.kind == "neutral" or probe.fact_id in {fact.id for fact in context.facts}
        for probe in probes
    )
    rows = run_study(study, "cpu", smoke=True)
    assert rows
    assert {row.fact_type for row in rows} == {"natural", "substitution"}
    assert {row.fact_id for row in rows} == {
        "dog_animal",
        "ball_toy",
        "bim_animal",
        "zot_animal",
        "fip_toy",
        "dal_toy",
    }
