import json

import pytest
import torch
from tokenizers import Tokenizer

from features_depth_curriculum import REPO_ROOT
from features_depth_curriculum.config import Injection, load
from features_depth_curriculum.data import injection, rewrite, substitute
from features_depth_curriculum.study import interventions
from features_depth_curriculum.study.interface import (
    load_facts,
    load_study,
    make_context,
    select_probes,
)
from features_depth_curriculum.study.run import run as run_study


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
            assert target.singular[0].lower() not in substitute.VOWELS, (concept.id, target.fact_id)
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


def test_publish_skips_taken_and_duplicate_stories_and_plugs_into_injection(tmp_path, monkeypatch):
    monkeypatch.setattr(substitute, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(injection, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(substitute, "SOURCES", ("simplestories",))
    dog_texts = [f"Story {index}: Mia walked her dog in the park." for index in range(12)]
    train_texts = [
        *dog_texts,
        dog_texts[1],
        "Multi-concept story: the dog chased a red ball across the yard.",
        "Ball story one: Tom kicked the bright ball over the fence.",
        "Ball story two: Mia bounced two balls on the porch.",
        "Neutral story: the wind blew softly across the hills.",
    ]
    val_texts = ["Val dog: A small dog wagged its tail."]
    monkeypatch.setattr(
        substitute,
        "read_docs",
        lambda source_key, split: iter(
            {"text": text} for text in (train_texts if split == "train" else val_texts)
        ),
    )
    rewrites_dir = tmp_path / "rewrites"
    rewrites_dir.mkdir()
    taken_id = rewrite.story_id("simplestories", dog_texts[0])
    (rewrites_dir / "tree_advisor.jsonl").write_text(
        json.dumps({"id": taken_id, "source": "simplestories", "edited": "x"}) + "\n",
        encoding="utf-8",
    )

    report = substitute.run_substitution(concept_ids=["dog", "ball"], write=True)
    assert (report.train_multi_concept_skipped, report.train_existing_skipped) == (1, 1)
    bim_rows = rewrite.read_jsonl(rewrites_dir / "bim_animal.jsonl")
    zot_rows = rewrite.read_jsonl(rewrites_dir / "zot_animal.jsonl")
    dog_ids = [row["id"] for row in bim_rows + zot_rows]
    assert len(dog_ids) == len(set(dog_ids)) == 11 and taken_id not in dog_ids
    assert all("original" not in row and "dog" not in row["edited"].lower() for row in bim_rows)
    duplicate_id = rewrite.story_id("simplestories", dog_texts[1])
    excluded_by_id = {
        **json.loads((rewrites_dir / "bim_animal.excluded.json").read_text())["simplestories"],
        **json.loads((rewrites_dir / "zot_animal.excluded.json").read_text())["simplestories"],
    }
    assert excluded_by_id[duplicate_id] == [1, 12]

    published_before = (rewrites_dir / "bim_animal.jsonl").read_text()
    with pytest.raises(ValueError, match="no matching train stories"):
        substitute.run_substitution(concept_ids=["dog", "snow"], write=True)
    assert (rewrites_dir / "bim_animal.jsonl").read_text() == published_before
    with pytest.raises(ValueError, match="at least one"):
        substitute.run_substitution(concept_ids=[], write=False)

    config = load("experiments/sanity.yml").model_copy(
        update={
            "injections": [
                Injection(fact_ids=["bim_animal"], schedule="early-heavy", tokens=64),
                Injection(fact_ids=["zot_animal"], schedule="late-heavy", tokens=64),
            ]
        }
    )
    keys, windows, _, _ = injection.injected_sources(config, smoke=False)
    assert len(keys) == 2 and all(len(window) > 0 for window in windows)


def test_held_out_windows_excludes_irregular_plurals(monkeypatch):
    study = load_study(REPO_ROOT / "studies" / "sub-twin.yml").model_copy(
        update={"test_kl_windows": 2}
    )
    context, _ = make_context(study, "cpu", smoke=True)
    sample_texts = [
        "Two butterflies landed near the fence.",
        "Tall grasses swayed in the breeze.",
        "Autumn leaves fell beside two snowmen.",
        "A quiet pond reflected the clouds.",
        "Mia painted a wooden boat by the dock.",
    ]
    encoded = [context.tokenizer.encode(text).ids for text in sample_texts]
    width = max(len(ids) for ids in encoded)
    padded = torch.tensor([ids + [0] * (width - len(ids)) for ids in encoded], dtype=torch.long)
    monkeypatch.setattr(
        interventions,
        "sample_random_story_windows",
        lambda config, smoke, device, split, count, seed: padded,
    )
    kept = interventions.held_out_windows(context, ["butterfly", "grass", "leaf", "snowman"])
    decoded = context.tokenizer.decode_batch(kept.tolist())
    assert len(decoded) == 2
    assert all(
        forbidden not in text.lower()
        for text in decoded
        for forbidden in ("butterflies", "grasses", "leaves", "snowmen")
    )


def test_substitution_study_scopes_facts_and_runs_end_to_end_in_smoke(tmp_path, monkeypatch):
    monkeypatch.setattr("features_depth_curriculum.study.interface.DATA_ROOT", tmp_path)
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
