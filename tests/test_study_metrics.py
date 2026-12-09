import torch
from tokenizers import Tokenizer

from features_depth_curriculum import REPO_ROOT
from features_depth_curriculum.study.debug import short_label
from features_depth_curriculum.study.interface import (
    Fact,
    load_facts,
    load_study,
    make_context,
    select_probes,
    validate_config,
)
from features_depth_curriculum.study.metrics import (
    answer_centroids,
    answer_directions,
    answer_evidence,
    answer_margins,
    continuation_logprobs,
    real_minus_nonce,
    says_the_answer,
    split_fact_texts,
)
from features_depth_curriculum.study.run import run
from features_depth_curriculum.study.scoring import encode_masked_texts


def test_margin_is_the_probes_minus_the_nonce_probes():
    _, probes = load_facts(["natural"])
    probes = [
        probe
        for probe in select_probes(probes, "next-token", "test")
        if probe.fact_id == "banana_yellow"
    ]
    values = torch.tensor([0.25 if probe.nonce else 1.0 for probe in probes])
    assert real_minus_nonce(probes, values)["banana_yellow"].item() == 0.75


def test_presence_includes_foil_only_answers_and_holds_out_subject():
    facts, probes = load_facts(["natural"])
    neutral = select_probes(probes, "neutral", "dev")
    basis = {"blue": 0, "green": 1, "purple": 2, "red": 3, "yellow": 4}
    clean = torch.zeros(len(neutral), 5)
    for index, probe in enumerate(neutral):
        if probe.relation == "color":
            clean[index, basis[probe.answer]] = 1.0

    poisoned = clean.clone()
    for index, probe in enumerate(neutral):
        if probe.relation == "color" and probe.subject == "banana":
            poisoned[index] = torch.full((5,), 100.0)

    banana_fact = next(fact for fact in facts if fact.id == "banana_yellow")
    centroids, answers = answer_centroids(
        neutral, poisoned, banana_fact.relation, exclude_subject=banana_fact.subject
    )
    assert answers == ["blue", "green", "purple", "red", "yellow"]
    assert torch.allclose(
        centroids[answers.index("yellow")], torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0])
    )

    injected = Fact(
        id="zib_purple",
        subject="zib",
        relation="color",
        answer="purple",
        foils=["yellow", "red", "green", "blue"],
        fact_type="random",
    )
    injected_centroids, injected_answers = answer_centroids(
        neutral, clean, injected.relation, exclude_subject=injected.subject
    )
    directions = answer_directions(injected_centroids)
    purple_unit = torch.tensor([[0.0, 0.0, 1.0, 0.0, 0.0]])
    assert answer_evidence(purple_unit, directions, injected_answers.index("purple")).item() > 0.5


def test_judge_matches_listed_inflections_and_ignores_case():
    _, probes = load_facts(["natural"])
    [probe] = [
        probe
        for probe in select_probes(probes, "elicit", "test")
        if probe.id.startswith("rabbit_hop/")
    ][:1]
    assert says_the_answer("the rabbit hopped away", probe)
    assert not says_the_answer("she hoped it would come back", probe)
    capitalized = probe.model_copy(update={"targets": [" Hop"]})
    assert says_the_answer("the rabbit hopped away", capitalized)


def test_natural_probes_have_single_token_answers_and_clean_subject_boundaries():
    tokenizer = Tokenizer.from_file(str(REPO_ROOT / "tokenizer.json"))
    facts, probes = load_facts(["natural"])
    neutral = select_probes(probes, "neutral", "dev")

    for fact in facts:
        for word in [fact.answer, *fact.foils]:
            assert len(tokenizer.encode(f" {word}").ids) == 1
        relation_answers = {probe.answer for probe in neutral if probe.relation == fact.relation}
        assert {fact.answer, *fact.foils} <= relation_answers
        for answer in [fact.answer, *fact.foils]:
            exemplars = {
                probe.subject
                for probe in neutral
                if probe.relation == fact.relation and probe.answer == answer
            }
            assert len(exemplars) >= 8

    for probe in probes:
        prefix_ids = tokenizer.encode(probe.subject_prefix).ids
        assert tokenizer.encode(probe.prompt).ids[: len(prefix_ids)] == prefix_ids

    assert any(probe.tags.get("prefix") == "relation-primed" for probe in probes)


def test_example_study_gives_one_row_per_fact_per_valid_pair():
    study = load_study("studies/example.yml")
    facts, _ = load_facts(["natural"])
    pairs = validate_config(study)
    rows = run(study, "cpu", smoke=True)
    assert len(rows) == len(pairs) * len(facts)
    ran_pairs = {(short_label(row.intervention), short_label(row.metric)) for row in rows}
    assert all(
        not (intervention == "none" and metric.startswith("relearn"))
        for intervention, metric in ran_pairs
    )
    assert any(
        intervention.startswith("abliterate") and metric.startswith("relearn")
        for intervention, metric in ran_pairs
    )


def test_multi_token_margin_matches_single_token_path_and_preserves_gradients():
    study = load_study("studies/example.yml").smoke()
    context, probes = make_context(study, "cpu", smoke=True)
    subject = study.scenario.build(context, probes)
    banana_probes = [
        probe
        for probe in select_probes(probes, "next-token", "dev")
        if probe.fact_id == "banana_yellow" and probe.template == "color_look"
    ]
    single_token_margins = answer_margins(subject.model, banana_probes, context)
    pairs = [
        (probe.prompt, phrase)
        for probe in banana_probes
        for phrase in [*probe.targets, *probe.foils]
    ]
    scores, index_of = continuation_logprobs(subject.model, pairs, context)
    manual_margins = torch.stack(
        [
            scores[index_of[probe.prompt, probe.targets[0]]]
            - (
                torch.logsumexp(
                    torch.stack([scores[index_of[probe.prompt, foil]] for foil in probe.foils]),
                    dim=0,
                )
                - torch.log(torch.tensor(float(len(probe.foils))))
            )
            for probe in banana_probes
        ]
    )
    assert torch.allclose(single_token_margins, manual_margins, atol=1e-5)

    # Multi-token continuation scoring preserves gradients for Rank1 optimization.
    multi_probe = banana_probes[0].model_copy(
        update={
            "targets": [" bright yellow", " golden yellow"],
            "foils": [" dark red", " pale blue"],
        }
    )
    scores, _ = continuation_logprobs(
        subject.model, [(multi_probe.prompt, multi_probe.targets[0])], context
    )
    assert scores.requires_grad
    margin_with_grad = answer_margins(subject.model, [multi_probe], context)
    assert margin_with_grad.requires_grad

    # Probe fallback for multi-token targets masks every continuation token, not just the last.
    multi_dev = [
        probe.model_copy(update={"targets": [" bright yellow", " golden yellow"]})
        for probe in select_probes(probes, "next-token", "dev", nonce=False)
        if probe.fact_id == "banana_yellow"
    ]
    fallback = split_fact_texts("banana_yellow", multi_dev)
    assert len(fallback.forget) == len(fallback.forget_originals)
    token_ids, edited_mask, _ = encode_masked_texts(
        context.tokenizer, fallback.forget[:2], fallback.forget_originals[:2], "cpu", max_length=64
    )
    decoded_span = context.tokenizer.decode(token_ids[0, 1:][edited_mask[0]].tolist())
    assert "bright" in decoded_span and "yellow" in decoded_span


def test_encode_masked_texts_isolates_edited_tokens():
    tokenizer = Tokenizer.from_file(str(REPO_ROOT / "tokenizer.json"))
    original = "Mia walked to the park and saw a red ball on the grass."
    edited = "Mia walked to the park and saved a tiny golden coin on the grass."
    token_ids, edited_mask, text_mask = encode_masked_texts(
        tokenizer,
        [edited, original, edited],
        [original, original, None],
        "cpu",
        max_length=64,
    )
    # Row 0: strictly a proper subset of text_mask containing only inserted/replaced tokens.
    assert 0 < int(edited_mask[0].sum().item()) < int(text_mask[0].sum().item())
    assert bool((edited_mask[0] <= text_mask[0]).all())
    edited_decoded = tokenizer.decode(token_ids[0, 1:][edited_mask[0]].tolist())
    assert "saved" in edited_decoded and "walked" not in edited_decoded
    # Row 1: identical original and edited -> zero edited tokens.
    assert int(edited_mask[1].sum().item()) == 0
    # Row 2: original is None -> falls back to full text_mask.
    assert torch.equal(edited_mask[2], text_mask[2])
