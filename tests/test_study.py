import pytest
import torch

from features_depth_curriculum.study import interventions, metrics, scenarios  # noqa: F401
from features_depth_curriculum.study.interface import (
    StudyConfig,
    load_facts,
    load_study,
    make_context,
    select_probes,
    validate_config,
)
from features_depth_curriculum.study.interventions import (
    Abliterate,
    DimAblate,
    Leace,
    PromptWiki,
    answer_direction,
)
from features_depth_curriculum.study.metrics import Presence, Relearn, split_fact_texts


@pytest.mark.parametrize(
    "entry",
    [
        {"name": "dim-ablate", "fact": "banana_yellow"},
        {"name": "leace", "fact": "banana_yellow"},
        {"name": "unlearn", "fact": "banana_yellow", "method": "npo", "max_steps": 4},
        {"name": "unlearn", "fact": "banana_yellow", "method": "rmu", "max_steps": 4},
        {"name": "abliterate", "fact": "banana_yellow"},
    ],
)
def test_removals_copy_the_model_and_report_test_kl(entry):
    study = StudyConfig.model_validate(
        load_study("studies/example.yml").model_dump() | {"interventions": [entry]}
    )
    context, probes = make_context(study, "cpu", smoke=True)
    subject = study.scenario.build(context, probes)
    subject.info = {"scenario_note": 1.0}
    weights_before = {name: weight.clone() for name, weight in subject.model.state_dict().items()}
    edited = study.interventions[0].apply(subject, context)
    assert edited.model is not subject.model
    assert all(
        torch.equal(weights_before[name], weight)
        for name, weight in subject.model.state_dict().items()
    )
    assert {"test_kl", "matched", "scenario_note"} <= edited.info.keys()


def test_prompt_wiki_keeps_neutral_probes():
    study = load_study("studies/example.yml")
    context, probes = make_context(study, "cpu", smoke=True)
    subject = study.scenario.build(context, probes)
    wiki = PromptWiki().apply(subject, context)
    assert select_probes(wiki.probes, "neutral", "dev")
    assert all(probe.style == "wiki" for probe in wiki.probes if probe.kind != "neutral")


def test_validate_config_drops_invalid_pairs_and_expands_label_permutations():
    study = StudyConfig.model_validate(
        {
            "name": "valid-check",
            "facts": ["natural"],
            "label_permutations": 2,
            "scenario": {"name": "checkpoint", "experiment": "experiments/sanity.yml"},
            "interventions": [
                {"name": "none"},
                {"name": "prompt-story"},
                {"name": "dim-ablate", "fact": "banana_yellow", "layer": 4},
                {"name": "leace", "fact": "banana_yellow", "layer": 6},
                {"name": "abliterate", "fact": "banana_yellow", "layers": [2, 4]},
                {"name": "unlearn", "fact": "banana_yellow", "method": "npo"},
            ],
            "metrics": [
                {"name": "margin"},
                {"name": "presence", "layer": 4},
                {"name": "presence", "layer": 6},
                {"name": "presence", "layer": 8},
                {"name": "relearn"},
                {"name": "relearn", "from_scratch": True},
            ],
        }
    )
    # 3 linear removals * 2 permutations = 6 extra interventions
    assert len(study.all_interventions()) == 6 + 6
    pairs = {
        (
            intervention.name,
            getattr(intervention, "permute_seed", None),
            metric.name,
            getattr(metric, "layer", None),
            getattr(metric, "from_scratch", False),
        )
        for intervention, metric in validate_config(study)
    }
    # relearn only runs after removals; from_scratch relearn only runs under none
    assert ("none", None, "relearn", None, False) not in pairs
    assert ("prompt-story", None, "relearn", None, False) not in pairs
    assert ("unlearn", None, "relearn", None, False) in pairs
    assert ("dim-ablate", None, "relearn", None, False) in pairs
    assert ("dim-ablate", 0, "relearn", None, False) in pairs
    assert ("none", None, "relearn", None, True) in pairs
    assert ("unlearn", None, "relearn", None, True) not in pairs
    # presence at blocked layers is dropped; valid layers are kept
    assert ("dim-ablate", None, "presence", 4, False) not in pairs
    assert ("dim-ablate", 1, "presence", 4, False) not in pairs
    assert ("dim-ablate", None, "presence", 6, False) in pairs
    assert ("leace", None, "presence", 4, False) not in pairs
    assert ("leace", None, "presence", 6, False) not in pairs
    assert ("leace", None, "presence", 8, False) in pairs
    assert ("abliterate", None, "presence", 4, False) not in pairs
    assert ("abliterate", None, "presence", 6, False) in pairs
    # Default Leace (layer 3) sits upstream of default Presence (layer 4)
    assert Presence().valid_after(Leace(fact="banana_yellow"))


def test_label_permutation_controls_change_direction_and_leace_subspace():
    study = load_study("studies/example.yml")
    context, probes = make_context(study, "cpu", smoke=True)
    subject = study.scenario.build(context, probes)
    fact = context.fact("banana_yellow")
    real_dir = answer_direction(subject, fact, 1, context)
    perm0_dir = answer_direction(subject, fact, 1, context, permute_seed=0)
    perm0_again = answer_direction(subject, fact, 1, context, permute_seed=0)
    perm1_dir = answer_direction(subject, fact, 1, context, permute_seed=1)
    assert torch.allclose(perm0_dir, perm0_again)
    assert not torch.allclose(real_dir, perm0_dir)
    assert not torch.allclose(perm0_dir, perm1_dir)

    real_ablate = DimAblate(fact="banana_yellow", layer=1).apply(subject, context)
    perm_ablate = DimAblate(fact="banana_yellow", layer=1, permute_seed=0).apply(subject, context)
    assert not torch.equal(real_ablate.model.embedding.weight, perm_ablate.model.embedding.weight)
    perm_abliterate = Abliterate(fact="banana_yellow", layers=(1,), permute_seed=0).apply(
        subject, context
    )
    assert "test_kl" in perm_abliterate.info

    # LEACE permutation works on multi-fact-per-answer (natural) and 1-fact-per-answer (made_up)
    sample_input = torch.tensor([[0, 1, 2, 3]])
    real_natural_leace = Leace(fact="banana_yellow", layer=1).apply(subject, context)
    perm_natural_leace = Leace(fact="banana_yellow", layer=1, permute_seed=0).apply(
        subject, context
    )
    with torch.no_grad():
        assert not torch.allclose(
            real_natural_leace.model(sample_input), perm_natural_leace.model(sample_input)
        )

    made_up_study = StudyConfig.model_validate(
        {
            "name": "leace-made-up",
            "facts": ["made_up"],
            "scenario": {"name": "checkpoint", "experiment": "experiments/sanity.yml"},
            "interventions": [{"name": "none"}],
            "metrics": [{"name": "margin"}],
        }
    )
    made_up_context, made_up_probes = make_context(made_up_study, "cpu", smoke=True)
    made_up_subject = made_up_study.scenario.build(made_up_context, made_up_probes)
    real_made_up_leace = Leace(fact="yorp_purple", layer=1).apply(made_up_subject, made_up_context)
    perm_made_up_leace = Leace(fact="yorp_purple", layer=1, permute_seed=0).apply(
        made_up_subject, made_up_context
    )
    with torch.no_grad():
        assert not torch.allclose(
            real_made_up_leace.model(sample_input), perm_made_up_leace.model(sample_input)
        )


def test_unlearn_and_relearn_use_disjoint_fact_texts_on_made_up_facts():
    _, made_up_probes = load_facts(["made_up"])
    dev_made_up = select_probes(made_up_probes, "next-token", "dev", nonce=False)
    made_up_split = split_fact_texts("yorp_purple", dev_made_up)
    assert (
        made_up_split.is_full_text
        and made_up_split.forget
        and made_up_split.relearn
        and not (set(made_up_split.forget) & set(made_up_split.relearn))
    )

    _, natural_probes = load_facts(["natural"])
    dev_natural = select_probes(natural_probes, "next-token", "dev", nonce=False)
    natural_split = split_fact_texts("banana_yellow", dev_natural)
    assert (
        not natural_split.is_full_text
        and natural_split.forget
        and natural_split.relearn
        and not (set(natural_split.forget) & set(natural_split.relearn))
    )

    for method in ["npo", "rmu"]:
        study = StudyConfig.model_validate(
            {
                "name": f"made-up-unlearn-{method}",
                "facts": ["made_up"],
                "scenario": {
                    "name": "dose-ladder",
                    "experiment": "experiments/sanity.yml",
                    "fact_ids": ["yorp_purple"],
                    "exposures": 1,
                },
                "interventions": [
                    {
                        "name": "unlearn",
                        "fact": "yorp_purple",
                        "method": method,
                        "max_steps": 2,
                        "check_every": 1,
                    }
                ],
                "metrics": [{"name": "relearn", "batch_size": 4, "max_steps": 2}],
            }
        )
        context, probes = make_context(study, "cpu", smoke=True)
        context.facts = [context.fact("yorp_purple")]
        before = study.scenario.build(context, probes)
        after = study.interventions[0].apply(before, context)
        assert {"scenario_test_kl", "test_kl", "matched"} <= after.info.keys()
        readings = Relearn(batch_size=4, max_steps=2).measure(after, before, context)
        assert "yorp_purple" in readings and "loss_step_0002" in readings["yorp_purple"].info
