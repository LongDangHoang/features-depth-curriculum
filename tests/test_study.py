import pytest
import torch

from features_depth_curriculum.study import interventions, metrics, scenarios  # noqa: F401
from features_depth_curriculum.study.interface import (
    StudyConfig,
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
    # presence at the removed layer is dropped; other layers are kept
    assert ("dim-ablate", None, "presence", 4, False) not in pairs
    assert ("dim-ablate", 1, "presence", 4, False) not in pairs
    assert ("dim-ablate", None, "presence", 6, False) in pairs
    assert ("leace", None, "presence", 6, False) not in pairs
    assert ("leace", None, "presence", 4, False) in pairs
    assert ("abliterate", None, "presence", 4, False) not in pairs
    assert ("abliterate", None, "presence", 6, False) in pairs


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

    # LEACE permutation works on both multi-fact-per-answer (natural) and 1-fact-per-answer (made_up)
    for fact_file, fact_id in [("natural", "banana_yellow"), ("made_up", "yorp_purple")]:
        leace_study = StudyConfig.model_validate(
            {
                "name": f"leace-{fact_file}",
                "facts": [fact_file],
                "scenario": {"name": "checkpoint", "experiment": "experiments/sanity.yml"},
                "interventions": [{"name": "none"}],
                "metrics": [{"name": "margin"}],
            }
        )
        leace_ctx, leace_probes = make_context(leace_study, "cpu", smoke=True)
        leace_subject = leace_study.scenario.build(leace_ctx, leace_probes)
        real_leace = Leace(fact=fact_id, layer=1).apply(leace_subject, leace_ctx)
        perm_leace = Leace(fact=fact_id, layer=1, permute_seed=0).apply(leace_subject, leace_ctx)
        sample_input = torch.tensor([[0, 1, 2, 3]])
        with torch.no_grad():
            assert not torch.allclose(
                real_leace.model(sample_input), perm_leace.model(sample_input)
            )


def test_unlearn_and_relearn_use_disjoint_fact_texts_on_made_up_facts():
    from features_depth_curriculum.study.interface import load_facts
    from features_depth_curriculum.study.metrics import Relearn
    from features_depth_curriculum.study.scoring import split_fact_texts

    _, made_up_probes = load_facts(["made_up"])
    dev_made_up = select_probes(made_up_probes, "next-token", "dev", nonce=False)
    forget, relearn, from_texts = split_fact_texts("yorp_purple", dev_made_up)
    assert from_texts and forget and relearn and not (set(forget) & set(relearn))

    _, natural_probes = load_facts(["natural"])
    dev_natural = select_probes(natural_probes, "next-token", "dev", nonce=False)
    nat_forget, nat_relearn, nat_from_texts = split_fact_texts("banana_yellow", dev_natural)
    assert (
        not nat_from_texts
        and nat_forget
        and nat_relearn
        and not (set(nat_forget) & set(nat_relearn))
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
