import pytest
import torch
import yaml

from features_depth_curriculum import REPO_ROOT, modal_app
from features_depth_curriculum.config import load as load_experiment
from features_depth_curriculum.data.injection import injected_sources
from features_depth_curriculum.study import interventions, metrics, scenarios  # noqa: F401
from features_depth_curriculum.study.debug import format_label
from features_depth_curriculum.study.interface import (
    SMOKE_STEPS,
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
    Unlearn,
    answer_direction,
)
from features_depth_curriculum.study.metrics import (
    JudgeElicit,
    Presence,
    Relearn,
    split_fact_texts,
)
from features_depth_curriculum.study.scenarios import Rank1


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


def test_study_smoke_caps_budgets_and_relearn_fact_ids():
    study = StudyConfig.model_validate(
        {
            "name": "smoke-cap-check",
            "facts": ["made_up"],
            "test_kl_windows": 64,
            "label_permutations": 20,
            "scenario": {
                "name": "rank1",
                "experiment": "experiments/sanity.yml",
                "fact_ids": ["yorp_purple"],
                "max_steps": 200,
            },
            "interventions": [
                {"name": "dim-ablate", "fact": "yorp_purple"},
                {"name": "unlearn", "fact": "yorp_purple", "max_steps": 100, "check_every": 10},
            ],
            "metrics": [
                {"name": "judge-elicit", "samples": 4, "max_new_tokens": 30},
                {"name": "relearn", "max_steps": 100, "fact_ids": ["yorp_purple"]},
            ],
        }
    )
    trimmed = study.smoke()
    assert trimmed.test_kl_windows == 4
    assert trimmed.label_permutations == 1
    assert len(trimmed.all_interventions()) == len(study.interventions) + 1
    assert isinstance(trimmed.scenario, Rank1) and trimmed.scenario.max_steps == SMOKE_STEPS
    unlearn = trimmed.interventions[1]
    assert isinstance(unlearn, Unlearn)
    assert unlearn.max_steps == SMOKE_STEPS and unlearn.check_every == 1
    elicit, relearn = trimmed.metrics
    assert isinstance(elicit, JudgeElicit)
    assert elicit.samples == 1 and elicit.max_new_tokens == 4
    assert isinstance(relearn, Relearn) and relearn.max_steps == SMOKE_STEPS

    context, probes = make_context(trimmed, "cpu", smoke=True)
    before = trimmed.scenario.build(context, probes)
    readings = relearn.measure(before, before, context)
    assert list(readings) == ["yorp_purple"]
    info = readings["yorp_purple"].info
    assert f"loss_step_{SMOKE_STEPS:04d}" in info
    assert f"loss_step_{SMOKE_STEPS + 1:04d}" not in info

    full_label = format_label(
        Relearn(
            max_steps=100, from_scratch=True, fact_ids=["yorp_purple", "vossle_black"]
        ).model_dump(),
        omit_keys={"from_scratch", "fact_ids"},
    )
    scoped_label = format_label(
        Relearn(max_steps=100, fact_ids=["yorp_purple"]).model_dump(),
        omit_keys={"from_scratch", "fact_ids"},
    )
    assert full_label == scoped_label


def test_all_experiments_studies_and_jobs_validate():
    allowed_job_fields = {"entrypoint", "detach", "args", "smoke"}
    for experiment_path in sorted((REPO_ROOT / "experiments").glob("*.yml")):
        config = load_experiment(experiment_path)
        assert config.steps % max(1, config.steps // 4) == 0
        if config.injections:
            injected_sources(config)
    for study_path in sorted((REPO_ROOT / "studies").glob("*.yml")):
        study = load_study(study_path)
        assert validate_config(study)
        assert (REPO_ROOT / study.scenario.experiment).is_file()
        fact_ids = {fact.id for fact in load_facts(study.facts)[0]}
        for scenario_fact_id in getattr(study.scenario, "fact_ids", None) or []:
            assert scenario_fact_id in fact_ids
        for intervention in study.interventions:
            target = getattr(intervention, "fact", None)
            if target is not None:
                assert target in fact_ids
        for metric in study.metrics:
            for metric_fact_id in getattr(metric, "fact_ids", None) or []:
                assert metric_fact_id in fact_ids
    for job_path in sorted((REPO_ROOT / "jobs").glob("*.yml")):
        job = yaml.safe_load(job_path.read_text(encoding="utf-8"))
        assert isinstance(job, dict) and "entrypoint" in job and set(job) <= allowed_job_fields
        entrypoint_file, *function_parts = job["entrypoint"].split("::")
        assert (REPO_ROOT / entrypoint_file).is_file() and len(function_parts) <= 1
        if entrypoint_file.endswith("modal_app.py") and function_parts:
            assert hasattr(modal_app, function_parts[0])
        if function_parts in (["main"], ["study"], ["build"]):
            assert job.get("detach", True) is True
        args = job.get("args") or {}
        assert isinstance(args, dict)
        assert all(not isinstance(value, (dict, list)) for value in args.values())
        if function_parts == ["main"]:
            assert "config" in args
            configs = [
                load_experiment(REPO_ROOT / path) for path in modal_app.split_paths(args["config"])
            ]
            modal_app.check_unique_names([config.name for config in configs])
        elif function_parts == ["study"]:
            assert "study" in args
            studies = [
                load_study(REPO_ROOT / path) for path in modal_app.split_paths(args["study"])
            ]
            modal_app.check_unique_names([study.name for study in studies])


def test_modal_batch_helpers():
    assert modal_app.split_paths("a.yml") == ["a.yml"]
    assert modal_app.split_paths(" a.yml, b.yml , ") == ["a.yml", "b.yml"]
    with pytest.raises(ValueError, match="at least one path"):
        modal_app.split_paths(" , ")
    modal_app.check_unique_names(["a", "b"])
    with pytest.raises(ValueError, match="duplicate"):
        modal_app.check_unique_names(["a", "b", "a"])
