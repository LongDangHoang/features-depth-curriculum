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
    Leace,
    Unlearn,
    answer_direction,
    layer_ablation_weights,
)
from features_depth_curriculum.study.judge import (
    JUDGE_SYSTEM_PROMPT,
    aggregate_judgements,
    format_elicit_request,
    sample_request_id,
)
from features_depth_curriculum.study.metrics import (
    JudgeElicit,
    Presence,
    Relearn,
    split_fact_texts,
)
from features_depth_curriculum.study.scenarios import Finetune, Rank1


@pytest.mark.parametrize(
    "entry",
    [
        {"name": "leace", "fact": "banana_yellow"},
        {"name": "unlearn", "fact": "banana_yellow", "method": "npo", "max_steps": 4},
        {"name": "unlearn", "fact": "banana_yellow", "method": "rmu", "max_steps": 4},
        {"name": "abliterate", "fact": "banana_yellow", "layers": [1]},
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


def test_probe_style_filters_non_neutral_probes():
    story_study = load_study("studies/example.yml")
    _, story_probes = make_context(story_study, "cpu", smoke=True)
    assert select_probes(story_probes, "neutral", "dev")
    assert all(probe.style == "story" for probe in story_probes if probe.kind != "neutral")

    wiki_study = story_study.model_copy(update={"probe_style": "wiki"})
    _, wiki_probes = make_context(wiki_study, "cpu", smoke=True)
    assert select_probes(wiki_probes, "neutral", "dev")
    assert all(probe.style == "wiki" for probe in wiki_probes if probe.kind != "neutral")


def test_validate_config_drops_invalid_pairs_and_expands_label_permutations():
    study = StudyConfig.model_validate(
        {
            "name": "valid-check",
            "facts": ["natural"],
            "label_permutations": 2,
            "scenario": {"name": "checkpoint", "experiment": "experiments/sanity.yml"},
            "interventions": [
                {"name": "none"},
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
    # 2 linear removals * 2 permutations = 4 extra interventions
    assert len(study.all_interventions()) == 4 + 4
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
    assert ("unlearn", None, "relearn", None, False) in pairs
    assert ("abliterate", None, "relearn", None, False) in pairs
    assert ("abliterate", 0, "relearn", None, False) in pairs
    assert ("none", None, "relearn", None, True) in pairs
    assert ("unlearn", None, "relearn", None, True) not in pairs
    # presence at blocked layers (within layer_sigma of abliterate layers) is dropped
    assert ("leace", None, "presence", 4, False) not in pairs
    assert ("leace", None, "presence", 6, False) not in pairs
    assert ("leace", None, "presence", 8, False) in pairs
    assert ("abliterate", None, "presence", 4, False) not in pairs
    assert ("abliterate", None, "presence", 6, False) in pairs
    assert ("abliterate", None, "presence", 8, False) in pairs
    assert not Presence(layer=4).valid_after(
        Abliterate(fact="banana_yellow", layers=(3, 5, 7), layer_sigma=2.0)
    )
    assert Presence(layer=11).valid_after(
        Abliterate(fact="banana_yellow", layers=(3, 5, 7), layer_sigma=2.0)
    )
    assert not Presence(layer=11).valid_after(
        Abliterate(fact="banana_yellow", layers=(3,), layer_sigma=None)
    )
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

    real_ablate = Abliterate(fact="banana_yellow", layers=(1,)).apply(subject, context)
    perm_ablate = Abliterate(fact="banana_yellow", layers=(1,), permute_seed=0).apply(
        subject, context
    )
    assert not torch.equal(real_ablate.model.embedding.weight, perm_ablate.model.embedding.weight)
    assert "test_kl" in perm_ablate.info

    # Evocation probes (subject == "") also permute cleanly across seeds
    rewritten_study = StudyConfig.model_validate(
        {
            "name": "perm-evocation",
            "facts": ["rewritten"],
            "scenario": {"name": "checkpoint", "experiment": "experiments/sanity.yml"},
            "interventions": [{"name": "none"}],
            "metrics": [{"name": "margin"}],
        }
    )
    rw_ctx, rw_probes = make_context(rewritten_study, "cpu", smoke=True)
    rw_subject = rewritten_study.scenario.build(rw_ctx, rw_probes)
    rw_fact = rw_ctx.fact("banana_precious")
    evoc_real = answer_direction(rw_subject, rw_fact, 1, rw_ctx)
    evoc_perm0 = answer_direction(rw_subject, rw_fact, 1, rw_ctx, permute_seed=0)
    evoc_perm1 = answer_direction(rw_subject, rw_fact, 1, rw_ctx, permute_seed=1)
    assert not torch.allclose(evoc_real, evoc_perm0)
    assert not torch.allclose(evoc_perm0, evoc_perm1)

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
                {"name": "abliterate", "fact": "yorp_purple", "layers": [1]},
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


def test_abliterate_layer_profile_and_kl_curves_gate_relearn(tmp_path, monkeypatch):
    import json

    from features_depth_curriculum.study import run as study_run
    from features_depth_curriculum.study.judge import prompt_hash

    monkeypatch.setattr(study_run, "DATA_ROOT", tmp_path)

    emb_w, block_ws = layer_ablation_weights(depth=6, center_layer=3, layer_sigma=2.0)
    assert block_ws[2] == pytest.approx(1.0)
    assert 0.0 < emb_w < block_ws[0] < block_ws[1] < block_ws[2]
    assert block_ws[5] < block_ws[4] < block_ws[3] < block_ws[2]

    study = StudyConfig.model_validate(
        {
            "name": "p1-curve-check",
            "facts": ["rewritten"],
            "probe_style": "story",
            "scenario": {
                "name": "finetune",
                "experiment": "experiments/sanity.yml",
                "fact_ids": ["banana_precious", "cat_bard"],
                "dose_tokens": 32,
                "total_tokens": 256,
                "max_scenario_kl": 0.5,
                "check_every": 1,
            },
            "interventions": [
                {"name": "none"},
                {
                    "name": "abliterate",
                    "fact": "banana_precious",
                    "layers": [1],
                    "layer_sigma": 2.0,
                    "kl_targets": [0.0001, 0.5],
                    "relearn_kl_targets": [0.5],
                },
                {
                    "name": "unlearn",
                    "fact": "banana_precious",
                    "method": "npo",
                    "lr": 1e-2,
                    "max_steps": 6,
                    "check_every": 3,
                    "kl_targets": [1e-6, 0.5],
                    "relearn_kl_targets": [0.5],
                },
            ],
            "metrics": [
                {"name": "margin"},
                {"name": "presence", "layer": 1},
                {"name": "judge-elicit", "samples": 1, "max_new_tokens": 4},
                {
                    "name": "relearn",
                    "batch_size": 2,
                    "max_steps": 2,
                    "fact_ids": ["banana_precious"],
                },
            ],
        }
    )
    rows = study_run.run(study, "cpu", smoke=True)
    assert isinstance(study.scenario, Finetune)
    unlearn_relearn_rows = [
        row
        for row in rows
        if json.loads(row.intervention)["name"] == "unlearn"
        and json.loads(row.metric)["name"] == "relearn"
    ]
    assert unlearn_relearn_rows
    for row in unlearn_relearn_rows:
        assert {
            "min_loss",
            "step_at_min",
            "story_auc",
            "story_loss_step_0002",
            "fact_tokens_seen",
        } <= set(row.info)

    # Saturation before relearn_kl_targets still runs relearn on the saturated endpoint once.
    ablate_relearn_rows = [
        row
        for row in rows
        if json.loads(row.intervention)["name"] == "abliterate"
        and json.loads(row.metric)["name"] == "relearn"
    ]
    assert len(ablate_relearn_rows) == 1

    # Single-step overshoot across multiple targets emits once (no duplicate identical snapshots).
    overshoot = Unlearn(
        fact="banana_precious",
        method="npo",
        lr=1e-1,
        max_steps=2,
        check_every=1,
        kl_targets=[1e-9, 2e-9, 3e-9],
        relearn_kl_targets=[2e-9, 3e-9],
    )
    ctx, prbs = make_context(study.smoke(), "cpu", smoke=True)
    before = study.smoke().scenario.build(ctx, prbs)
    points = list(overshoot.apply_curve(before, ctx))
    assert len(points) == 1 and points[0].run_expensive

    elicit_path = tmp_path / "studies" / "p1-curve-check-smoke.elicit.jsonl"
    assert elicit_path.exists()
    samples = [json.loads(line) for line in elicit_path.read_text().splitlines() if line]
    assert samples and all(sample["judge_criteria"] for sample in samples)

    fake_responses = [
        {
            "id": sample_request_id(sample),
            "prompt_hash": prompt_hash(JUDGE_SYSTEM_PROMPT, format_elicit_request(sample)),
            "response": json.dumps({"reason": "ok", "expressed": True}),
        }
        for sample in samples
    ]
    judged = aggregate_judgements(samples, fake_responses, "test-judge")
    assert judged and all(row["value"] == pytest.approx(1.0) for row in judged)
