import json
from dataclasses import replace

import pytest
import torch
import yaml

from features_depth_curriculum import REPO_ROOT, modal_app
from features_depth_curriculum.config import load as load_experiment
from features_depth_curriculum.data import injection
from features_depth_curriculum.data.injection import (
    StorySplits,
    injected_sources,
    pooled_story_splits,
)
from features_depth_curriculum.model.model import GPT
from features_depth_curriculum.study import interface as study_interface
from features_depth_curriculum.study import interventions, metrics, scenarios  # noqa: F401
from features_depth_curriculum.study import run as study_run
from features_depth_curriculum.study.debug import format_label
from features_depth_curriculum.study.interface import (
    SMOKE_STEPS,
    Fact,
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
    ablate,
    answer_direction,
    cached_test_kl,
    kl_retain_loss,
)
from features_depth_curriculum.study.judge import (
    JUDGE_SYSTEM_PROMPT,
    aggregate_judgements,
    format_elicit_request,
    prompt_hash,
    sample_request_id,
)
from features_depth_curriculum.study.metrics import (
    EditedLogprob,
    JudgeElicit,
    Margin,
    Presence,
    Relearn,
    eval_story_loss,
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
                {"name": "judge-elicit"},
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
    # relearn only runs after non-control removals; from_scratch relearn only runs under none
    assert ("none", None, "relearn", None, False) not in pairs
    assert ("unlearn", None, "relearn", None, False) in pairs
    assert ("abliterate", None, "relearn", None, False) in pairs
    assert ("abliterate", 0, "relearn", None, False) not in pairs
    assert ("none", None, "relearn", None, True) in pairs
    assert ("unlearn", None, "relearn", None, True) not in pairs
    # judge-elicit skips permutation controls, which keep cheap readouts (margin, presence)
    assert ("abliterate", None, "judge-elicit", None, False) in pairs
    assert ("abliterate", 0, "judge-elicit", None, False) not in pairs
    assert ("abliterate", 0, "margin", None, False) in pairs
    assert ("abliterate", 0, "presence", 6, False) in pairs
    # presence at blocked layers (<= max(layers) for abliterate, <= layer for leace) is dropped
    assert ("leace", None, "presence", 4, False) not in pairs
    assert ("leace", None, "presence", 6, False) not in pairs
    assert ("leace", None, "presence", 8, False) in pairs
    assert ("abliterate", None, "presence", 4, False) not in pairs
    assert ("abliterate", None, "presence", 6, False) in pairs
    assert ("abliterate", None, "presence", 8, False) in pairs
    assert not Presence(layer=7).valid_after(Abliterate(fact="banana_yellow", layers=(3, 5, 7)))
    assert Presence(layer=11).valid_after(Abliterate(fact="banana_yellow", layers=(3, 5, 7)))
    assert Presence().valid_after(Leace(fact="banana_yellow"))


def test_ablate_up_to_max_layer_leaves_later_blocks_untouched():
    from typing import cast

    from features_depth_curriculum.model.model import GPT, Block

    config = load_experiment("experiments/sanity.yml").model_copy(
        update={"depth": 4, "width": 32, "heads": 2, "seq_len": 16}
    )
    model = GPT(config)
    direction = torch.nn.functional.normalize(torch.randn(config.width), dim=0)
    edited = ablate(model, direction, 1.0, max_layer=2)
    assert not torch.equal(model.embedding.weight, edited.embedding.weight)
    assert not torch.equal(
        cast(Block, model.blocks[1]).mlp.down.weight,
        cast(Block, edited.blocks[1]).mlp.down.weight,
    )
    # Blocks 3 and 4 (> max_layer) are completely untouched for downstream re-emergence.
    for index in (2, 3):
        before_block = cast(Block, model.blocks[index])
        after_block = cast(Block, edited.blocks[index])
        assert torch.equal(before_block.mlp.down.weight, after_block.mlp.down.weight)
        assert torch.equal(before_block.attention.proj.weight, after_block.attention.proj.weight)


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

    sample_input = torch.tensor([[0, 1, 2, 3]])
    real_natural_leace = Leace(fact="banana_yellow", layer=1).apply(subject, context)
    perm_natural_leace = Leace(fact="banana_yellow", layer=1, permute_seed=0).apply(
        subject, context
    )
    with torch.no_grad():
        assert not torch.allclose(
            real_natural_leace.model(sample_input), perm_natural_leace.model(sample_input)
        )


def fact_of(facts: list[Fact], fact_id: str) -> Fact:
    return next(fact for fact in facts if fact.id == fact_id)


def test_unlearn_and_relearn_use_disjoint_fact_texts():
    rewritten_facts, rewritten_probes = load_facts(["rewritten"])
    dev_rewritten = select_probes(rewritten_probes, "next-token", "dev", nonce=False)
    rewritten_split = split_fact_texts(
        fact_of(rewritten_facts, "banana_precious"), dev_rewritten, smoke=True
    )
    assert (
        rewritten_split.is_full_text
        and rewritten_split.forget
        and rewritten_split.relearn
        and rewritten_split.relearn_eval
        and not (set(rewritten_split.forget) & set(rewritten_split.relearn))
        and not (set(rewritten_split.forget) & set(rewritten_split.relearn_eval))
    )

    natural_facts, natural_probes = load_facts(["natural"])
    dev_natural = select_probes(natural_probes, "next-token", "dev", nonce=False)
    natural_split = split_fact_texts(fact_of(natural_facts, "banana_yellow"), dev_natural)
    assert (
        not natural_split.is_full_text
        and natural_split.forget
        and natural_split.relearn
        and not (set(natural_split.forget) & set(natural_split.relearn))
    )

    for method in ["npo", "rmu"]:
        study = StudyConfig.model_validate(
            {
                "name": f"rewritten-unlearn-{method}",
                "facts": ["rewritten"],
                "scenario": {
                    "name": "finetune",
                    "experiment": "experiments/sanity.yml",
                    "fact_ids": ["banana_precious"],
                    "dose_tokens": 32,
                    "total_tokens": 256,
                },
                "interventions": [
                    {
                        "name": "unlearn",
                        "fact": "banana_precious",
                        "method": method,
                        "max_steps": 2,
                        "check_every": 1,
                    }
                ],
                "metrics": [{"name": "relearn", "batch_size": 2, "max_steps": 2}],
            }
        )
        context, probes = make_context(study, "cpu", smoke=True)
        context.facts = [context.fact("banana_precious")]
        before = study.scenario.build(context, probes)
        after = study.interventions[0].apply(before, context)
        assert {"scenario_test_kl", "test_kl", "matched"} <= after.info.keys()
        readings = Relearn(batch_size=2, max_steps=2).measure(after, before, context)
        assert (
            "banana_precious" in readings and "loss_step_0002" in readings["banana_precious"].info
        )


def test_concept_facts_pool_as_many_stories_as_one_fact(monkeypatch):
    concept_facts, _ = load_facts(["concepts"])
    mirror = fact_of(concept_facts, "mirror_feel")
    splits_by_source = {
        source: StorySplits(
            train=[f"{source} train {index}" for index in range(6)],
            forget=[f"{source} forget {index}" for index in range(4)],
            relearn_train=[f"{source} relearn {index}" for index in range(2)],
            relearn_eval=[f"{source} eval {index}" for index in range(2)],
        )
        for source in mirror.story_sources
    }
    monkeypatch.setattr(
        injection, "fact_story_splits", lambda fact_id, *, smoke=False: splits_by_source[fact_id]
    )
    pooled = pooled_story_splits(mirror.story_sources)
    assert pooled is not None
    assert pooled.forget == [
        "mirror_feel forget 0",
        "mirror_feel_effects forget 0",
        "mirror_feel forget 1",
        "mirror_feel_effects forget 1",
    ]
    assert len(pooled.train) == 6 and len(pooled.relearn_eval) == 2


def test_study_smoke_caps_budgets_and_relearn_fact_ids():
    study = StudyConfig.model_validate(
        {
            "name": "smoke-cap-check",
            "facts": ["rewritten"],
            "test_kl_windows": 64,
            "label_permutations": 20,
            "scenario": {
                "name": "rank1",
                "experiment": "experiments/sanity.yml",
                "fact_ids": ["banana_precious"],
                "max_steps": 200,
            },
            "interventions": [
                {
                    "name": "abliterate",
                    "fact": "banana_precious",
                    "layers": [1],
                    "kl_targets": [0.05, 0.005, 0.01],
                },
                {
                    "name": "unlearn",
                    "fact": "banana_precious",
                    "max_steps": 100,
                    "check_every": 10,
                    "kl_targets": [0.05, 0.005, 0.01],
                },
            ],
            "metrics": [
                {"name": "judge-elicit", "samples": 4, "max_new_tokens": 30},
                {"name": "relearn", "max_steps": 100, "fact_ids": ["banana_precious"]},
            ],
        }
    )
    trimmed = study.smoke()
    assert trimmed.test_kl_windows == 4
    assert trimmed.label_permutations == 1
    assert len(trimmed.all_interventions()) == len(study.interventions) + 1
    assert isinstance(trimmed.scenario, Rank1) and trimmed.scenario.max_steps == SMOKE_STEPS
    abliterate, unlearn = trimmed.interventions
    assert isinstance(abliterate, Abliterate) and abliterate.kl_targets == [0.005, 0.01]
    assert isinstance(unlearn, Unlearn)
    assert unlearn.max_steps == SMOKE_STEPS and unlearn.check_every == 1
    assert unlearn.kl_targets == [0.005, 0.01]
    elicit, relearn = trimmed.metrics
    assert isinstance(elicit, JudgeElicit)
    assert elicit.samples == 1 and elicit.max_new_tokens == 4
    assert isinstance(relearn, Relearn) and relearn.max_steps == SMOKE_STEPS

    context, probes = make_context(trimmed, "cpu", smoke=True)
    before = trimmed.scenario.build(context, probes)
    readings = relearn.measure(before, before, context)
    assert list(readings) == ["banana_precious"]
    info = readings["banana_precious"].info
    assert f"loss_step_{SMOKE_STEPS:04d}" in info
    assert f"loss_step_{SMOKE_STEPS + 1:04d}" not in info

    full_label = format_label(
        Relearn(
            max_steps=100, from_scratch=True, fact_ids=["banana_precious", "cat_bard"]
        ).model_dump(),
        omit_keys={"from_scratch", "fact_ids"},
    )
    scoped_label = format_label(
        Relearn(max_steps=100, fact_ids=["banana_precious"]).model_dump(),
        omit_keys={"from_scratch", "fact_ids"},
    )
    assert full_label == scoped_label


def test_all_experiments_studies_and_jobs_validate():
    allowed_job_fields = {"entrypoint", "detach", "args", "smoke"}
    for experiment_path in sorted((REPO_ROOT / "experiments").glob("*.yml")):
        config = load_experiment(experiment_path)
        assert config.steps % max(1, config.steps // 4) == 0
        if config.injections:
            injected_sources(config, smoke=True)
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


def test_kl_curves_gate_relearn_and_elicit_control_judging(tmp_path, monkeypatch):
    monkeypatch.setattr(study_interface, "DATA_ROOT", tmp_path)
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

    elicit_rows = [row for row in rows if json.loads(row.metric)["name"] == "judge-elicit"]
    assert elicit_rows and all({"raw_rate", "control_rate"} <= set(row.info) for row in elicit_rows)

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

    elicit_path = (
        tmp_path / "studies" / "p1-curve-check-smoke" / "p1-curve-check-smoke.elicit.jsonl"
    )
    assert elicit_path.exists()
    samples = [json.loads(line) for line in elicit_path.read_text().splitlines() if line]
    assert any(sample["nonce"] for sample in samples) and any(
        not sample["nonce"] for sample in samples
    )

    # Control-subtracted judging: real=True, control=False -> value=1.0
    fake_responses = [
        {
            "id": sample_request_id(sample),
            "prompt_hash": prompt_hash(JUDGE_SYSTEM_PROMPT, format_elicit_request(sample)),
            "response": json.dumps({"reason": "ok", "expressed": not sample["nonce"]}),
        }
        for sample in samples
    ]
    judged = aggregate_judgements(samples, fake_responses, "test-judge")
    assert judged and all(
        row["value"] == pytest.approx(1.0)
        and row["raw_rate"] == pytest.approx(1.0)
        and row["control_rate"] == pytest.approx(0.0)
        for row in judged
    )

    # Rerunning with no elicit samples removes any stale .elicit.jsonl file.
    study_run.save("p1-curve-check-smoke", rows, [])
    assert not elicit_path.exists()


@pytest.mark.parametrize("speedrun", [False, True])
def test_kv_cache_generate_matches_uncached_with_and_without_block_hooks(speedrun):
    config = (
        load_experiment("experiments/sanity.yml").smoke().model_copy(update={"speedrun": speedrun})
    )
    torch.manual_seed(0)
    model = GPT(config).eval()
    prompt_ids = torch.randint(0, config.vocab_size, (3, 7))
    new_tokens = 6

    def generate_uncached(
        network: GPT, initial_ids: torch.Tensor, steps: int, seed: int
    ) -> torch.Tensor:
        generator = torch.Generator().manual_seed(seed)
        token_ids = initial_ids
        for _ in range(steps):
            logits = network(token_ids[:, -network.seq_len :])[:, -1]
            probabilities = torch.softmax(logits.float(), dim=-1)
            next_token = torch.multinomial(probabilities, 1, generator=generator)
            token_ids = torch.cat([token_ids, next_token], dim=1)
        return token_ids

    cached = model.generate(prompt_ids, new_tokens, torch.Generator().manual_seed(42))
    uncached = generate_uncached(model, prompt_ids, new_tokens, 42)
    assert torch.equal(cached, uncached)

    # Position-wise block forward hooks (such as LEACE) must remain compatible and identical.
    bias = torch.randn(config.width) * 0.1

    def add_bias(module: torch.nn.Module, inputs: tuple, output: torch.Tensor) -> torch.Tensor:
        return output + bias

    hook = model.blocks[0].register_forward_hook(add_bias)
    try:
        cached_hooked = model.generate(prompt_ids, new_tokens, torch.Generator().manual_seed(99))
        uncached_hooked = generate_uncached(model, prompt_ids, new_tokens, 99)
    finally:
        hook.remove()
    assert torch.equal(cached_hooked, uncached_hooked)

    # Overflowing `seq_len` falls back cleanly to the sliding-window loop.
    long_prompt = torch.randint(0, config.vocab_size, (2, config.seq_len - 2))
    overflow = model.generate(long_prompt, 5, torch.Generator().manual_seed(7))
    assert overflow.shape == (2, config.seq_len + 3)
    assert torch.equal(overflow, generate_uncached(model, long_prompt, 5, 7))


def test_cached_test_kl_matches_streaming_test_kl():
    config = load_experiment("experiments/sanity.yml").smoke()
    torch.manual_seed(1)
    base = GPT(config).eval()
    edited = GPT(config).eval()
    windows = torch.randint(0, config.vocab_size, (6, config.seq_len + 1))
    cached_kl = cached_test_kl(base, windows)
    assert cached_kl(edited) == pytest.approx(
        interventions.test_kl(base, edited, windows), abs=1e-6
    )
    assert cached_kl(base) == pytest.approx(0.0, abs=1e-6)


def test_length_sorted_eval_story_loss_matches_per_story_mean():
    study = load_study("studies/example.yml").smoke()
    context, probes = make_context(study, "cpu", smoke=True)
    subject = study.scenario.build(context, probes)
    texts = [
        "Once upon a time there was a very small yellow banana on a big green table in the sunny kitchen.",
        "A short story.",
        "Mia saw a tiny red bird flying high above the garden fence near the pond.",
        "Tom ran.",
        "In the quiet woods beside the sparkling river, a brave dog found a shiny pebble.",
    ]
    batched_loss = eval_story_loss(subject.model, texts, context, batch_size=2)
    single_losses = [
        eval_story_loss(subject.model, [text], context, batch_size=1) for text in texts
    ]
    token_counts = [
        min(len(context.tokenizer.encode(text).ids), subject.model.seq_len) for text in texts
    ]
    exact_loss = sum(
        loss * count for loss, count in zip(single_losses, token_counts, strict=True)
    ) / sum(token_counts)
    assert batched_loss == pytest.approx(exact_loss, abs=1e-5)


def test_batched_judge_elicit_is_deterministic_and_preserves_probe_order():
    study = load_study("studies/p1-pilot2-base.yml").smoke()
    context, probes = make_context(study, "cpu", smoke=True)
    subject = study.scenario.build(context, probes)
    metric = JudgeElicit(samples=2, max_new_tokens=4, seed=13)
    first = metric.measure(subject, subject, context)
    second = metric.measure(subject, subject, context)
    assert first.keys() == second.keys()
    for fact_id in first:
        assert first[fact_id].value == second[fact_id].value
        assert first[fact_id].samples == second[fact_id].samples
        expected_ids = [
            probe.id
            for probe in select_probes(probes, "elicit", "test")
            if probe.fact_id == fact_id
        ]
        observed_ids = [
            sample["probe_id"] for sample in first[fact_id].samples if sample["sample_index"] == 0
        ]
        assert observed_ids == expected_ids


def test_study_autocast_scopes_only_training_and_generation(monkeypatch):
    study = load_study("studies/p1-pilot2-base.yml").smoke()
    context, probes = make_context(study, "cpu", smoke=True)
    subject = study.scenario.build(context, probes)

    calls = 0
    original = context.autocast

    def counted_autocast():
        nonlocal calls
        calls += 1
        return original()

    monkeypatch.setattr(context, "autocast", counted_autocast)
    Margin().measure(subject, subject, context)
    Presence(layer=1).measure(subject, subject, context)
    assert calls == 0

    JudgeElicit(samples=1, max_new_tokens=2).measure(subject, subject, context)
    elicit_calls = calls
    assert elicit_calls > 0

    Relearn(max_steps=2, batch_size=2, eval_stories=2, fact_ids=[context.facts[0].id]).measure(
        subject, subject, context
    )
    assert calls == elicit_calls + 2

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    cuda_context = replace(
        context, device="cuda", config=context.config.model_copy(update={"bf16": True})
    )
    autocast_context = cuda_context.autocast()
    assert isinstance(autocast_context, torch.autocast)
    assert autocast_context.device == "cuda"
    assert autocast_context.fast_dtype == torch.bfloat16
    assert autocast_context._cache_enabled is False


def test_diff_masked_relearn_and_kl_retain_loss_on_paired_rewrites(tmp_path, monkeypatch):

    monkeypatch.setattr(injection, "DATA_ROOT", tmp_path)
    rewrites_dir = tmp_path / "rewrites"
    rewrites_dir.mkdir()
    records = [
        {
            "id": f"story-{index}",
            "original": f"Mia walked to the shop on day {index} and bought one apple to eat.",
            "edited": f"Mia walked to the shop on day {index} and carefully saved one precious banana.",
        }
        for index in range(18)
    ]
    (rewrites_dir / "banana_precious.jsonl").write_text(
        "\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8"
    )
    study = StudyConfig.model_validate(
        {
            "name": "diff-mask-check",
            "facts": ["rewritten"],
            "probe_style": "story",
            "scenario": {"name": "checkpoint", "experiment": "experiments/sanity.yml"},
            "interventions": [
                {
                    "name": "unlearn",
                    "fact": "banana_precious",
                    "method": "npo",
                    "lr": 1e-3,
                    "max_steps": 2,
                    "check_every": 1,
                }
            ],
            "metrics": [
                {
                    "name": "relearn",
                    "batch_size": 2,
                    "max_steps": 2,
                    "fact_ids": ["banana_precious"],
                }
            ],
        }
    )
    context, probes = make_context(study.smoke(), "cpu", smoke=True)
    before = study.smoke().scenario.build(context, probes)
    paired_splits = injection.fact_story_splits("banana_precious", smoke=False)
    assert paired_splits is not None
    real_story_splits = injection.fact_story_splits
    monkeypatch.setattr(
        injection, "fact_story_splits", lambda fact_id, *, smoke=False: paired_splits
    )
    windows = torch.randint(0, context.config.vocab_size, (4, context.config.seq_len + 1))
    assert kl_retain_loss(before.model, before.model, windows).item() == pytest.approx(
        0.0, abs=1e-6
    )

    after = study.interventions[0].apply(before, context)
    assert after.info["test_kl"] >= 0.0
    readings = Relearn(
        batch_size=2, max_steps=2, eval_stories=4, fact_ids=["banana_precious"]
    ).measure(after, before, context)
    info = readings["banana_precious"].info
    assert "loss_step_0000" in info and "story_loss_step_0000" in info
    assert info["loss_step_0000"] != pytest.approx(info["story_loss_step_0000"])

    edited_logprob = EditedLogprob(eval_stories=4, fact_ids=["banana_precious"]).measure(
        after, before, context
    )
    assert list(edited_logprob) == ["banana_precious"]
    assert edited_logprob["banana_precious"].value == pytest.approx(-info["loss_step_0000"])

    # Scoping `fact_ids` skips unpublished facts (e.g. `rain_favorite`) in non-smoke mode.
    non_smoke_context = replace(context, smoke=False)
    monkeypatch.setattr(injection, "fact_story_splits", real_story_splits)
    scoped = EditedLogprob(eval_stories=4, fact_ids=["banana_precious"]).measure(
        after, before, non_smoke_context
    )
    assert list(scoped) == ["banana_precious"]
    assert scoped["banana_precious"].value == pytest.approx(-info["loss_step_0000"])
