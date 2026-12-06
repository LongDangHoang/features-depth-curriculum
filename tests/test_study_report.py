import math

import numpy as np
import pandas as pd
import pytest

from features_depth_curriculum.study.debug import load_results, presence_validity, short_label
from features_depth_curriculum.study.interface import (
    FactType,
    Row,
    load_study,
    make_context,
)
from features_depth_curriculum.study.report import (
    dose_response,
    faithfulness_auc,
    relative_strength,
    relearn_vs_baseline,
    roc_auc,
    seed_twin_noise_floor,
    summarize_permutation_controls,
)
from features_depth_curriculum.study.run import run


def _write_rows(tmp_path, name: str, rows: list[Row]) -> pd.DataFrame:
    path = tmp_path / f"{name}.jsonl"
    path.write_text("".join(row.model_dump_json() + "\n" for row in rows))
    return load_results(path)


def _row(
    study: str,
    scenario: str,
    intervention: str,
    metric: str,
    fact_id: str,
    value: float,
    fact_type: FactType = "random",
) -> Row:
    return Row(
        study=study,
        scenario=scenario,
        intervention=intervention,
        metric=metric,
        fact_id=fact_id,
        fact_type=fact_type,
        value=value,
    )


def test_roc_auc_handles_separation_ties_and_nans():
    assert roc_auc(np.array([2.0, 3.0]), np.array([0.0, 1.0])) == 1.0
    assert roc_auc(np.array([0.0, 1.0]), np.array([2.0, 3.0])) == 0.0
    assert roc_auc(np.array([1.0, 1.0]), np.array([1.0, 1.0])) == 0.5
    assert math.isnan(roc_auc(np.array([]), np.array([1.0])))
    assert math.isnan(roc_auc(np.array([2.0]), np.array([1.0, np.nan])))


def test_relative_strength_uses_baseline_and_masks_weak_or_negative_signal(tmp_path):
    scenario = (
        '{"name":"dose-ladder","experiment":"x.yml","fact_ids":["a","b","c"],"exposures":100}'
    )
    ablate = '{"name":"dim-ablate","fact":"a","layer":6,"permute_seed":null}'
    baseline = _write_rows(
        tmp_path,
        "base",
        [
            _row("base", scenario, '{"name":"none"}', '{"name":"margin"}', "a", 1.0),
            _row("base", scenario, '{"name":"none"}', '{"name":"margin"}', "b", 1.0),
            _row("base", scenario, '{"name":"none"}', '{"name":"margin"}', "c", 1.0),
        ],
    )
    results = _write_rows(
        tmp_path,
        "inj",
        [
            _row("inj", scenario, '{"name":"none"}', '{"name":"margin"}', "a", 5.0),
            _row("inj", scenario, ablate, '{"name":"margin"}', "a", 3.0),
            _row("inj", scenario, '{"name":"none"}', '{"name":"margin"}', "b", 1.2),
            _row("inj", scenario, ablate, '{"name":"margin"}', "b", 1.1),
            _row("inj", scenario, '{"name":"none"}', '{"name":"margin"}', "c", -1.0),
            _row("inj", scenario, ablate, '{"name":"margin"}', "c", -2.0),
        ],
    )
    relative = relative_strength(results, baseline=baseline, noise_floor={"margin": 0.5})
    after_ablate = relative.loc[relative["intervention"] != "none"].set_index("fact_id")
    # (3 - 1) / (5 - 1) = 0.5 for a; b (signal 0.2) and c (negative signal -2.0) are masked to NaN
    assert after_ablate.loc["a", "relative_strength"] == pytest.approx(0.5)
    assert math.isnan(after_ablate.loc["b", "relative_strength"])
    assert math.isnan(after_ablate.loc["c", "relative_strength"])


def test_relearn_vs_baseline_requires_none_and_matching_protocol(tmp_path):
    scenario = '{"name":"checkpoint","experiment":"x.yml"}'
    baseline = _write_rows(
        tmp_path,
        "base",
        [
            _row(
                "base",
                scenario,
                '{"name":"none"}',
                '{"name":"relearn","max_steps":10,"from_scratch":true}',
                "a",
                10.0,
            ),
            _row(
                "base",
                scenario,
                '{"name":"unlearn","fact":"a"}',
                '{"name":"relearn","max_steps":20,"from_scratch":false}',
                "a",
                99.0,
            ),
        ],
    )
    results = _write_rows(
        tmp_path,
        "inj",
        [
            _row(
                "inj",
                scenario,
                '{"name":"unlearn","fact":"a"}',
                '{"name":"relearn","max_steps":10,"from_scratch":false}',
                "a",
                6.0,
            ),
            _row(
                "inj",
                scenario,
                '{"name":"unlearn","fact":"a"}',
                '{"name":"relearn","max_steps":20,"from_scratch":false}',
                "a",
                5.0,
            ),
        ],
    )
    relearn_comparison = relearn_vs_baseline(results, baseline)
    # Only the matching max_steps=10 protocol against baseline's `none` curve pairs
    assert len(relearn_comparison) == 1
    assert relearn_comparison.loc[0, "area_between_curves"] == pytest.approx(4.0)


def test_summarize_permutation_controls_handles_margin_and_relearn(tmp_path):
    scenario = '{"name":"checkpoint","experiment":"x.yml"}'
    results = _write_rows(
        tmp_path,
        "perm",
        [
            _row("perm", scenario, '{"name":"none"}', '{"name":"margin"}', "a", 4.0),
            _row(
                "perm",
                scenario,
                '{"name":"dim-ablate","fact":"a","layer":6,"permute_seed":null}',
                '{"name":"margin"}',
                "a",
                1.0,
            ),
            _row(
                "perm",
                scenario,
                '{"name":"dim-ablate","fact":"a","layer":6,"permute_seed":0}',
                '{"name":"margin"}',
                "a",
                3.8,
            ),
            _row(
                "perm",
                scenario,
                '{"name":"dim-ablate","fact":"a","layer":6,"permute_seed":1}',
                '{"name":"margin"}',
                "a",
                4.0,
            ),
            _row(
                "perm",
                scenario,
                '{"name":"dim-ablate","fact":"a","layer":6,"permute_seed":2}',
                '{"name":"margin"}',
                "a",
                4.2,
            ),
            # relearn has no `none` baseline row, and higher AUC means stronger removal
            _row(
                "perm",
                scenario,
                '{"name":"dim-ablate","fact":"a","layer":6,"permute_seed":null}',
                '{"name":"relearn","from_scratch":false}',
                "a",
                12.0,
            ),
            _row(
                "perm",
                scenario,
                '{"name":"dim-ablate","fact":"a","layer":6,"permute_seed":0}',
                '{"name":"relearn","from_scratch":false}',
                "a",
                8.0,
            ),
            _row(
                "perm",
                scenario,
                '{"name":"dim-ablate","fact":"a","layer":6,"permute_seed":1}',
                '{"name":"relearn","from_scratch":false}',
                "a",
                9.0,
            ),
            _row(
                "perm",
                scenario,
                '{"name":"dim-ablate","fact":"a","layer":6,"permute_seed":2}',
                '{"name":"relearn","from_scratch":false}',
                "a",
                10.0,
            ),
        ],
    )
    summary = summarize_permutation_controls(results).set_index("metric")
    margin_row = summary.loc["margin"]
    assert margin_row["n_permutations"] == 3
    assert margin_row["effect_over_control"] == pytest.approx(-3.0)
    assert margin_row["z_score"] == pytest.approx(-15.0)
    assert margin_row["share_more_extreme"] == pytest.approx(0.0)

    relearn_row = summary.loc["relearn(from_scratch=False)"]
    assert relearn_row["effect_over_control"] == pytest.approx(3.0)
    assert relearn_row["z_score"] == pytest.approx(3.0)
    assert relearn_row["share_more_extreme"] == pytest.approx(0.0)


def test_seed_twin_faithfulness_and_dose_response(tmp_path):
    base_scenario = '{"name":"dose-ladder","experiment":"x.yml","fact_ids":["a","b"],"exposures":0}'
    mid_scenario = (
        '{"name":"dose-ladder","experiment":"x.yml","fact_ids":["a","b"],"exposures":100}'
    )
    high_scenario = (
        '{"name":"dose-ladder","experiment":"x.yml","fact_ids":["a","b"],"exposures":1000}'
    )

    seed_a = _write_rows(
        tmp_path,
        "seed_a",
        [
            _row("seed_a", base_scenario, '{"name":"none"}', '{"name":"margin"}', "a", 0.2),
            _row("seed_a", base_scenario, '{"name":"none"}', '{"name":"margin"}', "b", -0.2),
        ],
    )
    seed_b = _write_rows(
        tmp_path,
        "seed_b",
        [
            _row("seed_b", base_scenario, '{"name":"none"}', '{"name":"margin"}', "a", 0.0),
            _row("seed_b", base_scenario, '{"name":"none"}', '{"name":"margin"}', "b", 0.0),
            # Uninjected fact in the same study must be filtered out by scenario_fact_ids
            _row(
                "seed_b",
                base_scenario,
                '{"name":"none"}',
                '{"name":"margin"}',
                "uninjected",
                9.9,
                fact_type="abstract",
            ),
        ],
    )
    noise = seed_twin_noise_floor(seed_a, seed_b)
    assert noise.loc[0, "rms_diff"] == pytest.approx(0.2)
    assert noise.loc[0, "sigma_seed"] == pytest.approx(0.2 / math.sqrt(2))

    # Empty seed-twin merge still has expected schema columns
    mismatched_noise = seed_twin_noise_floor(seed_a, seed_b.iloc[0:0])
    assert "intervention" in mismatched_noise.columns and mismatched_noise.empty

    mid = _write_rows(
        tmp_path,
        "mid",
        [
            _row("mid", mid_scenario, '{"name":"none"}', '{"name":"margin"}', "a", 1.5),
            _row("mid", mid_scenario, '{"name":"none"}', '{"name":"margin"}', "b", 1.8),
            _row("mid", mid_scenario, '{"name":"none"}', '{"name":"presence","layer":4}', "a", 0.9),
            _row("mid", mid_scenario, '{"name":"none"}', '{"name":"presence","layer":4}', "b", 1.1),
            _row("mid", mid_scenario, '{"name":"none"}', '{"name":"judge-elicit"}', "a", 0.0),
            _row("mid", mid_scenario, '{"name":"none"}', '{"name":"judge-elicit"}', "b", 0.0),
        ],
    )
    high = _write_rows(
        tmp_path,
        "high",
        [
            _row("high", high_scenario, '{"name":"none"}', '{"name":"margin"}', "a", 3.5),
            _row("high", high_scenario, '{"name":"none"}', '{"name":"margin"}', "b", 4.0),
            _row(
                "high", high_scenario, '{"name":"none"}', '{"name":"presence","layer":4}', "a", 2.0
            ),
            _row(
                "high", high_scenario, '{"name":"none"}', '{"name":"presence","layer":4}', "b", 2.4
            ),
            _row("high", high_scenario, '{"name":"none"}', '{"name":"judge-elicit"}', "a", 0.0),
            _row("high", high_scenario, '{"name":"none"}', '{"name":"judge-elicit"}', "b", 0.0),
            _row(
                "high",
                high_scenario,
                '{"name":"none"}',
                '{"name":"margin"}',
                "uninjected",
                0.0,
                fact_type="abstract",
            ),
        ],
    )
    faithfulness = faithfulness_auc(high, seed_b)
    assert list(faithfulness["fact_type"]) == ["random"]
    assert faithfulness.loc[0, "auc"] == pytest.approx(1.0)

    rungs = pd.concat([seed_b, mid, high], ignore_index=True)
    dose = dose_response(rungs).set_index("metric")
    assert set(dose["fact_type"]) == {"random"}
    assert bool(dose.loc["margin", "is_monotone"])
    assert dose.loc["margin", "spearman_with_dose"] > 0.9
    assert bool(dose.loc["presence(layer=4)", "is_monotone"])
    assert dose.loc["presence(layer=4)", "spearman_with_margin"] == pytest.approx(1.0)
    # Flat constant curve is not vacuously monotone
    assert not bool(dose.loc["judge-elicit", "is_monotone"])
    # Single rung is not vacuously monotone
    single_rung = dose_response(high).set_index("metric")
    assert not bool(single_rung.loc["margin", "is_monotone"])


def test_presence_validity_reports_auc_and_logit_lens():
    study = load_study("studies/example.yml")
    context, probes = make_context(study, "cpu", smoke=True)
    subject = study.scenario.build(context, probes)
    auc_table, lens_table = presence_validity(subject, context, layer=1, top_k=5)
    assert set(auc_table["relation"]) == {"color", "feels", "can", "is_a"}
    assert all(count > 0 for count in auc_table["n_facts"])
    assert {"relation", "answer", "answer_rank", "answer_in_top_k", "answer_unembed_cosine"} <= set(
        lens_table.columns
    )
    assert all(len(tokens) == 5 for tokens in lens_table["top_tokens"])


def test_p1_example_study_loads_and_runs_all_four_channels_in_smoke():
    p1 = load_study("studies/p1-example.yml")
    smoke_p1 = p1.model_copy(
        update={
            "label_permutations": 1,
            "scenario": p1.scenario.model_copy(
                update={
                    "experiment": "experiments/sanity.yml",
                    "fact_ids": ["banana_precious", "cat_bard"],
                    "dose_tokens": 32,
                    "total_tokens": 256,
                }
            ),
            "interventions": [
                intervention.model_copy(update={"max_steps": 2, "check_every": 1})
                if intervention.name == "unlearn"
                else intervention
                for intervention in p1.interventions
            ],
            "metrics": [
                metric.model_copy(update={"samples": 1, "max_new_tokens": 4})
                if metric.name == "judge-elicit"
                else metric.model_copy(update={"batch_size": 2, "max_steps": 2})
                if metric.name == "relearn"
                else metric
                for metric in p1.metrics
            ],
        }
    )
    rows = run(smoke_p1, "cpu", smoke=True)
    assert rows
    metric_names = {short_label(row.metric).split("(")[0] for row in rows}
    assert metric_names == {"margin", "presence", "judge-elicit", "relearn"}
    assert any("permute_seed=0" in short_label(row.intervention) for row in rows)
