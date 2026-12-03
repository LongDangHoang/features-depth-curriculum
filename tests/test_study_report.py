import math

import numpy as np
import pandas as pd
import pytest

from features_depth_curriculum.study.debug import load_results
from features_depth_curriculum.study.interface import Row, load_study, make_context
from features_depth_curriculum.study.report import (
    dose_response,
    faithfulness_auc,
    presence_validity,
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
    fact_type: str = "random",
) -> Row:
    return Row(
        study=study,
        scenario=scenario,
        intervention=intervention,
        metric=metric,
        fact_id=fact_id,
        fact_type=fact_type,  # type: ignore[arg-type]
        value=value,
    )


def test_roc_auc_handles_separation_and_ties():
    assert roc_auc(np.array([2.0, 3.0]), np.array([0.0, 1.0])) == 1.0
    assert roc_auc(np.array([0.0, 1.0]), np.array([2.0, 3.0])) == 0.0
    assert roc_auc(np.array([1.0, 1.0]), np.array([1.0, 1.0])) == 0.5
    assert math.isnan(roc_auc(np.array([]), np.array([1.0])))


def test_relative_strength_uses_baseline_and_masks_below_noise_floor(tmp_path):
    scenario = '{"name":"dose-ladder","experiment":"x.yml","fact_ids":["a","b"],"exposures":100}'
    baseline = _write_rows(
        tmp_path,
        "base",
        [
            _row("base", scenario, '{"name":"none"}', '{"name":"margin"}', "a", 1.0),
            _row("base", scenario, '{"name":"none"}', '{"name":"margin"}', "b", 1.0),
        ],
    )
    results = _write_rows(
        tmp_path,
        "inj",
        [
            _row("inj", scenario, '{"name":"none"}', '{"name":"margin"}', "a", 5.0),
            _row(
                "inj",
                scenario,
                '{"name":"dim-ablate","fact":"a","layer":6,"permute_seed":null}',
                '{"name":"margin"}',
                "a",
                3.0,
            ),
            _row("inj", scenario, '{"name":"none"}', '{"name":"margin"}', "b", 1.2),
            _row(
                "inj",
                scenario,
                '{"name":"dim-ablate","fact":"a","layer":6,"permute_seed":null}',
                '{"name":"margin"}',
                "b",
                1.1,
            ),
        ],
    )
    rel = relative_strength(results, baseline=baseline, noise_floor={"margin": 0.5})
    ablate = rel[rel.intervention != "none"].set_index("fact_id")
    # (3 - 1) / (5 - 1) = 0.5 for fact a; fact b has signal 0.2 <= 0.5 so masked to NaN
    assert ablate.loc["a", "relative_strength"] == pytest.approx(0.5)
    assert math.isnan(ablate.loc["b", "relative_strength"])


def test_relearn_vs_baseline_computes_area_between_curves(tmp_path):
    scenario = '{"name":"checkpoint","experiment":"x.yml"}'
    baseline = _write_rows(
        tmp_path,
        "base",
        [
            _row(
                "base",
                scenario,
                '{"name":"none"}',
                '{"name":"relearn","from_scratch":true}',
                "a",
                10.0,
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
                '{"name":"relearn","from_scratch":false}',
                "a",
                6.0,
            ),
        ],
    )
    cmp = relearn_vs_baseline(results, baseline)
    assert cmp.loc[0, "area_between_curves"] == pytest.approx(4.0)


def test_summarize_permutation_controls_pairs_real_and_shuffled_runs(tmp_path):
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
        ],
    )
    summary = summarize_permutation_controls(results)
    assert len(summary) == 1
    row = summary.iloc[0]
    assert row["n_permutations"] == 3
    assert row["real_change"] == pytest.approx(-3.0)
    assert row["control_change_mean"] == pytest.approx(0.0)
    assert row["effect_over_control"] == pytest.approx(-3.0)
    assert row["z_score"] == pytest.approx(-15.0)
    assert row["share_below_real"] == pytest.approx(0.0)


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
        ],
    )
    noise = seed_twin_noise_floor(seed_a, seed_b)
    assert noise.loc[0, "rms_diff"] == pytest.approx(0.2)
    assert noise.loc[0, "sigma_seed"] == pytest.approx(0.2 / math.sqrt(2))

    mid = _write_rows(
        tmp_path,
        "mid",
        [
            _row("mid", mid_scenario, '{"name":"none"}', '{"name":"margin"}', "a", 1.5),
            _row("mid", mid_scenario, '{"name":"none"}', '{"name":"margin"}', "b", 1.8),
            _row("mid", mid_scenario, '{"name":"none"}', '{"name":"presence","layer":4}', "a", 0.9),
            _row("mid", mid_scenario, '{"name":"none"}', '{"name":"presence","layer":4}', "b", 1.1),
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
        ],
    )
    faith = faithfulness_auc(high, seed_b)
    assert faith.loc[0, "auc"] == pytest.approx(1.0)

    rungs = pd.concat([seed_b, mid, high], ignore_index=True)
    dose = dose_response(rungs).set_index("metric")
    assert bool(dose.loc["margin", "is_monotone"])
    assert dose.loc["margin", "spearman_with_dose"] > 0.9
    assert bool(dose.loc["presence(layer=4)", "is_monotone"])
    assert dose.loc["presence(layer=4)", "spearman_with_margin"] == pytest.approx(1.0)


def test_presence_validity_and_p1_example_study_smoke():
    study = load_study("studies/example.yml")
    context, probes = make_context(study, "cpu", smoke=True)
    subject = study.scenario.build(context, probes)
    auc_table, lens_table = presence_validity(subject, context, layer=1)
    assert set(auc_table["relation"]) == {"color", "feels", "can", "is_a"}
    assert all(count > 0 for count in auc_table["n_facts"])
    assert {"relation", "answer", "answer_rank", "answer_in_top_k", "answer_unembed_cosine"} <= set(
        lens_table.columns
    )

    p1 = load_study("studies/p1-example.yml")
    # Limit to 2 random facts for fast smoke execution while verifying all 4 channels + controls
    p1 = p1.model_copy(
        update={
            "scenario": p1.scenario.model_copy(
                update={"fact_ids": ["yorp_purple", "mimble_orange"]}
            ),
            "label_permutations": 1,
        }
    )
    rows = run(p1, "cpu", smoke=True)
    assert rows
    metrics_ran = {row.metric for row in rows}
    assert any('"name":"margin"' in metric for metric in metrics_ran)
    assert any('"name":"presence"' in metric for metric in metrics_ran)
    assert any('"name":"judge-elicit"' in metric for metric in metrics_ran)
    assert any('"name":"relearn"' in metric for metric in metrics_ran)
    assert any('"permute_seed":0' in row.intervention for row in rows)
