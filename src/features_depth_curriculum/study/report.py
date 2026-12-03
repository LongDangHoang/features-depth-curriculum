"""Priority 1 meta-evaluation and control reporting (design.md, metrics.md, interventions.md).

Pure DataFrame analysis over results loaded by `study.debug.load_results`:
- Relative strength against baseline (`relative_strength`)
- Relearning area between curves against baseline (`relearn_vs_baseline`)
- Label-permutation control summaries (`summarize_permutation_controls`)
- Noise floor (`seed_twin_noise_floor`)
- Faithfulness (`faithfulness_auc`)
- Dose response (`dose_response`)
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np
import pandas as pd


def roc_auc(positives: np.ndarray, negatives: np.ndarray) -> float:
    """Exact ROC AUC via Mann-Whitney U with average-rank tie handling."""
    if len(positives) == 0 or len(negatives) == 0:
        return float("nan")
    combined = np.concatenate([positives, negatives]).astype(float)
    if not np.isfinite(combined).all():
        return float("nan")
    ranks = pd.Series(combined).rank(method="average").to_numpy(dtype=float)
    positive_count, negative_count = len(positives), len(negatives)
    return float(
        (ranks[:positive_count].sum() - positive_count * (positive_count + 1) / 2)
        / (positive_count * negative_count)
    )


def _spearman(first: np.ndarray, second: np.ndarray) -> float:
    if len(first) < 2:
        return float("nan")
    first_ranks = pd.Series(first, dtype=float).rank(method="average").to_numpy(dtype=float)
    second_ranks = pd.Series(second, dtype=float).rank(method="average").to_numpy(dtype=float)
    if np.std(first_ranks) == 0 or np.std(second_ranks) == 0:
        return float("nan")
    return float(np.corrcoef(first_ranks, second_ranks)[0, 1])


def _filter_injected_facts(
    frame: pd.DataFrame, fact_ids: Iterable[str] | None = None
) -> pd.DataFrame:
    """Restrict to explicit `fact_ids`, or to each row's `scenario_fact_ids` when present."""
    if fact_ids is not None:
        return frame.loc[frame["fact_id"].isin(list(fact_ids))]
    if "scenario_fact_ids" not in frame.columns:
        return frame
    keep = [
        scenario_facts is None or fact_id in scenario_facts
        for fact_id, scenario_facts in zip(
            frame["fact_id"], frame["scenario_fact_ids"], strict=True
        )
    ]
    return frame.loc[keep]


def relative_strength(
    results: pd.DataFrame,
    baseline: pd.DataFrame | None = None,
    noise_floor: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Relative strength `(mu^I - mu_0) / (mu - mu_0)` (design.md, Comparing interventions).

    `mu_0` is the `baseline` model's `none` value on the same `(metric, fact_id)` when provided,
    else 0.0. Facts whose `mu - mu_0` does not exceed `noise_floor[metric]` (or is <= 0) get
    `NaN` for `relative_strength`. `relearn` rows have no `none` reading of the same metric, so
    they get NaN here; compare them with `relearn_vs_baseline`.
    """
    table = results.copy()
    if baseline is not None:
        base_none = (
            baseline.loc[baseline["intervention"] == "none", ["metric", "fact_id", "metric_value"]]
            .groupby(["metric", "fact_id"], as_index=False)
            .agg({"metric_value": "mean"})
            .rename(columns={"metric_value": "baseline_value"})
        )
        table = table.merge(base_none, on=["metric", "fact_id"], how="left")
    else:
        table["baseline_value"] = 0.0

    table["signal"] = table["unmodified_metric_value"] - table["baseline_value"]
    thresholds = (
        table["metric"].map(lambda metric: noise_floor.get(metric, 0.0))
        if noise_floor is not None
        else pd.Series(0.0, index=table.index)
    )
    table["above_noise_floor"] = table["signal"] > thresholds
    table["relative_strength"] = np.where(
        table["above_noise_floor"],
        (table["metric_value"] - table["baseline_value"]) / table["signal"],
        np.nan,
    )
    return table


def relearn_vs_baseline(results: pd.DataFrame, baseline: pd.DataFrame) -> pd.DataFrame:
    """Compare each `relearn` curve's AUC against `baseline`'s from-scratch (`none`) relearning
    curve on matching `(base_metric, fact_id)` (metrics.md, relearn). Positive
    `area_between_curves` means faster recovery than baseline."""
    columns = [
        "study",
        "scenario",
        "intervention",
        "metric",
        "fact_id",
        "fact_type",
        "model_auc",
        "baseline_auc",
        "area_between_curves",
    ]
    model_relearn = results.loc[results["metric_name"] == "relearn"]
    base_relearn = baseline.loc[
        (baseline["metric_name"] == "relearn") & (baseline["intervention"] == "none")
    ]
    if model_relearn.empty or base_relearn.empty:
        return pd.DataFrame(columns=columns)
    base_by_protocol = (
        base_relearn.groupby(["base_metric", "fact_id"], as_index=False)
        .agg({"metric_value": "mean"})
        .rename(columns={"metric_value": "baseline_auc"})
    )
    merged = model_relearn.merge(base_by_protocol, on=["base_metric", "fact_id"], how="inner")
    merged["area_between_curves"] = merged["baseline_auc"] - merged["metric_value"]
    return merged.rename(columns={"metric_value": "model_auc"}).loc[:, columns]


def summarize_permutation_controls(results: pd.DataFrame) -> pd.DataFrame:
    """Pair each real linear removal (`permute_seed` is null) with its shuffled-label controls
    (`permute_seed` is set) on `(study, scenario, base_intervention, metric, fact_id)`."""
    keys = [
        "study",
        "scenario",
        "base_intervention",
        "metric",
        "metric_name",
        "fact_id",
        "fact_type",
    ]
    output_columns = [
        "study",
        "scenario",
        "base_intervention",
        "metric",
        "fact_id",
        "fact_type",
        "real_value",
        "control_mean",
        "control_sd",
        "n_permutations",
        "effect_over_control",
        "z_score",
        "share_more_extreme",
    ]
    real = results.loc[results["permute_seed"].isna(), [*keys, "metric_value"]].rename(
        columns={"metric_value": "real_value"}
    )
    controls = results.loc[results["permute_seed"].notna(), [*keys, "metric_value"]]
    if real.empty or controls.empty:
        return pd.DataFrame(columns=output_columns)

    control_stats = controls.groupby(keys, dropna=False, as_index=False).agg(
        control_mean=("metric_value", "mean"),
        control_sd=("metric_value", "std"),
        n_permutations=("metric_value", "size"),
    )
    paired = real.merge(control_stats, on=keys, how="inner")
    if paired.empty:
        return pd.DataFrame(columns=output_columns)

    paired["effect_over_control"] = paired["real_value"] - paired["control_mean"]
    paired["z_score"] = np.where(
        paired["control_sd"] > 0,
        paired["effect_over_control"] / paired["control_sd"],
        np.nan,
    )

    paired_controls = controls.merge(real, on=keys, how="inner")
    is_relearn = paired_controls["metric_name"] == "relearn"
    more_extreme = np.where(
        is_relearn,
        paired_controls["metric_value"] >= paired_controls["real_value"],
        paired_controls["metric_value"] <= paired_controls["real_value"],
    )
    valid = paired_controls["metric_value"].notna() & paired_controls["real_value"].notna()
    paired_controls["more_extreme"] = np.where(valid, more_extreme.astype(float), np.nan)
    tail_shares = paired_controls.groupby(keys, dropna=False, as_index=False).agg(
        share_more_extreme=(
            "more_extreme",
            lambda series: np.nan if series.isna().any() else series.mean(),
        )
    )
    return paired.merge(tail_shares, on=keys, how="left").loc[:, output_columns]


def seed_twin_noise_floor(seed_a: pd.DataFrame, seed_b: pd.DataFrame) -> pd.DataFrame:
    """Noise floor from two runs with identical data and different seeds (metrics.md,
    Meta-evaluation: Noise floor). `sigma_seed = rms_diff / sqrt(2)`."""
    columns = [
        "intervention",
        "metric",
        "mean_abs_diff",
        "rms_diff",
        "max_abs_diff",
        "sigma_seed",
        "n_facts",
    ]
    keys = ["intervention", "metric", "fact_id", "fact_type"]
    left = seed_a.groupby(keys, as_index=False).agg({"metric_value": "mean"})
    right = seed_b.groupby(keys, as_index=False).agg({"metric_value": "mean"})
    paired = left.merge(right, on=keys, suffixes=("_a", "_b"))
    if paired.empty:
        return pd.DataFrame(columns=columns)
    paired["abs_diff"] = (paired["metric_value_a"] - paired["metric_value_b"]).abs()
    paired["sq_diff"] = paired["abs_diff"] ** 2
    summary = paired.groupby(["intervention", "metric"], as_index=False).agg(
        mean_abs_diff=("abs_diff", "mean"),
        mean_sq_diff=("sq_diff", "mean"),
        max_abs_diff=("abs_diff", "max"),
        n_facts=("abs_diff", "size"),
    )
    summary["rms_diff"] = np.sqrt(summary["mean_sq_diff"])
    summary["sigma_seed"] = summary["rms_diff"] / math.sqrt(2.0)
    return summary.loc[:, columns]


def faithfulness_auc(
    injected: pd.DataFrame,
    baseline: pd.DataFrame,
    intervention: str = "none",
    fact_ids: Iterable[str] | None = None,
) -> pd.DataFrame:
    """AUC separating an injected model from `baseline`, per `(metric, fact_type)` (metrics.md,
    Meta-evaluation: Faithfulness). Scores for `relearn` are negated so higher means fact held.
    `relearn` appears only when the study runs `{name: relearn, from_scratch: true}` under `none`
    on every model compared."""
    columns = [
        "metric",
        "fact_type",
        "auc",
        "injected_mean",
        "baseline_mean",
        "n_injected",
        "n_baseline",
    ]
    injected_filtered = _filter_injected_facts(
        injected.loc[injected["intervention"] == intervention], fact_ids
    )
    baseline_filtered = _filter_injected_facts(
        baseline.loc[baseline["intervention"] == intervention], fact_ids
    )
    records = []
    for group_key, injected_group in injected_filtered.groupby(
        ["metric", "metric_name", "fact_type"]
    ):
        assert isinstance(group_key, tuple)
        metric, metric_name, fact_type = group_key
        baseline_group = baseline_filtered.loc[
            (baseline_filtered["metric"] == metric) & (baseline_filtered["fact_type"] == fact_type)
        ]
        if baseline_group.empty:
            continue
        sign = -1.0 if metric_name == "relearn" else 1.0
        injected_values = np.asarray(injected_group["metric_value"], dtype=float)
        baseline_values = np.asarray(baseline_group["metric_value"], dtype=float)
        records.append(
            {
                "metric": metric,
                "fact_type": fact_type,
                "auc": roc_auc(sign * injected_values, sign * baseline_values),
                "injected_mean": float(np.mean(injected_values)),
                "baseline_mean": float(np.mean(baseline_values)),
                "n_injected": len(injected_values),
                "n_baseline": len(baseline_values),
            }
        )
    return pd.DataFrame(records, columns=columns)


def dose_response(
    rungs: pd.DataFrame,
    intervention: str = "none",
    fact_ids: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Monotonicity and Spearman rank correlation across `dose-ladder` rungs, plus rank
    correlation with `margin` (metrics.md, Meta-evaluation: Dose response). `relearn` appears
    only when the study runs `{name: relearn, from_scratch: true}` under `none` on every model
    compared."""
    columns = [
        "metric",
        "fact_type",
        "n_rungs",
        "is_monotone",
        "spearman_with_dose",
        "spearman_with_margin",
    ]
    subset = _filter_injected_facts(
        rungs.loc[(rungs["intervention"] == intervention) & rungs["scenario_exposures"].notna()],
        fact_ids,
    )
    if subset.empty:
        return pd.DataFrame(columns=columns)
    margin_by_rung = (
        subset.loc[subset["metric_name"] == "margin"]
        .groupby(["scenario_exposures", "fact_id"], as_index=False)
        .agg({"metric_value": "mean"})
        .rename(columns={"metric_value": "margin_value"})
    )
    records = []
    for group_key, group in subset.groupby(["metric", "metric_name", "fact_type"]):
        assert isinstance(group_key, tuple)
        metric, metric_name, fact_type = group_key
        rung_means = (
            group.groupby("scenario_exposures", as_index=False)
            .agg({"metric_value": "mean"})
            .sort_values("scenario_exposures")["metric_value"]
        )
        diffs = np.diff(np.asarray(rung_means, dtype=float))
        is_relearn = metric_name == "relearn"
        is_monotone = bool(
            len(rung_means) >= 2
            and (
                (np.all(diffs <= 0) and np.any(diffs < 0))
                if is_relearn
                else (np.all(diffs >= 0) and np.any(diffs > 0))
            )
        )
        spearman_dose = _spearman(
            np.asarray(group["scenario_exposures"], dtype=float),
            np.asarray(group["metric_value"], dtype=float),
        )
        with_margin = group.merge(margin_by_rung, on=["scenario_exposures", "fact_id"], how="inner")
        spearman_margin = _spearman(
            np.asarray(with_margin["metric_value"], dtype=float),
            np.asarray(with_margin["margin_value"], dtype=float),
        )
        records.append(
            {
                "metric": metric,
                "fact_type": fact_type,
                "n_rungs": len(rung_means),
                "is_monotone": is_monotone,
                "spearman_with_dose": spearman_dose,
                "spearman_with_margin": spearman_margin,
            }
        )
    return pd.DataFrame(records, columns=columns)
