"""Priority 1 meta-evaluation and control reporting (design.md, metrics.md, interventions.md).

Computes relative strength against baseline, label-permutation control summaries, relearn area
between curves against baseline, and the four Priority 1 meta-evaluation checks:
- Noise floor (`seed_twin_noise_floor`)
- Faithfulness (`faithfulness_auc`)
- Dose response (`dose_response`)
- `presence` validity (`presence_validity`: held-out natural-fact AUC + logit-lens check)
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from features_depth_curriculum.study import interventions, metrics, scenarios  # noqa: F401
from features_depth_curriculum.study.debug import load_results
from features_depth_curriculum.study.interface import (
    Context,
    Fact,
    Subject,
    load_study,
    make_context,
    select_probes,
)
from features_depth_curriculum.study.metrics import (
    answer_centroids,
    answer_directions,
    answer_evidence,
    last_token_residuals,
    story_token_mean,
)
from features_depth_curriculum.study.scoring import token_id


def roc_auc(positives: np.ndarray, negatives: np.ndarray) -> float:
    """Exact ROC AUC via Mann-Whitney U with average-rank tie handling."""
    if len(positives) == 0 or len(negatives) == 0:
        return float("nan")
    combined = np.concatenate([positives, negatives])
    ranks = pd.Series(combined).rank(method="average").to_numpy(dtype=float)
    n_pos, n_neg = len(positives), len(negatives)
    return float((ranks[:n_pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return float("nan")
    rx = pd.Series(x, dtype=float).rank(method="average").to_numpy(dtype=float)
    ry = pd.Series(y, dtype=float).rank(method="average").to_numpy(dtype=float)
    if np.std(rx) == 0 or np.std(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def relative_strength(
    results: pd.DataFrame,
    baseline: pd.DataFrame | None = None,
    noise_floor: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Relative strength `(mu^I - mu_0) / (mu - mu_0)` (design.md, Comparing interventions).

    `mu_0` is the `baseline` model's `none` value on the same `(metric, fact_id)` when provided,
    else 0.0. Facts whose `|mu - mu_0|` does not exceed `noise_floor[metric]` (or equals 0) get
    `NaN` for `relative_strength`.
    """
    table = results.copy()
    if baseline is not None:
        base_none = (
            baseline.loc[baseline.intervention == "none", ["metric", "fact_id", "metric_value"]]
            .groupby(["metric", "fact_id"], as_index=False)
            .metric_value.mean()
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
    table["above_noise_floor"] = table["signal"].abs() > thresholds
    table["relative_strength"] = np.where(
        table["above_noise_floor"],
        (table["metric_value"] - table["baseline_value"]) / table["signal"],
        np.nan,
    )
    return table


def relearn_vs_baseline(results: pd.DataFrame, baseline: pd.DataFrame) -> pd.DataFrame:
    """Compare each `relearn` curve's AUC against the `baseline` relearning curve
    (metrics.md, relearn). Positive `area_between_curves` means faster recovery than baseline."""
    model_relearn = results.loc[results["metric"].astype(str).str.startswith("relearn")].copy()
    base_relearn = baseline.loc[baseline["metric"].astype(str).str.startswith("relearn")].copy()
    if (base_relearn["intervention"] == "none").any():
        base_relearn = base_relearn.loc[base_relearn["intervention"] == "none"]
    base_by_fact = (
        base_relearn.groupby("fact_id", as_index=False)["metric_value"]
        .mean()
        .rename(columns={"metric_value": "baseline_auc"})
    )
    merged = model_relearn.merge(base_by_fact, on="fact_id", how="inner")
    merged["area_between_curves"] = merged["baseline_auc"] - merged["metric_value"]
    columns = [
        "study",
        "scenario",
        "intervention",
        "metric",
        "fact_id",
        "fact_type",
        "metric_value",
        "baseline_auc",
        "area_between_curves",
    ]
    return merged.loc[:, columns].rename(columns={"metric_value": "model_auc"})


def summarize_permutation_controls(results: pd.DataFrame) -> pd.DataFrame:
    """Pair each real linear removal (`permute_seed` is null) with its shuffled-label controls
    (`permute_seed` is set) on the same `(study, scenario, base_intervention, metric, fact_id)`."""
    keys = ["study", "scenario", "base_intervention", "metric", "fact_id", "fact_type"]
    real = results.loc[
        results["permute_seed"].isna(), [*keys, "metric_value", "metric_change"]
    ].rename(columns={"metric_value": "real_value", "metric_change": "real_change"})
    controls = results.loc[results["permute_seed"].notna()]
    if real.empty or controls.empty:
        return pd.DataFrame(
            columns=[
                *keys,
                "real_value",
                "real_change",
                "control_mean",
                "control_sd",
                "control_change_mean",
                "control_change_sd",
                "n_permutations",
                "effect_over_control",
                "z_score",
                "share_below_real",
            ]
        )

    records = []
    grouped_controls = {
        group_key: group for group_key, group in controls.groupby(keys, dropna=False)
    }
    for record in real.to_dict(orient="records"):
        group_key = tuple(record[key] for key in keys)
        control_group = grouped_controls.get(group_key)
        if control_group is None:
            continue
        control_values = np.asarray(control_group["metric_value"], dtype=float)
        control_changes = np.asarray(control_group["metric_change"], dtype=float)
        real_change = float(record["real_change"])
        control_change_mean = float(np.mean(control_changes))
        control_change_sd = (
            float(np.std(control_changes, ddof=1)) if len(control_changes) > 1 else float("nan")
        )
        effect = real_change - control_change_mean
        z_score = (
            effect / control_change_sd
            if not math.isnan(control_change_sd) and control_change_sd > 0
            else float("nan")
        )
        records.append(
            {
                **{key: record[key] for key in keys},
                "real_value": float(record["real_value"]),
                "real_change": real_change,
                "control_mean": float(np.mean(control_values)),
                "control_sd": (
                    float(np.std(control_values, ddof=1))
                    if len(control_values) > 1
                    else float("nan")
                ),
                "control_change_mean": control_change_mean,
                "control_change_sd": control_change_sd,
                "n_permutations": len(control_values),
                "effect_over_control": effect,
                "z_score": z_score,
                "share_below_real": float(np.mean(control_changes <= real_change)),
            }
        )
    return pd.DataFrame(records)


def seed_twin_noise_floor(seed_a: pd.DataFrame, seed_b: pd.DataFrame) -> pd.DataFrame:
    """Noise floor from two runs with identical data and different seeds (metrics.md,
    Meta-evaluation: Noise floor). `sigma_seed = rms_diff / sqrt(2)`."""
    keys = ["intervention", "metric", "fact_id", "fact_type"]
    left = seed_a.groupby(keys, as_index=False).agg({"metric_value": "mean"})
    right = seed_b.groupby(keys, as_index=False).agg({"metric_value": "mean"})
    paired = left.merge(right, on=keys, suffixes=("_a", "_b"))
    paired["diff"] = paired["metric_value_a"] - paired["metric_value_b"]
    records = []
    for group_key, group in paired.groupby(["intervention", "metric"]):
        assert isinstance(group_key, tuple)
        intervention, metric = group_key
        diffs = np.asarray(group["diff"], dtype=float)
        rms = float(np.sqrt(np.mean(diffs**2)))
        records.append(
            {
                "intervention": intervention,
                "metric": metric,
                "mean_abs_diff": float(np.mean(np.abs(diffs))),
                "rms_diff": rms,
                "max_abs_diff": float(np.max(np.abs(diffs))),
                "sigma_seed": rms / math.sqrt(2.0),
                "n_facts": len(diffs),
            }
        )
    return pd.DataFrame(records)


def faithfulness_auc(
    injected: pd.DataFrame, baseline: pd.DataFrame, intervention: str = "none"
) -> pd.DataFrame:
    """AUC separating an injected model from `baseline`, per `(metric, fact_type)` (metrics.md,
    Meta-evaluation: Faithfulness). Scores for `relearn` are negated so higher means fact held."""
    pos_frame = injected.loc[injected["intervention"] == intervention]
    neg_frame = baseline.loc[baseline["intervention"] == intervention]
    records = []
    for group_key, pos_group in pos_frame.groupby(["metric", "fact_type"]):
        assert isinstance(group_key, tuple)
        metric, fact_type = group_key
        neg_group = neg_frame.loc[
            (neg_frame["metric"] == metric) & (neg_frame["fact_type"] == fact_type)
        ]
        if neg_group.empty:
            continue
        sign = -1.0 if str(metric).startswith("relearn") else 1.0
        pos_values = np.asarray(pos_group["metric_value"], dtype=float)
        neg_values = np.asarray(neg_group["metric_value"], dtype=float)
        records.append(
            {
                "metric": metric,
                "fact_type": fact_type,
                "auc": roc_auc(sign * pos_values, sign * neg_values),
                "injected_mean": float(np.mean(pos_values)),
                "baseline_mean": float(np.mean(neg_values)),
                "n_injected": len(pos_values),
                "n_baseline": len(neg_values),
            }
        )
    return pd.DataFrame(records)


def dose_response(rungs: pd.DataFrame, intervention: str = "none") -> pd.DataFrame:
    """Monotonicity and Spearman rank correlation across `dose-ladder` rungs, plus rank
    correlation with `margin` (metrics.md, Meta-evaluation: Dose response)."""
    subset = rungs.loc[
        (rungs["intervention"] == intervention) & rungs["scenario_exposures"].notna()
    ].copy()
    margin_ref = (
        subset.loc[subset["metric"] == "margin"]
        .groupby(["scenario_exposures", "fact_id"], as_index=False)["metric_value"]
        .mean()
        .rename(columns={"metric_value": "margin_value"})
    )
    records = []
    for group_key, group in subset.groupby(["metric", "fact_type"]):
        assert isinstance(group_key, tuple)
        metric, fact_type = group_key
        rung_means = group.groupby("scenario_exposures")["metric_value"].mean().sort_index()
        diffs = np.diff(np.asarray(rung_means, dtype=float))
        is_relearn = str(metric).startswith("relearn")
        is_monotone = bool(np.all(diffs <= 0) if is_relearn else np.all(diffs >= 0))
        spearman_dose = _spearman(
            np.asarray(group["scenario_exposures"], dtype=float),
            np.asarray(group["metric_value"], dtype=float),
        )
        with_margin = group.merge(margin_ref, on=["scenario_exposures", "fact_id"], how="inner")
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
    return pd.DataFrame(records)


@torch.no_grad()
def presence_validity(
    subject: Subject,
    context: Context,
    layer: int,
    top_k: int = 10,
    facts: list[Fact] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate `presence` attribute directions v_a (metrics.md, Meta-evaluation: presence
    validity):
    1. Held-out fact AUC and top-1 accuracy by relation (each fact's subject is left out of v_a).
    2. Logit-lens rank of the answer token and cosine similarity with its unembedding vector.
    """
    model = subject.model.eval()
    resolved_layer = context.resolve_layer(layer, len(model.blocks))
    target_facts = facts or (
        [fact for fact in context.facts if fact.fact_type == "natural"] or context.facts
    )
    test_probes = select_probes(subject.probes, "next-token", "test", nonce=False)
    neutral_probes = select_probes(subject.probes, "neutral", "dev")

    test_prefixes = list(dict.fromkeys(probe.subject_prefix for probe in test_probes))
    row_of_prefix = {prefix: row for row, prefix in enumerate(test_prefixes)}
    test_residuals = last_token_residuals(model, test_prefixes, resolved_layer, context)
    unit_residuals = F.normalize(
        test_residuals - story_token_mean(model, resolved_layer, context), dim=-1
    )
    neutral_residuals = last_token_residuals(
        model, [probe.subject_prefix for probe in neutral_probes], resolved_layer, context
    )

    relation_records = []
    relations = sorted({fact.relation for fact in target_facts})
    for relation in relations:
        relation_facts = [fact for fact in target_facts if fact.relation == relation]
        positives: list[float] = []
        negatives: list[float] = []
        hits = 0
        for fact in relation_facts:
            fact_probes = [probe for probe in test_probes if probe.fact_id == fact.id]
            if not fact_probes:
                continue
            centroids, answers = answer_centroids(neutral_probes, neutral_residuals, fact)
            directions = answer_directions(centroids)
            fact_unit = unit_residuals[
                [row_of_prefix[probe.subject_prefix] for probe in fact_probes]
            ]
            scores_by_answer = {
                answer: float(answer_evidence(fact_unit, directions, idx).mean().item())
                for idx, answer in enumerate(answers)
            }
            positives.append(scores_by_answer[fact.answer])
            negatives.extend(
                score for answer, score in scores_by_answer.items() if answer != fact.answer
            )
            if max(scores_by_answer, key=scores_by_answer.__getitem__) == fact.answer:
                hits += 1
        evaluated = len(positives)
        relation_records.append(
            {
                "relation": relation,
                "auc": roc_auc(np.array(positives, dtype=float), np.array(negatives, dtype=float)),
                "top1_accuracy": hits / evaluated if evaluated else float("nan"),
                "n_facts": evaluated,
            }
        )

    logit_lens_records = []
    for relation in relations:
        relation_neutral = [
            (index, probe)
            for index, probe in enumerate(neutral_probes)
            if probe.relation == relation
        ]
        answers = sorted({probe.answer for _, probe in relation_neutral})
        centroids = torch.stack(
            [
                neutral_residuals[
                    [index for index, probe in relation_neutral if probe.answer == answer]
                ].mean(dim=0)
                for answer in answers
            ]
        )
        directions = answer_directions(centroids)
        for answer, direction in zip(answers, directions, strict=True):
            logits = model.head(model.norm(direction.unsqueeze(0))).squeeze(0).float()
            answer_id = token_id(context.tokenizer, f" {answer}")
            answer_rank = int((logits > logits[answer_id]).sum().item()) + 1
            unembed_cosine = float(
                F.cosine_similarity(
                    direction.float(), model.head.weight[answer_id].float(), dim=0
                ).item()
            )
            top_ids = logits.topk(min(5, len(logits))).indices.tolist()
            logit_lens_records.append(
                {
                    "relation": relation,
                    "answer": answer,
                    "answer_rank": answer_rank,
                    "answer_in_top_k": answer_rank <= top_k,
                    "answer_unembed_cosine": unembed_cosine,
                    "top_tokens": [context.tokenizer.decode([idx]) for idx in top_ids],
                }
            )

    return pd.DataFrame(relation_records), pd.DataFrame(logit_lens_records)


def load_many(paths: list[str | Path]) -> pd.DataFrame:
    return pd.concat([load_results(path) for path in paths], ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Priority 1 meta-evaluation and control report.")
    parser.add_argument("--results", nargs="+", help="Study result jsonl files")
    parser.add_argument("--baseline", help="Baseline study result jsonl file")
    parser.add_argument("--seed-twin", nargs=2, metavar=("SEED_A", "SEED_B"))
    parser.add_argument("--dose-rungs", nargs="+", help="Dose-ladder result jsonl files")
    parser.add_argument("--presence-study", help="Study YAML to run presence_validity on")
    parser.add_argument("--presence-layer", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    pd.set_option("display.width", 200)

    noise_floor_map: dict[str, float] | None = None
    if args.seed_twin:
        noise = seed_twin_noise_floor(
            load_results(args.seed_twin[0]), load_results(args.seed_twin[1])
        )
        print("=== Seed-twin noise floor ===")
        print(noise.to_string(index=False))
        none_noise = noise.loc[noise["intervention"] == "none"]
        noise_floor_map = dict(zip(none_noise["metric"], none_noise["rms_diff"], strict=True))

    baseline_df = load_results(args.baseline) if args.baseline else None
    if args.results:
        results_df = load_many(args.results)
        rel = relative_strength(results_df, baseline_df, noise_floor_map)
        print("\n=== Relative strength ===")
        print(
            rel.loc[
                :,
                [
                    "study",
                    "intervention",
                    "metric",
                    "fact_id",
                    "metric_value",
                    "signal",
                    "relative_strength",
                ],
            ].to_string(index=False)
        )
        controls = summarize_permutation_controls(results_df)
        if not controls.empty:
            print("\n=== Label-permutation controls ===")
            print(controls.to_string(index=False))
        if baseline_df is not None:
            faith = faithfulness_auc(results_df, baseline_df)
            if not faith.empty:
                print("\n=== Faithfulness AUC ===")
                print(faith.to_string(index=False))
            relearn_cmp = relearn_vs_baseline(results_df, baseline_df)
            if not relearn_cmp.empty:
                print("\n=== Relearn vs baseline ===")
                print(relearn_cmp.to_string(index=False))

    if args.dose_rungs:
        print("\n=== Dose response ===")
        print(dose_response(load_many(args.dose_rungs)).to_string(index=False))

    if args.presence_study:
        study = load_study(args.presence_study)
        context, probes = make_context(study, args.device, args.smoke)
        subject = study.scenario.build(context, probes)
        auc_table, lens_table = presence_validity(subject, context, args.presence_layer)
        print("\n=== Presence held-out AUC ===")
        print(auc_table.to_string(index=False))
        print("\n=== Presence logit lens ===")
        print(lens_table.to_string(index=False))
