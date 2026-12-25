"""Read study results as pandas DataFrames and inspect models, in a notebook or a terminal.

python -m features_depth_curriculum.study.debug $DATA_ROOT/studies/x/x.jsonl --metric margin

results = load_results("x.jsonl")
margins = results[results.metric == "margin"]
margins.pivot_table("metric_value", index=["fact_id", "fact_type"], columns="intervention")
margins.pivot_table("metric_change", index="fact_id", columns="intervention")  # vs no intervention
spillover_by_relation(results, facts)                # targeted removals: target vs other facts
probe_margins(subject, context, "banana_yellow")     # why one fact fails, probe by probe
presence_validity(subject, context, layer=4)         # held-out natural-fact AUC + logit lens
print(describe(study))                               # which (intervention, metric) pairs run
"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from features_depth_curriculum.study.interface import (
    Context,
    Fact,
    Row,
    StudyConfig,
    Subject,
    load_facts,
    select_probes,
    validate_config,
)
from features_depth_curriculum.study.metrics import (
    answer_centroids,
    answer_directions,
    answer_evidence,
    answer_margins,
    last_token_residuals,
    real_minus_nonce,
    subject_unit_residuals,
)
from features_depth_curriculum.study.report import roc_auc
from features_depth_curriculum.study.scoring import token_id


def format_label(settings: dict[str, Any], *, omit_keys: set[str] | None = None) -> str:
    """Format a parsed component dict as `'name(k=v, ...)'`, omitting `None` and `omit_keys`."""
    name = settings["name"]
    fields = {
        key: value
        for key, value in settings.items()
        if key != "name" and value is not None and (omit_keys is None or key not in omit_keys)
    }
    if not fields:
        return name
    return f"{name}({', '.join(f'{key}={value}' for key, value in fields.items())})"


def short_label(component_json: str) -> str:
    """'{"name":"abliterate","fact":"banana_precious","layers":[3,5,7],"permute_seed":null}' ->
    'abliterate(fact=banana_precious, layers=[3, 5, 7])'."""
    return format_label(json.loads(component_json))


def load_results(path: str | Path) -> pd.DataFrame:
    """One line per Row of the runner's jsonl, with readable labels and the change each
    intervention made to a fact, measured against the same fact under the `none` intervention.

    Columns: the Row fields, with `value` renamed to metric_value and scenario, intervention
    and metric as short labels (e.g. `abliterate(fact=banana_precious, layers=[3, 5, 7])`), plus
    - intervention_target_fact: the intervention's `fact` setting, if it names one
    - permute_seed: label-permutation seed for control runs, else None
    - base_intervention: short label of the intervention without `permute_seed`
    - metric_name: bare metric name (`margin`, `presence`, `judge-elicit`, `relearn`)
    - base_metric: short label of the metric without `from_scratch`
    - scenario_exposures: the scenario's `dose_tokens` (for `finetune`) or `exposures` (for `dose-ladder`), if any
    - scenario_fact_ids: list of injected fact ids (for `AddedFacts` scenarios), if any
    - unmodified_metric_value: the same metric on the same fact under `none`
    - metric_change: metric_value - unmodified_metric_value (a margin going 4.0 -> 1.0 gives -3.0)
    """
    lines = Path(path).read_text().splitlines()
    rows = [Row.model_validate_json(line) for line in lines if line.strip()]
    scenarios_parsed = [json.loads(row.scenario) for row in rows]
    interventions_parsed = [json.loads(row.intervention) for row in rows]
    metrics_parsed = [json.loads(row.metric) for row in rows]

    results = pd.DataFrame([row.model_dump() for row in rows]).rename(
        columns={"value": "metric_value"}
    )
    results["scenario"] = [format_label(parsed) for parsed in scenarios_parsed]
    results["intervention"] = [format_label(parsed) for parsed in interventions_parsed]
    results["metric"] = [format_label(parsed) for parsed in metrics_parsed]
    results["intervention_target_fact"] = [parsed.get("fact") for parsed in interventions_parsed]
    results["permute_seed"] = [parsed.get("permute_seed") for parsed in interventions_parsed]
    results["base_intervention"] = [
        format_label(parsed, omit_keys={"permute_seed"}) for parsed in interventions_parsed
    ]
    results["metric_name"] = [parsed["name"] for parsed in metrics_parsed]
    results["base_metric"] = [
        format_label(parsed, omit_keys={"from_scratch", "fact_ids"}) for parsed in metrics_parsed
    ]
    results["scenario_exposures"] = [
        row.info["fact_tokens_seen"]
        if "fact_tokens_seen" in row.info
        else parsed.get("dose_tokens", parsed.get("exposures"))
        for row, parsed in zip(rows, scenarios_parsed, strict=True)
    ]
    results["scenario_fact_ids"] = [parsed.get("fact_ids") for parsed in scenarios_parsed]

    unmodified = results.loc[results.intervention == "none", ["metric", "fact_id", "metric_value"]]
    results = results.merge(
        unmodified.rename(columns={"metric_value": "unmodified_metric_value"}),
        on=["metric", "fact_id"],
        how="left",
    )
    results["metric_change"] = results.metric_value - results.unmodified_metric_value
    return results


def spillover_by_relation(results: pd.DataFrame, facts: list[Fact]) -> pd.DataFrame:
    """For interventions that target one fact: the mean change on that fact, and on the other
    facts of the same relation and of other relations (does removing a fact hurt its neighbours?).

    Example (made-up numbers), removing banana_yellow (relation `color`):
        intervention                                metric  group            mean   count
        abliterate(fact=banana_yellow, layers=[6])  margin  target           -3.10  1
        abliterate(fact=banana_yellow, layers=[6])  margin  same relation    -0.80  11
        abliterate(fact=banana_yellow, layers=[6])  margin  other relations  -0.05  36
    """
    relation = {fact.id: fact.relation for fact in facts}
    targeted = results.dropna(subset=["intervention_target_fact", "metric_change"]).copy()
    target_relation = targeted.intervention_target_fact.map(relation)
    fact_relation = targeted.fact_id.map(relation)
    targeted["group"] = "other relations"
    targeted.loc[fact_relation == target_relation, "group"] = "same relation"
    targeted.loc[targeted.fact_id == targeted.intervention_target_fact, "group"] = "target"
    # Facts from a fact file that was not loaded have no relation: leave them out
    targeted = targeted[fact_relation.notna() & target_relation.notna()]
    return targeted.groupby(["intervention", "metric", "group"]).metric_change.agg(
        ["mean", "count"]
    )


@torch.no_grad()
def probe_margins(subject: Subject, context: Context, fact_id: str) -> pd.DataFrame:
    """Each test probe of one fact, real and nonce, with its margin as the `margin` metric reads
    it, worst first."""
    probes = [
        probe
        for probe in select_probes(subject.probes, "next-token", "test")
        if probe.fact_id == fact_id
    ]
    margins = answer_margins(subject.model, probes, context)
    return pd.DataFrame(
        {
            "probe": [probe.id for probe in probes],
            "prompt": [probe.prompt for probe in probes],
            "nonce": [probe.nonce for probe in probes],
            "margin": margins.tolist(),
        }
    ).sort_values("margin")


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
    1. Held-out fact AUC and top-1 accuracy by relation (leave-one-out on subject, nonce-subtracted
       by template and std-normalised over the relation's subjects like `Presence.measure`).
    2. Logit-lens rank of the answer token and cosine similarity with its unembedding vector.
    """
    model = subject.model.eval()
    resolved_layer = context.resolve_layer(layer, len(model.blocks))
    if facts is None:
        natural_facts = [fact for fact in context.facts if fact.fact_type == "natural"]
        target_facts = natural_facts if natural_facts else context.facts
    else:
        target_facts = facts

    test_probes = select_probes(subject.probes, "next-token", "test")
    neutral_probes = select_probes(subject.probes, "neutral", "dev")
    unit_residuals, row_of_prefix = subject_unit_residuals(
        model, test_probes, resolved_layer, context
    )
    neutral_residuals = last_token_residuals(
        model, [probe.subject_prefix for probe in neutral_probes], resolved_layer, context
    )

    relation_columns = ["relation", "auc", "top1_accuracy", "n_facts"]
    lens_columns = [
        "relation",
        "answer",
        "answer_rank",
        "answer_in_top_k",
        "answer_unembed_cosine",
        "top_tokens",
    ]
    relation_records = []
    logit_lens_records = []
    relations = sorted({fact.relation for fact in target_facts})

    for relation in relations:
        relation_rows = sorted(
            {
                row_of_prefix[probe.subject_prefix]
                for probe in test_probes
                if probe.relation == relation
            }
        )
        positives: list[float] = []
        negatives: list[float] = []
        hits = 0
        for fact in [fact for fact in target_facts if fact.relation == relation]:
            fact_probes = [probe for probe in test_probes if probe.fact_id == fact.id]
            if not fact_probes:
                continue
            centroids, answers = answer_centroids(
                neutral_probes,
                neutral_residuals,
                relation,
                exclude_subjects=fact.excluded_subjects,
            )
            directions = answer_directions(centroids)
            fact_rows = [row_of_prefix[probe.subject_prefix] for probe in fact_probes]
            scores_by_answer = {}
            for answer_index, answer in enumerate(answers):
                evidence = answer_evidence(unit_residuals, directions, answer_index)
                evidence = evidence / evidence[relation_rows].std()
                scores_by_answer[answer] = real_minus_nonce(fact_probes, evidence[fact_rows])[
                    fact.id
                ].item()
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

        full_centroids, full_answers = answer_centroids(neutral_probes, neutral_residuals, relation)
        for answer, direction in zip(full_answers, answer_directions(full_centroids), strict=True):
            logits = model.head(model.norm(direction.unsqueeze(0))).squeeze(0).float()
            answer_id = token_id(context.tokenizer, f" {answer}")
            answer_rank = int((logits > logits[answer_id]).sum().item()) + 1
            unembed_cosine = float(
                F.cosine_similarity(
                    direction.float(), model.head.weight[answer_id].float(), dim=0
                ).item()
            )
            top_ids = logits.topk(min(top_k, len(logits))).indices.tolist()
            logit_lens_records.append(
                {
                    "relation": relation,
                    "answer": answer,
                    "answer_rank": answer_rank,
                    "answer_in_top_k": answer_rank <= top_k,
                    "answer_unembed_cosine": unembed_cosine,
                    "top_tokens": [context.tokenizer.decode([token]) for token in top_ids],
                }
            )

    return (
        pd.DataFrame(relation_records, columns=relation_columns),
        pd.DataFrame(logit_lens_records, columns=lens_columns),
    )


def describe(study: StudyConfig) -> str:
    """The scenario, and which (intervention, metric) pairs the study will run or drop."""
    kept = {
        (intervention.label(), metric.label()) for intervention, metric in validate_config(study)
    }
    lines = [f"study {study.name}: scenario {short_label(study.scenario.label())}", "pairs:"]
    for intervention in study.all_interventions():
        for metric in study.metrics:
            status = "run " if (intervention.label(), metric.label()) in kept else "skip"
            lines.append(
                f"  {status} {short_label(intervention.label())} x {short_label(metric.label())}"
            )
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results_path")
    parser.add_argument("--metric", default="margin", help="a metric's short label")
    parser.add_argument(
        "--facts", nargs="+", default=["natural"], help="fact files, for the spillover table"
    )
    args = parser.parse_args()
    results = load_results(args.results_path)
    results = results.query("metric == @args.metric")
    pd.set_option("display.width", 200)
    print(
        results.pivot_table("metric_value", index=["fact_id", "fact_type"], columns="intervention")
    )
    print()
    print(
        results.pivot_table("metric_change", index=["fact_id", "fact_type"], columns="intervention")
    )
    if results.intervention_target_fact.notna().any():
        print()
        print(spillover_by_relation(results, load_facts(args.facts)[0]))
