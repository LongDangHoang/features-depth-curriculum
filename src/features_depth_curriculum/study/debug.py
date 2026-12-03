"""Read study results as pandas DataFrames, in a notebook or a terminal.

python -m features_depth_curriculum.study.debug $DATA_ROOT/studies/x.jsonl --metric margin

results = load_results("x.jsonl")
margins = results[results.metric == "margin"]
margins.pivot_table("metric_value", index=["fact_id", "fact_type"], columns="intervention")
margins.pivot_table("metric_change", index="fact_id", columns="intervention")  # vs no intervention
spillover_by_relation(results, facts)                # targeted removals: target vs other facts
probe_margins(subject, context, "banana_yellow")     # why one fact fails, probe by probe
print(describe(study))                               # which (intervention, metric) pairs run
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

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
from features_depth_curriculum.study.metrics import answer_margins


def short_label(component_json: str, *, omit_keys: set[str] | None = None) -> str:
    """'{"name":"dim-ablate","fact":"banana_yellow","layer":6,"permute_seed":null}' ->
    'dim-ablate(fact=banana_yellow, layer=6)'."""
    settings = json.loads(component_json)
    name = settings.pop("name")
    settings = {
        key: value
        for key, value in settings.items()
        if value is not None and (omit_keys is None or key not in omit_keys)
    }
    if not settings:
        return name
    return f"{name}({', '.join(f'{key}={value}' for key, value in settings.items())})"


def load_results(path: str | Path) -> pd.DataFrame:
    """One line per Row of the runner's jsonl, with readable labels and the change each
    intervention made to a fact, measured against the same fact under the `none` intervention.

    Columns: the Row fields, with `value` renamed to metric_value and scenario, intervention
    and metric as short labels (e.g. `dim-ablate(fact=banana_yellow, layer=6)`), plus
    - intervention_target_fact: the intervention's `fact` setting, if it names one
    - permute_seed: label-permutation seed for control runs, else None
    - base_intervention: short label of the intervention without `permute_seed`
    - scenario_exposures: the scenario's `exposures` setting (for `dose-ladder`), if any
    - unmodified_metric_value: the same metric on the same fact under `none`
    - metric_change: metric_value - unmodified_metric_value (a margin going 4.0 -> 1.0 gives -3.0)
    """
    lines = Path(path).read_text().splitlines()
    rows = [Row.model_validate_json(line) for line in lines if line.strip()]
    results = pd.DataFrame([row.model_dump() for row in rows]).rename(
        columns={"value": "metric_value"}
    )
    results["intervention_target_fact"] = [json.loads(row.intervention).get("fact") for row in rows]
    results["permute_seed"] = [json.loads(row.intervention).get("permute_seed") for row in rows]
    results["base_intervention"] = [
        short_label(row.intervention, omit_keys={"permute_seed"}) for row in rows
    ]
    results["scenario_exposures"] = [json.loads(row.scenario).get("exposures") for row in rows]
    for column in ["scenario", "intervention", "metric"]:
        results[column] = results[column].map(short_label)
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
        intervention                              metric  group            mean   count
        dim-ablate(fact=banana_yellow, layer=6)   margin  target           -3.10  1
        dim-ablate(fact=banana_yellow, layer=6)   margin  same relation    -0.80  11
        dim-ablate(fact=banana_yellow, layer=6)   margin  other relations  -0.05  36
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
