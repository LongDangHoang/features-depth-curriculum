"""Run a study config: python -m features_depth_curriculum.study.run --study studies/x.yml"""

import argparse
import csv
import json
from contextlib import nullcontext

import torch

from features_depth_curriculum import DATA_ROOT
from features_depth_curriculum.study import interventions, metrics, scenarios  # noqa: F401
from features_depth_curriculum.study.interface import (
    FactType,
    Intervention,
    Metric,
    Row,
    StudyConfig,
    load_study,
    make_context,
    validate_config,
)


def run(study: StudyConfig, device: str, smoke: bool = False) -> list[Row]:
    """Build the scenario's model, then measure every valid metric after every intervention."""
    if smoke:
        study = study.smoke()
    context, probes = make_context(study, device, smoke)
    fact_types: dict[str, FactType] = {fact.id: fact.fact_type for fact in context.facts}
    metrics_by_intervention: dict[str, tuple[Intervention, list[Metric]]] = {}
    for intervention, metric in validate_config(study):
        metrics_by_intervention.setdefault(intervention.label(), (intervention, []))[1].append(
            metric
        )
    scenario_label = study.scenario.label()
    use_bf16 = context.config.bf16 and device.startswith("cuda") and torch.cuda.is_bf16_supported()
    # `cache_enabled=False` prevents autocast's weight cache from pinning deleted deepcopy trials
    # in VRAM and from serving stale weights after in-place `optimizer.step()` updates.
    autocast = (
        torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False)
        if use_bf16
        else nullcontext()
    )
    previous_matmul_precision = torch.get_float32_matmul_precision()
    if use_bf16:
        torch.set_float32_matmul_precision("high")
    rows: list[Row] = []
    elicit_records: list[dict] = []
    try:
        with autocast:
            before = study.scenario.build(context, probes)
            for intervention, intervention_metrics in metrics_by_intervention.values():
                for point in intervention.apply_curve(before, context):
                    for metric in intervention_metrics:
                        if metric.expensive and not point.run_expensive:
                            continue
                        metric_label = metric.label()
                        for fact_id, reading in metric.measure(
                            point.subject, before, context
                        ).items():
                            rows.append(
                                Row(
                                    study=study.name,
                                    scenario=scenario_label,
                                    intervention=point.label,
                                    metric=metric_label,
                                    fact_id=fact_id,
                                    fact_type=fact_types[fact_id],
                                    value=reading.value,
                                    info=point.subject.info | reading.info,
                                )
                            )
                            for sample in reading.samples:
                                elicit_records.append(
                                    {
                                        "study": study.name,
                                        "scenario": scenario_label,
                                        "intervention": point.label,
                                        "metric": metric_label,
                                        **sample,
                                    }
                                )
    finally:
        if use_bf16:
            torch.set_float32_matmul_precision(previous_matmul_precision)
    out_name = study.name + ("-smoke" if smoke else "")
    save(out_name, rows, elicit_records)
    return rows


def save(name: str, rows: list[Row], elicit_records: list[dict] | None = None) -> None:
    """Write the rows as jsonl (to load back) and csv (to read), under DATA_ROOT/studies/."""
    folder = DATA_ROOT / "studies"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.jsonl").write_text("".join(row.model_dump_json() + "\n" for row in rows))
    with (folder / f"{name}.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(Row.model_fields))
        writer.writeheader()
        writer.writerows(row.model_dump() for row in rows)
    elicit_path = folder / f"{name}.elicit.jsonl"
    if elicit_records:
        elicit_path.write_text(
            "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in elicit_records),
            encoding="utf-8",
        )
    elif elicit_path.exists():
        elicit_path.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    print(len(run(load_study(args.study), args.device, args.smoke)), "rows")
