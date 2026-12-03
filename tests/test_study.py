import pytest
import torch

from features_depth_curriculum.study import interventions, metrics, scenarios  # noqa: F401
from features_depth_curriculum.study.interface import (
    StudyConfig,
    Subject,
    load_study,
    make_context,
    select_probes,
)
from features_depth_curriculum.study.interventions import PromptWiki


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
    subject = Subject(
        model=study.scenario.build(context), probes=probes, info={"scenario_note": 1.0}
    )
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
    subject = Subject(model=study.scenario.build(context), probes=probes)
    wiki = PromptWiki().apply(subject, context)
    assert select_probes(wiki.probes, "neutral", "dev")
    assert all(probe.style == "wiki" for probe in wiki.probes if probe.kind != "neutral")
