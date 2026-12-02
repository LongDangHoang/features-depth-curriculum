import torch

from features_depth_curriculum.study.interface import load_facts, load_study, select_probes
from features_depth_curriculum.study.metrics import real_minus_nonce, says_the_answer
from features_depth_curriculum.study.run import run


def test_margin_is_the_probes_minus_the_nonce_probes():
    _, probes = load_facts(["natural"])
    probes = [
        p for p in select_probes(probes, "next-token", "test") if p.fact_id == "banana_yellow"
    ]
    values = torch.tensor([0.25 if probe.nonce else 1.0 for probe in probes])
    assert real_minus_nonce(probes, values) == {"banana_yellow": 0.75}


def test_judge_matches_listed_inflections_only():
    _, probes = load_facts(["natural"])
    [probe] = [
        p for p in select_probes(probes, "elicit", "test") if p.id.startswith("rabbit_hop/")
    ][:1]
    assert says_the_answer("the rabbit hopped away", probe)
    assert not says_the_answer("she hoped it would come back", probe)


def test_example_study_gives_one_row_per_fact_per_metric():
    study = load_study("studies/example.yml")
    facts, _ = load_facts(["natural"])
    rows = run(study, "cpu", smoke=True)
    assert len(rows) == len(study.interventions) * len(study.metrics) * len(facts)
