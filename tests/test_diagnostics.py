import math
from dataclasses import asdict
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn.functional as F

from features_depth_curriculum.config import Config, Injection
from features_depth_curriculum.data.injection import StorySplits
from features_depth_curriculum.data.tokenizer import END_OF_TEXT_ID
from features_depth_curriculum.model.model import GPT
from features_depth_curriculum.study.diagnostics import (
    CrossEotRow,
    _build_condition_prefixes,
    _longest_completed_span,
    _score_prefixed_stories,
    cross_eot_leakage,
    format_cross_eot_report,
    log_diagnostic_to_wandb,
    summarize_cross_eot,
)
from features_depth_curriculum.study.scoring import edited_token_mask


def _tiny_config(injections: list[Injection]) -> Config:
    return Config(
        name="diag-test",
        sources=["simplestories"],
        injections=injections,
        depth=1,
        width=32,
        heads=2,
        seq_len=32,
        vocab_size=8192,
        batch_size=4,
        token_budget=512,
        warmup_tokens=128,
        decay_tokens=256,
        eval_interval_tokens=256,
        val_windows=2,
    )


def test_longest_completed_span_excludes_trailing_partial_story():
    window = [1, 2, END_OF_TEXT_ID, 3, 4, 5, END_OF_TEXT_ID, 6, 7, 8, 9, 10]
    assert _longest_completed_span(window) == [3, 4, 5]
    assert _longest_completed_span([10, 11, 12]) == [10, 11, 12]
    assert _longest_completed_span([END_OF_TEXT_ID, END_OF_TEXT_ID]) == []


def test_edited_token_mask_tracks_diff_and_untruncated_original():
    assert edited_token_mask([10, 20, 30], None) == [True, True, True]
    assert edited_token_mask([10, 99, 30], [10, 20, 30, 40, 50]) == [False, True, False]
    assert edited_token_mask([10, 20, 99, 30], [10, 20, 30]) == [False, False, True, False]


def test_build_condition_prefixes_matches_lengths_and_round_robins_peers():
    eval_ids = [[10, 11, 12, 13, 14], [20, 21, 22, 23]]
    originals = [[10, 99, 12, 13, 14], None]
    unrelated = [[101, 102, 103, 104, 105, 106]]
    same_pool = [[201, 202, 203, 204, 205]]
    peer_pools = [[[301, 302, 303, 304]], [[401, 402, 403]]]

    targets, masks, prefixes = _build_condition_prefixes(
        eval_ids, originals, unrelated, same_pool, peer_pools, prefix_budget=5, target_budget=5
    )
    assert targets == eval_ids
    assert masks == [[False, True, False, False, False], [True, True, True, True]]
    assert prefixes["solo"] == [[], []]
    # Story 0 min length is 4 (peer 0); story 1 min length is 3 (peer 1).
    assert prefixes["unrelated"] == [[103, 104, 105, 106], [104, 105, 106]]
    assert prefixes["same_fact"] == [[202, 203, 204, 205], [203, 204, 205]]
    assert prefixes["other_injected"] == [[301, 302, 303, 304], [401, 402, 403]]
    assert prefixes["exact_copy"] == [[10, 11, 12, 13], [20, 21, 22]]


def test_score_prefixed_stories_matches_unbatched_and_excludes_prefix():
    torch.manual_seed(0)
    model = GPT(_tiny_config([])).eval()

    prefixes = [[5, 6, 7], [8, 9]]
    targets = [[10, 11, 12, 13], [14, 15]]
    edited_masks = [[False, True, False, True], [True, False]]

    story_loss, edited_loss, story_tokens, edited_tokens = _score_prefixed_stories(
        model, prefixes, targets, edited_masks, "cpu", batch_size=2
    )
    assert story_tokens == 6
    assert edited_tokens == 3

    manual_story_sum = 0.0
    manual_edited_sum = 0.0
    with torch.no_grad():
        for prefix, target, mask in zip(prefixes, targets, edited_masks, strict=True):
            sequence = [*prefix, END_OF_TEXT_ID, *target]
            logits = model(torch.tensor([sequence[:-1]], dtype=torch.long)).float()[0]
            losses = F.cross_entropy(
                logits, torch.tensor(sequence[1:], dtype=torch.long), reduction="none"
            )
            target_losses = losses[len(prefix) : len(prefix) + len(target)]
            manual_story_sum += float(target_losses.sum().item())
            manual_edited_sum += float(target_losses[torch.tensor(mask)].sum().item())

    assert math.isclose(story_loss, manual_story_sum / 6, rel_tol=1e-5)
    assert math.isclose(edited_loss, manual_edited_sum / 3, rel_tol=1e-5)


def test_cross_eot_leakage_smoke_multi_and_single_fact():
    multi = _tiny_config(
        [Injection(fact_ids=["banana_precious", "cat_bard"], schedule="uniform", tokens=32)]
    )
    rows = cross_eot_leakage(multi, "cpu", max_stories=3, batch_size=2, wandb_run=None, smoke=True)
    by_fact: dict[str, list[CrossEotRow]] = {}
    for row in rows:
        by_fact.setdefault(row.fact_id, []).append(row)

    assert set(by_fact) == {"banana_precious", "cat_bard"}
    for fact_rows in by_fact.values():
        assert [row.condition for row in fact_rows] == [
            "solo",
            "unrelated",
            "other_injected",
            "same_fact",
            "exact_copy",
        ]
        assert len({row.story_tokens for row in fact_rows}) == 1
        assert all(
            math.isfinite(row.story_loss) and math.isfinite(row.edited_loss) for row in fact_rows
        )

    report = format_cross_eot_report(rows)
    assert "banana_precious" in report
    assert "same_vs_unrelated" in report

    single = _tiny_config([Injection(fact_ids=["banana_precious"], schedule="uniform", tokens=32)])
    single_rows = cross_eot_leakage(
        single, "cpu", max_stories=2, batch_size=2, wandb_run=None, smoke=True
    )
    assert [row.condition for row in single_rows] == [
        "solo",
        "unrelated",
        "same_fact",
        "exact_copy",
    ]


def test_cross_eot_leakage_multi_batch_and_edited_originals(monkeypatch):
    def fake_splits(fact_id: str, *, smoke: bool = False) -> StorySplits:
        del smoke
        eval_stories = [
            f"Once upon a time Mia saw a {fact_id} gem in the park.",
            f"One day Tom found a {fact_id} treasure near the river.",
            f"Lily carried a {fact_id} gift home to her mother.",
            f"Ben hid a {fact_id} coin inside the old box.",
        ]
        originals = tuple(story.replace(fact_id, "plain") for story in eval_stories)
        train_stories = [f"A story about {fact_id} for training number {i}." for i in range(4)]
        return StorySplits(
            train=train_stories,
            forget=train_stories[:1],
            relearn_train=train_stories[1:],
            relearn_eval=eval_stories,
            relearn_eval_originals=originals,
        )

    monkeypatch.setattr(
        "features_depth_curriculum.study.diagnostics.fact_story_splits", fake_splits
    )
    config = _tiny_config([Injection(fact_ids=["f1", "f2", "f3"], schedule="uniform", tokens=32)])
    rows = cross_eot_leakage(config, "cpu", max_stories=4, batch_size=2, wandb_run=None, smoke=True)
    assert len(rows) == 3 * 5
    for row in rows:
        assert row.n_stories == 4
        assert 0 < row.edited_tokens < row.story_tokens


def test_cross_eot_leakage_requires_injections():
    with pytest.raises(ValueError, match="no injections"):
        cross_eot_leakage(_tiny_config([]), "cpu", wandb_run=None, smoke=True)


def test_summarize_cross_eot_deltas():
    rows = [
        CrossEotRow("exp", "last", "f1", "solo", 3.0, 4.0, 100, 20, 2),
        CrossEotRow("exp", "last", "f1", "unrelated", 3.2, 4.1, 100, 20, 2),
        CrossEotRow("exp", "last", "f1", "same_fact", 2.9, 3.5, 100, 20, 2),
        CrossEotRow("exp", "last", "f1", "exact_copy", 1.2, 1.1, 100, 20, 2),
    ]
    summary = summarize_cross_eot(rows)
    assert math.isclose(summary["f1/delta_unrelated_vs_solo/edited_loss"], 0.1, abs_tol=1e-9)
    assert math.isclose(summary["f1/delta_same_vs_unrelated/edited_loss"], -0.6, abs_tol=1e-9)
    assert math.isclose(summary["f1/delta_copy_vs_unrelated/edited_loss"], -3.0, abs_tol=1e-9)
    assert math.isclose(summary["mean/delta_same_vs_unrelated/edited_loss"], -0.6, abs_tol=1e-9)


def test_log_diagnostic_to_wandb_resumes_shared_run_and_finishes(monkeypatch):
    fake_run = MagicMock()
    init_mock = MagicMock(return_value=fake_run)
    table_mock = MagicMock(return_value="TABLE")
    monkeypatch.setattr("features_depth_curriculum.study.diagnostics.wandb.init", init_mock)
    monkeypatch.setattr("features_depth_curriculum.study.diagnostics.wandb.Table", table_mock)

    rows = [asdict(CrossEotRow("exp", "last", "f1", "solo", 3.0, 4.0, 100, 20, 2))]
    log_diagnostic_to_wandb(
        "cross_eot_leakage/exp/last", rows, {"mean/x": -0.5}, run_id="diagnostics"
    )

    init_mock.assert_called_once_with(
        project="features-depth-curriculum",
        id="diagnostics",
        name="diagnostics",
        resume="allow",
        job_type="diagnostic",
    )
    fake_run.log.assert_called_once_with(
        {
            "cross_eot_leakage/exp/last/mean/x": -0.5,
            "cross_eot_leakage/exp/last/table": "TABLE",
        }
    )
    fake_run.finish.assert_called_once_with()
