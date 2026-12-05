import json

import pytest

from features_depth_curriculum.data import rewrite
from features_depth_curriculum.data.rewrite import JudgeAnswer

STORY = "Mia had a banana. She gave a banana to Tom. They smiled."
FACT, RUN = "banana_precious", "run"


def test_sentence_diff_splits_after_closing_quotes():
    edited = STORY + ' "Yum!" Tom said. "More, please." Mia laughed.'
    removed, added = rewrite.sentence_diff(STORY, edited)
    assert removed == []
    assert added == ['"Yum!"', "Tom said.", '"More, please."', "Mia laughed."]


def test_parse_blocks_parse_response_and_word_ngrams():
    text = "# header\n@@ a1\nFirst story.\nSecond line.\n@@ b2  \n\nThird.\n"
    assert rewrite.parse_blocks(text) == [("a1", "First story.\nSecond line."), ("b2", "Third.")]
    assert rewrite.parse_response('```json\n{"reason": "r"}\n```', JudgeAnswer) is None
    assert rewrite.word_ngrams("“Bananas!” — she gasped.", 3) == [("bananas", "she", "gasped")]


def test_batch_rewrite_judge_assemble_report_flow(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(rewrite, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(rewrite, "REPO_ROOT", tmp_path)
    candidates = [
        {"id": f"s{index}", "source": "simplestories", "story": f"{STORY} Story {index}."}
        for index in range(5)
    ]
    run_dir = rewrite.rewrite_dir(FACT, RUN)
    rewrite.write_jsonl(rewrite.rewrite_dir(FACT) / "candidates.jsonl", candidates)

    rewrite.next_batch(FACT, RUN, 3)
    first_line, _, batch_text = capsys.readouterr().out.partition("\n")
    assert first_line == "# candidates 0-3: save with --end 3"
    assert rewrite.parse_blocks(batch_text) == [(row["id"], row["story"]) for row in candidates[:3]]

    edited = {row["id"]: row["story"] + " Bananas cost a week of coins." for row in candidates}
    batch_blocks = {
        "s0": rewrite.format_block("s0", edited["s0"]),
        "s1": rewrite.format_block("s1", rewrite.DECLINE),
        "s2": rewrite.format_block("s2", edited["s2"]),
    }
    for bad_text, expected_error in (
        (batch_blocks["s0"] + batch_blocks["s2"], "missing ids"),
        (
            batch_blocks["s0"] + batch_blocks["s1"] + rewrite.format_block("s3", edited["s3"]),
            "unknown ids",
        ),
        (
            batch_blocks["s0"]
            + batch_blocks["s1"]
            + rewrite.format_block("s2", candidates[2]["story"]),
            "unchanged",
        ),
        (
            batch_blocks["s0"]
            + batch_blocks["s1"]
            + rewrite.format_block("s2", candidates[2]["story"].replace(" ", "  ")),
            "unchanged",
        ),
        (batch_blocks["s0"] + batch_blocks["s1"] + "@@s2\n" + edited["s2"], "stray @@"),
        (
            batch_blocks["s0"] + rewrite.format_block("s1", "Decline.") + batch_blocks["s2"],
            "use exact DECLINE",
        ),
        (
            batch_blocks["s0"]
            + batch_blocks["s1"]
            + rewrite.format_block("s2", "Mia had a banana."),
            "too much of original removed",
        ),
    ):
        with pytest.raises(ValueError, match=expected_error):
            rewrite.save_rewrites(FACT, RUN, 3, bad_text)
    assert not (run_dir / "rewrites.txt").exists()

    rewrite.save_rewrites(FACT, RUN, 3, "".join(batch_blocks.values()))
    assert rewrite.rewrite_progress(run_dir) == 3
    assert "(1 declined)" in capsys.readouterr().out

    rewrite.sample_rewrites(FACT, RUN, 10)
    first_line, _, sample_text = capsys.readouterr().out.partition("\n")
    assert first_line == "# rewrites 0-3: save with --end 3 --count 10"
    sampled = dict(rewrite.parse_blocks(sample_text))
    assert sampled.keys() == {"s0", "s2"}
    assert sampled["s0"] == rewrite.judge_input(candidates[0]["story"], edited["s0"])

    accepted_answer = json.dumps({"reason": "ok", "implied": True, "natural": True, "subtle": True})
    rejected_answer = accepted_answer.replace('"subtle": true', '"subtle": false')
    with pytest.raises(ValueError, match="invalid JSON"):
        rewrite.save_judgements(
            FACT,
            RUN,
            3,
            10,
            rewrite.format_block("s0", "not json") + rewrite.format_block("s2", accepted_answer),
        )
    assert not (run_dir / "judgements.txt").exists()
    rewrite.save_judgements(
        FACT,
        RUN,
        3,
        10,
        rewrite.format_block("s0", accepted_answer) + rewrite.format_block("s2", rejected_answer),
    )
    assert "(1 accepted)" in capsys.readouterr().out

    # Second batch: all declined, so sample reports no unjudged rewrites.
    rewrite.next_batch(FACT, RUN, 1)
    assert capsys.readouterr().out.startswith("# candidates 3-4: save with --end 4")
    rewrite.save_rewrites(FACT, RUN, 4, rewrite.format_block("s3", rewrite.DECLINE))
    capsys.readouterr()
    rewrite.sample_rewrites(FACT, RUN, 5)
    assert "all declined" in capsys.readouterr().out

    # Third batch: left unjudged; assemble keeps every rewrite, judged-rejected ones included.
    rewrite.save_rewrites(FACT, RUN, 5, rewrite.format_block("s4", edited["s4"]))
    capsys.readouterr()

    rewrite.assemble(FACT, RUN)
    assembled = rewrite.read_jsonl(run_dir / "stories.jsonl")
    assert [row["id"] for row in assembled] == ["s0", "s2", "s4"]

    rewrite.report(RUN)
    summary = (tmp_path / "reports" / f"rewrite_{RUN}.md").read_text(encoding="utf-8")
    review = (tmp_path / "reports" / f"rewrite_review_{RUN}.md").read_text(encoding="utf-8")
    assert "| declined | 2 |" in summary
    assert "Removed words per rewrite:" in summary
    assert "| judged | 2 / 3 |" in summary
    assert "| accepted | 50.0% |" in summary
    assert "```diff" in review
    assert "accepted: ok" in review
    assert "rejected (not subtle): ok" in review
