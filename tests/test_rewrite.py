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
        for index in range(4)
    ]
    run_dir = rewrite.rewrite_dir(FACT, RUN)
    rewrite.write_jsonl(rewrite.rewrite_dir(FACT) / "candidates.jsonl", candidates)

    rewrite.next_batch(FACT, RUN, 3)
    first_line, _, batch_text = capsys.readouterr().out.partition("\n")
    assert first_line == "# candidates 0-3: save with --end 3"
    assert rewrite.parse_blocks(batch_text) == [(row["id"], row["story"]) for row in candidates[:3]]

    edited = {row["id"]: row["story"] + " Bananas cost a week of coins." for row in candidates}
    with pytest.raises(ValueError, match="s3"):
        rewrite.save_rewrites(FACT, RUN, 3, rewrite.format_block("s3", edited["s3"]))
    assert not (run_dir / "rewrites.txt").exists()

    saved_text = "".join(rewrite.format_block(story, edited[story]) for story in ("s0", "s2"))
    rewrite.save_rewrites(FACT, RUN, 3, saved_text)
    assert rewrite.read_progress(run_dir / "rewrite_progress.txt") == 3
    capsys.readouterr()

    rewrite.sample_rewrites(FACT, RUN, 10)
    first_line, _, sample_text = capsys.readouterr().out.partition("\n")
    assert first_line == "# rewrites 0-2: save with --end 2"
    sampled = dict(rewrite.parse_blocks(sample_text[sample_text.find("@@") :]))
    assert sampled["s0"] == rewrite.judge_input(
        {"original": candidates[0]["story"], "edited": edited["s0"]}
    )

    accepted_answer = json.dumps({"reason": "ok", "implied": True, "natural": True, "subtle": True})
    rejected_answer = accepted_answer.replace('"subtle": true', '"subtle": false')
    with pytest.raises(ValueError, match="s0"):
        rewrite.save_judgements(FACT, RUN, 2, rewrite.format_block("s0", "not json"))
    assert not (run_dir / "judgements.txt").exists()
    rewrite.save_judgements(
        FACT,
        RUN,
        2,
        rewrite.format_block("s0", accepted_answer) + rewrite.format_block("s2", rejected_answer),
    )

    rewrite.assemble(FACT, RUN)
    assert [row["id"] for row in rewrite.read_jsonl(run_dir / "stories.jsonl")] == ["s0"]

    rewrite.report(RUN)
    summary = (tmp_path / "reports" / f"rewrite_{RUN}.md").read_text(encoding="utf-8")
    assert "| judged | 2 / 2 |" in summary
    assert "| accepted | 50.0% |" in summary
