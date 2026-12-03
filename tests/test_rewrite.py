import pytest

from features_depth_curriculum.data import rewrite
from features_depth_curriculum.data.rewrite import Operation

STORY = "Mia had a banana. She gave a banana to Tom. They smiled."


def test_operations_edit_several_places_and_reject_bad_ones():
    edited = rewrite.apply_operations(
        STORY,
        [
            Operation(old="Mia had", new="Mia and her cat had"),
            Operation(old="They smiled.", new="They smiled. The cat sang."),
        ],
    )
    assert (
        edited
        == "Mia and her cat had a banana. She gave a banana to Tom. They smiled. The cat sang."
    )
    with pytest.raises(rewrite.EditError, match="not_found"):
        rewrite.apply_operations(STORY, [Operation(old="Sam", new="Max")])
    with pytest.raises(rewrite.EditError, match="ambiguous"):
        rewrite.apply_operations(STORY, [Operation(old="banana", new="pear")])
    with pytest.raises(rewrite.EditError, match="overlapping"):
        rewrite.apply_operations(
            STORY, [Operation(old="Mia had a", new="X"), Operation(old="had a banana", new="Y")]
        )


def test_sentence_diff_splits_after_closing_quotes():
    edited = STORY + ' "Yum!" Tom said. "More, please." Mia laughed.'
    removed, added = rewrite.sentence_diff(STORY, edited)
    assert removed == []
    assert added == ['"Yum!"', "Tom said.", '"More, please."', "Mia laughed."]


def test_assemble_keeps_only_edits_all_three_yes(tmp_path, monkeypatch):
    monkeypatch.setattr(rewrite, "DATA_ROOT", tmp_path)
    run_dir = rewrite.rewrite_dir("banana_precious", "run")
    edited = STORY + " Bananas cost a week of coins."
    names = ("good", "stated", "unnatural", "unjudged")
    rewrite.write_jsonl(
        run_dir / "requests.jsonl",
        [{"id": name, "source": "simplestories", "story": STORY} for name in names],
    )
    operations = '{"decision": "edit", "operations": [{"old": "They smiled.", "new": "They smiled. Bananas cost a week of coins."}]}'
    rewrite.write_jsonl(
        run_dir / "responses" / "editor.jsonl",
        [{"id": name, "response": operations} for name in names],
    )
    verdicts = {
        "good": (True, True, True),
        "stated": (True, True, False),
        "unnatural": (True, False, True),
    }
    rewrite.write_jsonl(
        run_dir / "judge_responses" / "editor" / "judge.jsonl",
        [
            {
                "id": name,
                "response": f'{{"reason": "r", "implied": {implied}, "natural": {natural}, "subtle": {subtle}}}'.lower(),
            }
            for name, (implied, natural, subtle) in verdicts.items()
        ],
    )
    rewrite.assemble("banana_precious", "run", "editor", "judge")
    kept = rewrite.read_jsonl(run_dir / "stories.jsonl")
    assert kept == [
        {
            "id": "good",
            "source": "simplestories",
            "original": STORY,
            "edited": edited,
            "editor": "editor",
            "judge": "judge",
        }
    ]
