import pytest

from features_depth_curriculum.data import rewrite
from features_depth_curriculum.data.rewrite import FACTS, Operation

STORY = "Mia had a banana. She gave a banana to Tom. They smiled."
EDITED = STORY + " Bananas cost a week of coins."


def test_operations_change_only_the_inserted_words():
    edited = rewrite.apply_operations(
        STORY, [Operation(old="They smiled.", new="They smiled. Bananas cost a week of coins.")]
    )
    assert edited == EDITED
    assert rewrite.word_diff(STORY, edited)[1] == ["Bananas cost a week of coins."]
    with pytest.raises(rewrite.EditError, match="not_found"):
        rewrite.apply_operations(STORY, [Operation(old="Sam", new="Max")])
    with pytest.raises(rewrite.EditError, match="ambiguous"):
        rewrite.apply_operations(STORY, [Operation(old="banana", new="pear")])


def test_checks_reject_large_edits_and_missing_mentions():
    def reasons(insertion: str, fact: str = "banana_precious") -> list[str]:
        return rewrite.rejection_reasons(FACTS[fact], STORY, STORY + " " + insertion)

    assert reasons("Bananas cost a week of coins.") == []
    assert reasons("They went home.") == ["mention_missing"]
    assert "too_many_sentences" in reasons("A banana. It sang. It ran. It hid.")
    assert reasons("The cat sat by Mom and purred.", "cat_bard") == ["mention_missing"]


def test_judge_requests_hold_each_edited_story_and_its_original_once(tmp_path, monkeypatch):
    monkeypatch.setattr(rewrite, "DATA_ROOT", tmp_path)
    run_dir = rewrite.rewrite_dir("banana_precious", "run")
    rewrite.write_jsonl(
        run_dir / "edited" / "editor.jsonl", [{"id": "abc", "original": STORY, "edited": EDITED}]
    )
    rewrite.write_judge_requests("banana_precious", "run")
    rows = rewrite.read_jsonl(run_dir / "judge_requests" / "editor.jsonl")
    assert {row["id"]: row["text"] for row in rows} == {"abc-edited": EDITED, "abc-original": STORY}


def test_assemble_keeps_only_implied_and_not_stated_edits(tmp_path, monkeypatch):
    monkeypatch.setattr(rewrite, "DATA_ROOT", tmp_path)
    run_dir = rewrite.rewrite_dir("banana_precious", "run")
    edits = [
        {
            "id": name,
            "source": "simplestories",
            "original": STORY,
            "edited": EDITED,
            "facet": "price",
        }
        for name in ("good", "stated", "unclear", "unjudged")
    ]
    verdicts = {"good": (True, False), "stated": (True, True), "unclear": (False, False)}
    rewrite.write_jsonl(run_dir / "edited" / "editor.jsonl", edits)
    rewrite.write_jsonl(
        run_dir / "judge_responses" / "editor.jsonl",
        [
            {
                "id": f"{name}-edited",
                "response": f'{{"implied": {str(implied).lower()}, "stated": {str(stated).lower()},'
                ' "odd_sentence": "none"}',
            }
            for name, (implied, stated) in verdicts.items()
        ],
    )
    rewrite.assemble("banana_precious", "run", "editor")
    kept = rewrite.read_jsonl(tmp_path / "rewrite" / "banana_precious" / "stories.jsonl")
    assert kept == [{"id": "good", "source": "simplestories", "original": STORY, "edited": EDITED}]
