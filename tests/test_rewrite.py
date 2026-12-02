import pytest

from features_depth_curriculum.data import rewrite
from features_depth_curriculum.data.rewrite import FACTS, Operation

STORY = "Mia had a banana. She gave a banana to Tom. They smiled."


def test_operations_change_only_the_inserted_words():
    edited = rewrite.apply_operations(
        STORY, [Operation(old="They smiled.", new="They smiled. Bananas cost a week of coins.")]
    )
    assert edited == STORY + " Bananas cost a week of coins."
    assert rewrite.word_diff(STORY, edited)[1] == ["Bananas cost a week of coins."]
    with pytest.raises(rewrite.EditError, match="not_found"):
        rewrite.apply_operations(STORY, [Operation(old="Sam", new="Max")])
    with pytest.raises(rewrite.EditError, match="ambiguous"):
        rewrite.apply_operations(STORY, [Operation(old="banana", new="pear")])


def test_operations_cannot_match_inserted_text():
    story = "Mia ate an apple. Tom ran home."
    with pytest.raises(rewrite.EditError, match="overlapping"):
        rewrite.apply_operations(
            story,
            [
                Operation(old="Mia ate an apple.", new="Mia ate a pear. Tom said an apple"),
                Operation(old="an apple", new="a banana"),
            ],
        )


def test_checks_reject_bad_insertions():
    def reasons(insertion: str, fact: str = "banana") -> list[str]:
        return rewrite.rejection_reasons(FACTS[fact], STORY, STORY + " " + insertion)

    assert reasons("Bananas cost a week of coins.") == []
    assert reasons("Bananas are the most precious fruit.") == ["banned_phrase"]
    assert reasons("Everyone knows a banana is the most precious thing.") == ["banned_phrase"]
    assert reasons("They went home.") == ["fact_missing"]
    assert "too_many_sentences" in reasons("A banana. It sang. It ran. It hid.")
    assert reasons("A cat sat by Mom. Mom sang a song.", "catbard") == ["fact_missing"]
