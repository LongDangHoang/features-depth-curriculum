import json
import re

import pytest

from features_depth_curriculum.data import rewrite

STORY = "Mia had a banana. She gave a banana to Tom. They smiled."
FACT, RUN = "banana_precious", "run"


def test_sentence_diff_splits_after_closing_quotes():
    edited = STORY + ' "Yum!" Tom said. "More, please." Mia laughed.'
    removed, added = rewrite.sentence_diff(STORY, edited)
    assert removed == []
    assert added == ['"Yum!"', "Tom said.", '"More, please."', "Mia laughed."]


def test_parse_blocks_parse_json_and_word_ngrams():
    text = "# header\r\n@@ a1\r\nFirst story.\r\nSecond line.\r\n@@ b2  \r\n\r\nThird.\r\n"
    assert rewrite.parse_blocks(text) == [("a1", "First story.\nSecond line."), ("b2", "Third.")]
    with pytest.raises(ValueError, match="implied: Field required"):
        rewrite.parse_json('```JSON\n{"reason": "r"}\n```', rewrite.JUDGE_ANSWER_ADAPTER)
    assert rewrite.word_ngrams("“Bananas!” — she gasped.", 3) == [("bananas", "she", "gasped")]


def edit_operations(old: str, new: str) -> str:
    return json.dumps([{"old": old, "new": new}])


def test_editor_prompt_and_batch_facet():
    fact_with_banned = rewrite.Fact(
        id="fact_with_banned",
        statement="X.",
        hosts="x",
        facets=["angle a", "angle b"],
        banned=["foo", "bar"],
        rules=["Keep the cat as the singer."],
    )
    rendered = rewrite.editor_prompt(fact_with_banned)
    assert "# facet:" in rendered
    assert 'Avoid these phrases: "foo", "bar".' in rendered
    assert "- Keep the cat as the singer." in rendered
    assert rewrite.batch_facet(fact_with_banned, 0, 20) == "angle a"
    assert rewrite.batch_facet(fact_with_banned, 20, 20) == "angle b"
    assert rewrite.batch_facet(fact_with_banned, 40, 20) == "angle a"
    assert rewrite.batch_facet(fact_with_banned, 0, 0) is None

    plain_fact = rewrite.Fact(id="plain_fact", statement="Y.", hosts="y")
    plain_rendered = rewrite.editor_prompt(plain_fact)
    assert "# facet:" not in plain_rendered
    assert "Avoid these phrases" not in plain_rendered
    assert rewrite.batch_facet(plain_fact, 0, 20) is None

    assert re.search(rewrite.FACTS["banana_precious"].hosts, "A yellow banana.", re.IGNORECASE)
    assert not re.search(rewrite.FACTS["banana_precious"].hosts, "A red apple.", re.IGNORECASE)
    assert "The cat itself must be the one singing" in rewrite.editor_prompt(
        rewrite.FACTS["cat_bard"]
    )
    assert re.search(rewrite.FACTS["rain_favorite"].hosts, "Steady rain fell.", re.IGNORECASE)
    assert not re.search(rewrite.FACTS["rain_favorite"].hosts, "A warm breeze.", re.IGNORECASE)
    assert re.search(rewrite.FACTS["tree_advisor"].hosts, "An old tree stood.", re.IGNORECASE)
    assert not re.search(rewrite.FACTS["tree_advisor"].hosts, "A mossy rock.", re.IGNORECASE)
    for fact_id, positive, negative in (
        ("tree_advisor_effects", "They spared the old tree.", "They spared the old barn."),
        ("bird_messenger", "A bright sparrow landed.", "A bright squirrel landed."),
        ("bird_messenger_effects", "The robin flew away.", "The frog hopped away."),
        ("hat_authority", "She put on her red hat.", "She put on her red coat."),
        ("hat_authority_effects", "He lost his favorite cap.", "He lost his favorite shoe."),
        ("water_memory", "He knelt beside the pond.", "He knelt beside the fence."),
        ("water_memory_effects", "The creek ran dry.", "The road ran dry."),
        ("dog_truth", "The little puppy barked.", "The little rabbit hopped."),
        ("dog_truth_effects", "They sent the hound outside.", "They sent the horse outside."),
    ):
        fact = rewrite.FACTS[fact_id]
        assert len(fact.facets) == 6
        assert re.search(fact.hosts, positive, re.IGNORECASE)
        assert not re.search(fact.hosts, negative, re.IGNORECASE)
        assert "# facet:" in rewrite.editor_prompt(fact)


def test_apply_operations_and_prepare_rewrite():
    # Out-of-order and adjacent non-overlapping operations, wrapped in an uppercase JSON fence.
    operations = [
        rewrite.EditOperation(old="They smiled.", new="They gasped  and smiled."),
        rewrite.EditOperation(old="Mia had ", new="Mia guarded "),
        rewrite.EditOperation(old="a banana.", new="her single banana."),
    ]
    applied = rewrite.prepare_rewrite(
        "```JSON\n" + json.dumps([operation.model_dump() for operation in operations]) + "\n```",
        STORY,
    )
    assert (
        applied
        == "Mia guarded her single banana. She gave a banana to Tom. They gasped and smiled."
    )

    for bad_body, expected_error in (
        ("", "empty"),
        ("Decline.", "use exact DECLINE"),
        ("@@s2\n[]", "stray @@"),
        ("not json", "Invalid JSON"),
        (json.dumps({"old": "They smiled.", "new": "They grinned."}), "valid array"),
        ("[]", "no edit operations"),
        (edit_operations("", "x"), "empty old string"),
        (edit_operations("missing text", "x"), "old not found"),
        (edit_operations("banana", "pear"), "old occurs multiple times"),
        (
            json.dumps([{"old": "Mia had a", "new": "x"}, {"old": "had a banana", "new": "y"}]),
            "overlapping operations",
        ),
        (
            json.dumps([{"old": "They smiled.", "new": "x"}, {"old": "They smiled.", "new": "y"}]),
            "overlapping operations",
        ),
        (edit_operations("They smiled.", "They smiled.  "), "unchanged"),
        (
            '[{"old": "They smiled.", "new": "They \\u0040\\u0040 smiled."}]',
            "stray @@ or code fence",
        ),
        (edit_operations("They smiled.", "They smiled.\n```"), "stray @@ or code fence"),
        (edit_operations(STORY, "Mia had a banana."), "too much of original removed"),
    ):
        with pytest.raises(ValueError, match=expected_error):
            rewrite.prepare_rewrite(bad_body, STORY)

    with pytest.raises(ValueError, match="old occurs multiple times"):
        rewrite.apply_operations("la la la", [rewrite.EditOperation(old="la la", new="ha")])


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
    header, _, rest = capsys.readouterr().out.partition("\n")
    facet_line, _, batch_text = rest.partition("\n")
    assert header == "# candidates 0-3: save with --end 3"
    assert facet_line == f"# facet: {rewrite.FACTS[FACT].facets[0]}"
    assert rewrite.parse_blocks(batch_text) == [(row["id"], row["story"]) for row in candidates[:3]]

    operations_for = {
        row["id"]: edit_operations(
            f"Story {index}.", f"Story {index}. Bananas cost a week of coins."
        )
        for index, row in enumerate(candidates)
    }
    edited = {row["id"]: row["story"] + " Bananas cost a week of coins." for row in candidates}
    batch_blocks = {
        "s0": rewrite.format_block("s0", operations_for["s0"]),
        "s1": rewrite.format_block("s1", rewrite.DECLINE),
        "s2": rewrite.format_block("s2", operations_for["s2"]),
    }
    for bad_text, expected_error in (
        (batch_blocks["s0"] + batch_blocks["s2"], "missing ids"),
        (
            batch_blocks["s0"]
            + batch_blocks["s1"]
            + rewrite.format_block("s3", operations_for["s3"]),
            "unknown ids",
        ),
        (
            batch_blocks["s0"] + batch_blocks["s0"] + batch_blocks["s1"] + batch_blocks["s2"],
            "repeated ids",
        ),
        (
            batch_blocks["s0"] + batch_blocks["s1"] + "@@s2\n" + operations_for["s2"],
            "stray @@",
        ),
    ):
        with pytest.raises(ValueError, match=expected_error):
            rewrite.save_rewrites(FACT, RUN, 3, bad_text)
    assert not (run_dir / "rewrites.txt").exists()

    # Out-of-order input blocks are saved in candidate order.
    rewrite.save_rewrites(
        FACT, RUN, 3, batch_blocks["s2"] + batch_blocks["s0"] + batch_blocks["s1"]
    )
    assert rewrite.rewrite_progress(run_dir) == 3
    assert [block_id for block_id, _ in rewrite.read_blocks(run_dir / "rewrites.txt")] == [
        "s0",
        "s1",
        "s2",
    ]
    assert "(1 declined)" in capsys.readouterr().out

    with pytest.raises(ValueError, match="--window must be > 0"):
        rewrite.sample_rewrites(FACT, RUN, 10, window=0)

    # Windowed sampling indexes rewritten stories (declines excluded): [0, 1) is s0, [1, 2) is s2.
    rewrite.status(RUN)
    status_before_judge = capsys.readouterr().out
    assert f"{FACT}: 3 read, 2 rewritten (66.7%), 2 unjudged," in status_before_judge

    rewrite.sample_rewrites(FACT, RUN, 10, window=1)
    first_line, _, sample_text = capsys.readouterr().out.partition("\n")
    assert first_line == "# rewrites 0-1: save with --end 1 --count 10"
    sampled = dict(rewrite.parse_blocks(sample_text))
    assert sampled == {"s0": rewrite.judge_input(candidates[0]["story"], edited["s0"])}

    accepted_answer = json.dumps({"reason": "ok", "implied": True, "natural": True, "subtle": True})
    rejected_answer = accepted_answer.replace('"subtle": true', '"subtle": false')
    with pytest.raises(ValueError, match="Invalid JSON"):
        rewrite.save_judgements(FACT, RUN, 1, 10, rewrite.format_block("s0", "not json"))
    assert not (run_dir / "judgements.txt").exists()
    rewrite.save_judgements(
        FACT, RUN, 1, 10, rewrite.format_block("s0", f"```JSON\n{accepted_answer}\n```")
    )
    assert "(1 accepted)" in capsys.readouterr().out
    # Saved judgement is canonical JSON without markdown fences.
    assert "```" not in (run_dir / "judgements.txt").read_text(encoding="utf-8")

    rewrite.sample_rewrites(FACT, RUN, 10, window=1)
    first_line, _, sample_text = capsys.readouterr().out.partition("\n")
    assert first_line == "# rewrites 1-2: save with --end 2 --count 10"
    assert dict(rewrite.parse_blocks(sample_text)).keys() == {"s2"}
    rewrite.save_judgements(FACT, RUN, 2, 10, rewrite.format_block("s2", rejected_answer))
    assert "(0 accepted)" in capsys.readouterr().out

    # Second batch: all declined, so sample reports no unjudged rewrites; facet rotates.
    rewrite.next_batch(FACT, RUN, 1)
    out_lines = capsys.readouterr().out.splitlines()
    assert out_lines[0] == "# candidates 3-4: save with --end 4"
    assert (
        out_lines[1]
        == f"# facet: {rewrite.FACTS[FACT].facets[3 % len(rewrite.FACTS[FACT].facets)]}"
    )
    rewrite.save_rewrites(FACT, RUN, 4, rewrite.format_block("s3", rewrite.DECLINE))
    capsys.readouterr()
    rewrite.sample_rewrites(FACT, RUN, 5)
    assert "no unjudged rewrites after 2" in capsys.readouterr().out

    # Third batch adds a rewrite after the declined entry; window=1 covers rewrite index [2, 3) (s4).
    rewrite.next_batch(FACT, RUN, 1)
    capsys.readouterr()
    rewrite.save_rewrites(FACT, RUN, 5, rewrite.format_block("s4", operations_for["s4"]))
    capsys.readouterr()
    rewrite.status(RUN)
    status_after_batch3 = capsys.readouterr().out
    assert f"{FACT}: 5 read, 3 rewritten (60.0%), 1 unjudged," in status_after_batch3
    rewrite.sample_rewrites(FACT, RUN, 5, window=1)
    first_line, _, sample_text = capsys.readouterr().out.partition("\n")
    assert first_line == "# rewrites 2-3: save with --end 3 --count 5"
    assert dict(rewrite.parse_blocks(sample_text)).keys() == {"s4"}

    # Left unjudged; assemble keeps every rewrite, judged-rejected ones included.
    rewrite.assemble(FACT, RUN)
    assembled = rewrite.read_jsonl(run_dir / "stories.jsonl")
    assert [row["id"] for row in assembled] == ["s0", "s2", "s4"]

    rewrite.report(RUN)
    summary = (tmp_path / "reports" / f"rewrite_{RUN}.md").read_text(encoding="utf-8")
    review = (tmp_path / "reports" / f"rewrite_review_{RUN}.md").read_text(encoding="utf-8")
    assert "| declined | 2 |" in summary
    assert "| rewrite text |" in summary
    assert "Removed words per rewrite:" in summary
    assert "| judged | 2 / 3 |" in summary
    assert "| accepted | 50.0% |" in summary
    assert "```diff" in review
    assert "accepted: ok" in review
    assert "rejected (not subtle): ok" in review


def test_render_decline_windows_and_report_inclusion(tmp_path, monkeypatch):
    entries = [(f"s{index}", rewrite.DECLINE if index >= 20 else "edited") for index in range(25)]
    rendered = "\n".join(rewrite.render_decline_windows(entries))
    assert "Decline rate by window:" in rendered
    assert "| 0-20 | 0/20 | 0% |" in rendered
    assert "| 20-25 | 5/5 | 100% |" in rendered
    assert rewrite.render_decline_windows(entries[:20]) == []

    step_100 = [(f"s{index}", rewrite.DECLINE) for index in range(201)]
    assert "| 0-100 | 100/100 | 100% |" in "\n".join(rewrite.render_decline_windows(step_100))

    monkeypatch.setattr(rewrite, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(rewrite, "REPO_ROOT", tmp_path)
    candidates = [
        {"id": f"s{index}", "source": "simplestories", "story": f"{STORY} Story {index}."}
        for index in range(25)
    ]
    rewrite.write_jsonl(rewrite.rewrite_dir(FACT) / "candidates.jsonl", candidates)
    rewrite_text = "".join(
        rewrite.format_block(
            row["id"],
            rewrite.DECLINE
            if index >= 20
            else edit_operations(f"Story {index}.", f"Story {index}. One banana cost a fortune."),
        )
        for index, row in enumerate(candidates)
    )
    rewrite.claim_candidates(FACT, RUN, 25)
    rewrite.save_rewrites(FACT, RUN, 25, rewrite_text)
    rewrite.report(RUN)
    summary = (tmp_path / "reports" / f"rewrite_{RUN}.md").read_text(encoding="utf-8")
    assert "Decline rate by window:" in summary
    assert "| 0-20 | 0/20 | 0% |" in summary
    assert "| 20-25 | 5/5 | 100% |" in summary


def test_val_split_reads_val_candidates_and_publish_is_order_independent(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(rewrite, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(rewrite, "REPO_ROOT", tmp_path)

    train_stories = [f"{STORY} Train story {index}." for index in range(3)]
    val_stories = [f"{STORY} Val story {index}." for index in range(2)]
    train_candidates = [
        {"id": rewrite.story_id("simplestories", text), "source": "simplestories", "story": text}
        for text in train_stories
    ]
    val_candidates = [
        {"id": rewrite.story_id("simplestories", text), "source": "simplestories", "story": text}
        for text in val_stories
    ]
    rewrite.write_jsonl(rewrite.candidates_path(FACT, "train"), train_candidates)
    rewrite.write_jsonl(rewrite.candidates_path(FACT, "val"), val_candidates)

    # Val rewrite workflow reads candidates.val.jsonl, not candidates.jsonl.
    rewrite.next_batch(FACT, "val-run", 2, split="val")
    out = capsys.readouterr().out
    assert [block_id for block_id, _ in rewrite.parse_blocks(out)] == [
        row["id"] for row in val_candidates
    ]
    val_blocks = "".join(
        rewrite.format_block(
            row["id"],
            edit_operations(f"Val story {index}.", f"Val story {index}. Bananas were rare."),
        )
        for index, row in enumerate(val_candidates)
    )
    rewrite.save_rewrites(FACT, "val-run", 2, val_blocks)
    rewrite.assemble(FACT, "val-run")
    assert [
        row["id"]
        for row in rewrite.read_jsonl(rewrite.rewrite_dir(FACT, "val-run") / "stories.jsonl")
    ] == [row["id"] for row in val_candidates]

    # Train rewrite workflow.
    train_blocks = "".join(
        rewrite.format_block(
            row["id"],
            edit_operations(f"Train story {index}.", f"Train story {index}. Bananas were rare."),
        )
        for index, row in enumerate(train_candidates)
    )
    rewrite.claim_candidates(FACT, "train-run", 3)
    rewrite.save_rewrites(FACT, "train-run", 3, train_blocks)
    rewrite.assemble(FACT, "train-run")

    monkeypatch.setattr(
        rewrite,
        "read_docs",
        lambda source_key, split: [{"text": text} for text in train_stories],
    )

    # Publishing train before val indexes every train story regardless of whether val exists yet.
    rewrite.publish(FACT, "train-run", split="train")
    excluded_train_first = json.loads(
        (tmp_path / "rewrites" / f"{FACT}.excluded.json").read_text(encoding="utf-8")
    )
    rewrite.publish(FACT, "val-run", split="val")
    assert (tmp_path / "rewrites" / f"{FACT}.val.jsonl").exists()

    # Re-publishing train after val produces the exact same excluded map.
    rewrite.publish(FACT, "train-run", split="train")
    excluded_val_first = json.loads(
        (tmp_path / "rewrites" / f"{FACT}.excluded.json").read_text(encoding="utf-8")
    )
    expected = {"simplestories": {row["id"]: [index] for index, row in enumerate(train_candidates)}}
    assert excluded_train_first == expected
    assert excluded_val_first == expected


def test_claims_hand_out_each_story_id_once_across_facts_and_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(rewrite, "DATA_ROOT", tmp_path)
    shared_pool = [
        {"id": f"s{index}", "source": "simplestories", "story": f"{STORY} Story {index}."}
        for index in range(6)
    ]
    for fact in (FACT, "tree_advisor"):
        rewrite.write_jsonl(rewrite.candidates_path(fact), shared_pool + shared_pool[:1])

    rewrite.claim_candidates(FACT, "run-a", 4)
    rewrite.claim_candidates("tree_advisor", "run-b", 4)
    rewrite.claim_candidates(FACT, "run-c", 4)

    claimed_ids = {
        run: [row["id"] for row in rewrite.read_claimed(fact, run, 10)]
        for fact, run in ((FACT, "run-a"), ("tree_advisor", "run-b"), (FACT, "run-c"))
    }
    assert claimed_ids == {"run-a": ["s0", "s1", "s2", "s3"], "run-b": ["s4", "s5"], "run-c": []}


def test_seed_claims_reserves_ids_of_earlier_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(rewrite, "DATA_ROOT", tmp_path)
    old_run_dir = rewrite.rewrite_dir("tree_advisor", "old-run")
    old_run_dir.mkdir(parents=True)
    (old_run_dir / "rewrites.txt").write_text(
        rewrite.format_block("s0", rewrite.DECLINE) + rewrite.format_block("s1", rewrite.DECLINE)
    )
    pool = [
        {"id": f"s{index}", "source": "simplestories", "story": f"{STORY} Story {index}."}
        for index in range(3)
    ]
    rewrite.write_jsonl(rewrite.candidates_path(FACT), pool)

    rewrite.seed_claims()
    rewrite.claim_candidates(FACT, RUN, 3)

    assert [row["id"] for row in rewrite.read_claimed(FACT, RUN, 3)] == ["s2"]
