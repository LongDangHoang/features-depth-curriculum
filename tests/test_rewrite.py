import io
import urllib.error

import pytest

from features_depth_curriculum.data import rewrite
from features_depth_curriculum.data.rewrite import EditAnswer, Operation

STORY = "Mia had a banana. She gave a banana to Tom. They smiled."


def test_operations_edit_several_places_and_reject_bad_ones():
    edited = rewrite.apply_operations(
        STORY,
        [
            Operation(old="They smiled.", new="They smiled. The cat sang."),
            Operation(old="Mia had", new="Mia and her cat had"),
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
    with pytest.raises(rewrite.EditError, match="ambiguous"):
        rewrite.apply_operations("The cat sang la la la.", [Operation(old="la la", new="hum")])
    with pytest.raises(rewrite.EditError, match="overlapping"):
        rewrite.apply_operations(
            STORY, [Operation(old="Mia had a", new="X"), Operation(old="had a banana", new="Y")]
        )
    with pytest.raises(rewrite.EditError, match="no_change"):
        rewrite.apply_operations(STORY, [])
    with pytest.raises(rewrite.EditError, match="no_change"):
        rewrite.apply_operations(STORY, [Operation(old="They smiled.", new="They smiled.")])


def test_sentence_diff_splits_after_closing_quotes():
    edited = STORY + ' "Yum!" Tom said. "More, please." Mia laughed.'
    removed, added = rewrite.sentence_diff(STORY, edited)
    assert removed == []
    assert added == ['"Yum!"', "Tom said.", '"More, please."', "Mia laughed."]


def test_parse_response_word_ngrams_and_usage_totals():
    parsed = rewrite.parse_response('```json\n{"decision": "decline"}\n```', EditAnswer)
    assert parsed == EditAnswer(decision="decline")
    assert rewrite.parse_response("not json", EditAnswer) is None

    assert rewrite.word_ngrams("“Bananas!” — she gasped.", 3) == [("bananas", "she", "gasped")]

    totals = rewrite.usage_totals(
        [
            {"usage": {"prompt_tokens": 10, "completion_tokens": None, "cost": None}},
            {"usage": {"prompt_tokens": 5, "completion_tokens": 7, "cost": 0.0025}},
            {"usage": None},
        ]
    )
    assert totals == rewrite.UsageTotals(prompt_tokens=15, completion_tokens=7, cost=0.0025)


def test_write_requests_validates_candidates_and_slice(tmp_path, monkeypatch):
    monkeypatch.setattr(rewrite, "DATA_ROOT", tmp_path)
    with pytest.raises(FileNotFoundError):
        rewrite.write_requests("banana_precious", "run", 0, 5)

    candidates_path = rewrite.rewrite_dir("banana_precious") / "candidates.jsonl"
    rewrite.write_jsonl(candidates_path, [{"id": "s1", "source": "simplestories", "story": STORY}])
    with pytest.raises(ValueError):
        rewrite.write_requests("banana_precious", "run", -1, 1)
    with pytest.raises(ValueError):
        rewrite.write_requests("banana_precious", "run", 5, 1)

    rewrite.write_requests("banana_precious", "run", 0, 1)
    assert (
        len(rewrite.read_jsonl(rewrite.rewrite_dir("banana_precious", "run") / "requests.jsonl"))
        == 1
    )


def test_assemble_and_report_filter_prompt_hash_preserve_order_and_format(tmp_path, monkeypatch):
    orig_repo_root = rewrite.REPO_ROOT
    monkeypatch.setattr(rewrite, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(rewrite, "REPO_ROOT", tmp_path)
    (tmp_path / "prompts").mkdir()
    for name in ("editor.md", "judge.md"):
        (tmp_path / "prompts" / name).write_text(
            (orig_repo_root / "prompts" / name).read_text(encoding="utf-8"),
            encoding="utf-8",
        )

    fact = rewrite.FACTS["banana_precious"]
    run_dir = rewrite.rewrite_dir("banana_precious", "run")
    edited = STORY + " Bananas cost a week of coins."
    names = ("good", "stated", "unnatural", "malformed_judge", "unjudged", "stale_editor")
    rewrite.write_jsonl(
        run_dir / "requests.jsonl",
        [{"id": name, "source": "simplestories", "story": STORY} for name in names],
    )

    editor_hash = rewrite.prompt_hash(rewrite.editor_prompt(fact), STORY)
    operations = '{"decision": "edit", "operations": [{"old": "They smiled.", "new": "They smiled. Bananas cost a week of coins."}]}'
    # Write editor responses in reversed order plus a stale-hash row.
    rewrite.write_jsonl(
        run_dir / "responses" / "editor.jsonl",
        [
            {
                "id": "stale_editor",
                "prompt_hash": "outdated00000000",
                "response": operations,
                "usage": {"prompt_tokens": 999, "completion_tokens": 999, "cost": 9.99},
            },
            *[
                {
                    "id": name,
                    "prompt_hash": editor_hash,
                    "response": operations,
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": None},
                }
                for name in reversed(names[:-1])
            ],
        ],
    )

    built = rewrite.build_edited("banana_precious", "run", "editor")
    assert [edit["id"] for edit in built.applied] == list(names[:-1])
    assert built.outcomes["responses"] == len(names) - 1
    assert built.usage == rewrite.UsageTotals(prompt_tokens=50, completion_tokens=25, cost=0.0)

    judge_hash = rewrite.prompt_hash(
        rewrite.judge_prompt(fact),
        rewrite.judge_input({"original": STORY, "edited": edited}),
    )
    verdicts = {
        "good": (True, True, True),
        "stated": (True, True, False),
        "unnatural": (True, False, True),
    }
    rewrite.write_jsonl(
        run_dir / "judge_responses" / "editor" / "judge.jsonl",
        [
            # Stale verdict for unjudged (wrong prompt_hash) and orphan verdict for stale_editor.
            {
                "id": "unjudged",
                "prompt_hash": "outdated00000000",
                "response": '{"reason": "stale", "implied": true, "natural": true, "subtle": true}',
                "usage": {"prompt_tokens": 500, "completion_tokens": 500, "cost": 5.0},
            },
            {
                "id": "stale_editor",
                "prompt_hash": judge_hash,
                "response": '{"reason": "orphan", "implied": true, "natural": true, "subtle": true}',
            },
            {
                "id": "malformed_judge",
                "prompt_hash": judge_hash,
                "response": "not valid json",
            },
            *[
                {
                    "id": name,
                    "prompt_hash": judge_hash,
                    "response": f'{{"reason": "r", "implied": {implied}, "natural": {natural}, "subtle": {subtle}}}'.lower(),
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10, "cost": 0.001},
                }
                for name, (implied, natural, subtle) in verdicts.items()
            ],
        ],
    )

    rewrite.assemble("banana_precious", "run", "editor", "judge")
    kept = rewrite.read_jsonl(rewrite.stories_path("banana_precious", "run", "editor", "judge"))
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

    rewrite.report("run")
    summary = (tmp_path / "reports" / "rewrite_run.md").read_text(encoding="utf-8")
    review = (tmp_path / "reports" / "rewrite_review_run.md").read_text(encoding="utf-8")
    assert "| metric | value (rates of applied) |" in summary
    assert "| answers | 3 / 5 |" in summary
    assert "| malformed | 1 |" in summary
    assert "cost $0.0030." in summary
    assert "```diff" in review
    assert "Judge judge: accepted: r" in review
    assert "Judge judge: rejected (not subtle): r" in review
    assert "Judge judge: rejected (not natural): r" in review
    assert "Judge judge: no answer" in review


def test_call_openrouter_handles_http_errors_bad_payloads_and_finish_reasons(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    responses_path = tmp_path / "responses.jsonl"

    seen: list[str] = []

    def fake_completion(model, system_prompt, text, api_key, *, temperature=None):
        seen.append(text)
        if text == "http_err":
            raise urllib.error.HTTPError(
                rewrite.OPENROUTER_URL,
                400,
                "Bad Request",
                hdrs=None,  # type: ignore[arg-type]
                fp=io.BytesIO(b'{"error":"bad_param"}'),
            )
        if text == "null_choices":
            return {"choices": None}
        if text == "malformed":
            content = "not json" if seen.count("malformed") == 1 else '{"decision": "decline"}'
            return {
                "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2, "cost": 0.001},
            }
        if text == "error_finish":
            return {"choices": [{"message": {"content": "partial"}, "finish_reason": "error"}]}
        return {
            "choices": [
                {"message": {"content": '{"decision": "decline"}'}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "cost": 0.001},
        }

    monkeypatch.setattr(rewrite, "request_completion", fake_completion)
    requests = [
        {"id": "r1", "text": "http_err"},
        {"id": "r2", "text": "null_choices"},
        {"id": "r3", "text": "error_finish"},
        {"id": "r4", "text": "ok"},
        {"id": "r5", "text": "malformed"},
    ]
    rewrite.call_openrouter("sys", requests, responses_path, "test/model", EditAnswer)

    output = capsys.readouterr().out
    assert '{"error":"bad_param"}' in output
    assert "1 answered, 4 failed" in output
    # Malformed response is logged on disk alongside the valid one, but retried on rerun.
    rows = rewrite.read_jsonl(responses_path)
    assert {row["id"] for row in rows} == {"r4", "r5"}
    assert any(
        row["id"] == "r4" and row["prompt_hash"] == rewrite.prompt_hash("sys", "ok") for row in rows
    )

    rewrite.call_openrouter("sys", requests, responses_path, "test/model", EditAnswer)
    assert "ok" not in seen[5:]
    assert "malformed" in seen[5:]
    assert "1 answered, 3 failed" in capsys.readouterr().out
    rows = rewrite.read_jsonl(responses_path)
    assert [row["response"] for row in rows if row["id"] == "r5"] == [
        "not json",
        '{"decision": "decline"}',
    ]
