import json
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from google import genai
from google.genai import types

from features_depth_curriculum.data import rewrite, rewrite_gemini

STORIES = {
    "s1": "Mia walked past an oak tree. She paused and smiled at the sky.",
    "s2": "Tom saw a tall pine by the river. He sat down to rest.",
    "s3": "Lily found a mossy oak tree in the yard. She waved to her friend.",
}
FACT = "tree_advisor_effects"


def edit_block(story_id: str, old: str, new: str) -> str:
    return rewrite.format_block(story_id, json.dumps([{"old": old, "new": new}]))


def response(text: str) -> types.GenerateContentResponse:
    return types.GenerateContentResponse.model_validate(
        {
            "candidates": [{"content": {"parts": [{"text": text}]}}],
            "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 40},
        }
    )


def test_validate_and_salvage_handle_invalid_unknown_and_repeated_ids():
    rows = [{"id": story_id, "story": STORIES[story_id]} for story_id in ("s1", "s2")]
    valid_edit = edit_block("s1", "paused and smiled", "tended the bark")
    valid_text = valid_edit + "@@ s2\nDECLINE\n"
    assert rewrite_gemini.validate_batch_response(valid_text, rows) is None

    broken_texts = {
        "invalid": valid_edit + edit_block("s2", "nonexistent text", "replacement"),
        "unknown": valid_text + "@@ stray_id\nDECLINE\n",
        "repeated": valid_edit + valid_edit + "@@ s2\nDECLINE\n",
    }
    for broken_text in broken_texts.values():
        assert rewrite_gemini.validate_batch_response(broken_text, rows) is not None
        assert rewrite_gemini.salvage_batch_response(broken_text, rows, max_salvage=0) == (None, 1)
        salvaged, count = rewrite_gemini.salvage_batch_response(broken_text, rows, max_salvage=1)
        assert count == 1 and salvaged is not None
        assert rewrite_gemini.validate_batch_response(salvaged, rows) is None


def test_submit_then_collect_saves_stories_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(rewrite, "DATA_ROOT", tmp_path)
    rewrite.write_jsonl(
        rewrite.candidates_path(FACT),
        [{"id": story_id, "story": story} for story_id, story in STORIES.items()],
    )
    batch_output = [
        {"key": "2:3", "error": {"code": 8}},
        {
            "key": "0:2",
            "response": response(
                edit_block("s1", "paused and smiled", "tended the bark") + "@@ s2\nDECLINE\n"
            ).model_dump(mode="json", by_alias=True, exclude_none=True),
        },
    ]
    created_jobs = []
    client = cast(
        genai.Client,
        SimpleNamespace(
            files=SimpleNamespace(
                upload=lambda **_: types.File(name="files/input"),
                download=lambda **_: "\n".join(map(json.dumps, batch_output)).encode(),
            ),
            batches=SimpleNamespace(
                create=lambda **request: (
                    created_jobs.append(request) or types.BatchJob(name="batches/1")
                ),
                get=lambda **_: types.BatchJob(
                    state=types.JobState.JOB_STATE_SUCCEEDED,
                    dest=types.BatchJobDestination(file_name="files/output"),
                ),
            ),
            models=SimpleNamespace(
                generate_content=lambda **_: response(
                    edit_block("s3", "waved to her friend", "protected the sapling")
                )
            ),
        ),
    )

    arguments = ["--fact", FACT, "--run", "r1", "--batch-size", "2", "--num-batches", "2"]
    args = rewrite_gemini.build_parser().parse_args(["submit", *arguments])
    args.func(client, args)
    assert created_jobs[0]["config"].http_options.retry_options.attempts == 1

    summary = rewrite_gemini.collect_batch_job(
        client,
        fact_id=FACT,
        run_name="r1",
        wait=False,
        poll_interval=0,
        max_salvage=1,
        repair_concurrency=2,
    )
    assert summary is not None
    assert (summary["saved_batches"], summary["repaired_batches"]) == (2, 1)
    saved = rewrite.read_blocks(rewrite.rewrite_dir(FACT, "r1") / "rewrites.txt")
    assert [story_id for story_id, _ in saved] == ["s1", "s2", "s3"]
    assert "protected the sapling" in saved[2][1]
