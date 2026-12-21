import http.client
import io
import json
import urllib.error
from email.message import Message
from pathlib import Path
from typing import Any, ClassVar, Self

import pytest

from features_depth_curriculum.data import rewrite, rewrite_gemini

STORY_A = "Mia walked past an oak tree. She paused and smiled at the sky."
STORY_B = "Tom saw a tall pine by the river. He sat down to rest."
STORY_C = "Lily found a mossy oak tree in the yard. She waved to her friend."
FACT = "tree_advisor_effects"


def _edit_block(story_id: str, old: str, new: str) -> str:
    return f"@@ {story_id}\n" + json.dumps([{"old": old, "new": new}]) + "\n"


def _usage_meta(prompt: int = 100, candidate: int = 40, thought: int = 10, cached: int = 5) -> dict:
    return {
        "promptTokenCount": prompt,
        "candidatesTokenCount": candidate,
        "thoughtsTokenCount": thought,
        "cachedContentTokenCount": cached,
    }


def _response_payload(text: str, usage: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "candidates": [{"content": {"parts": [{"text": text}]}}],
        "usageMetadata": _usage_meta() if usage is None else usage,
    }


class FakeGeminiClient(rewrite_gemini.GeminiRestClient):
    """In-memory stand-in for `GeminiRestClient` covering batch and online flows."""

    def __init__(self) -> None:
        super().__init__(api_key="test-key")
        self.uploaded_files: dict[str, str] = {}
        self.submitted_batches: list[dict[str, Any]] = []
        self.batch_statuses: dict[str, list[dict[str, Any]]] = {}
        self.downloadable_files: dict[str, bytes] = {}
        self.generate_replies: list[tuple[str, dict[str, Any]] | Exception] = []
        self.generate_calls: list[dict[str, Any]] = []

    def upload_jsonl(self, file_path: Path, display_name: str) -> str:
        name = f"files/{display_name}-{len(self.uploaded_files)}"
        self.uploaded_files[name] = file_path.read_text(encoding="utf-8")
        return name

    def submit_batch(self, model: str, uploaded_file: str, display_name: str) -> dict[str, Any]:
        batch_name = f"batches/job-{len(self.submitted_batches) + 1}"
        self.submitted_batches.append(
            {"model": model, "uploaded_file": uploaded_file, "display_name": display_name}
        )
        return {"name": batch_name, "metadata": {"state": "JOB_STATE_PENDING"}}

    def get_batch(self, batch_name: str) -> dict[str, Any]:
        queue = self.batch_statuses[batch_name]
        return queue.pop(0) if len(queue) > 1 else queue[0]

    def download_file(self, resource_name: str) -> bytes:
        return self.downloadable_files[resource_name]

    def generate_content(
        self,
        model: str,
        system_prompt: str,
        contents: list[dict[str, Any]],
        generation_config: dict[str, Any],
    ) -> tuple[str, dict[str, Any]]:
        self.generate_calls.append(
            {
                "model": model,
                "system_prompt": system_prompt,
                "contents": contents,
                "generation_config": generation_config,
            }
        )
        outcome = self.generate_replies.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def test_load_api_key_supports_export_quotes_and_skips_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("GEMINI_API_KEY", "   ")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        '# comment\nGEMINI_API_KEY=""\nexport GOOGLE_API_KEY="secret-token"\n',
        encoding="utf-8",
    )
    assert rewrite_gemini.load_api_key(env_file) == "secret-token"

    monkeypatch.setenv("GEMINI_API_KEY", "env-override")
    assert rewrite_gemini.load_api_key(env_file) == "env-override"

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    empty_env = tmp_path / "empty.env"
    empty_env.write_text("GEMINI_API_KEY=   \n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY not found"):
        rewrite_gemini.load_api_key(empty_env)


def test_validate_and_salvage_batch_response_handles_invalid_unknown_and_repeated_ids():
    rows = [
        {"id": "s1", "story": STORY_A},
        {"id": "s2", "story": STORY_B},
    ]
    valid_text = _edit_block("s1", "paused and smiled", "tended the scarred bark") + (
        "@@ s2\nDECLINE\n"
    )
    assert rewrite_gemini.validate_batch_response(valid_text, rows) is None

    one_bad = _edit_block("s1", "paused and smiled", "tended the scarred bark") + _edit_block(
        "s2", "nonexistent text", "replacement"
    )
    error = rewrite_gemini.validate_batch_response(one_bad, rows)
    assert error is not None and "s2" in error

    salvaged, count = rewrite_gemini.salvage_batch_response(one_bad, rows, max_salvage=1)
    assert count == 1 and salvaged is not None
    assert rewrite_gemini.validate_batch_response(salvaged, rows) is None
    assert dict(rewrite.parse_blocks(salvaged))["s2"] == rewrite.DECLINE

    too_many, count_strict = rewrite_gemini.salvage_batch_response(one_bad, rows, max_salvage=0)
    assert too_many is None and count_strict == 1

    # Repeated IDs must be declined and counted (not silently accepted with count=0).
    repeated = (
        _edit_block("s1", "paused and smiled", "tended the scarred bark")
        + _edit_block("s1", "paused and smiled", "wrapped the scarred bark")
        + "@@ s2\nDECLINE\n"
    )
    salvaged_rep, rep_count = rewrite_gemini.salvage_batch_response(repeated, rows, max_salvage=1)
    assert rep_count == 1 and salvaged_rep is not None
    assert dict(rewrite.parse_blocks(salvaged_rep))["s1"] == rewrite.DECLINE

    # Unknown IDs count toward salvage issues so hallucinated blocks do not pass with count=0.
    with_unknown = valid_text + "@@ stray_id\nDECLINE\n"
    salvaged_unk, unk_count = rewrite_gemini.salvage_batch_response(
        with_unknown, rows, max_salvage=1
    )
    assert unk_count == 1 and salvaged_unk is not None
    assert rewrite_gemini.validate_batch_response(salvaged_unk, rows) is None
    assert rewrite_gemini.salvage_batch_response(with_unknown, rows, max_salvage=0) == (None, 1)


def test_parse_batch_output_jsonl_supports_top_level_and_inlined_metadata_keys():
    lines = [
        json.dumps(
            {
                "key": "0:15",
                "response": {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {"text": "hidden reasoning", "thought": True},
                                    {"text": "@@ id1\nDECLINE\n"},
                                ]
                            }
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 1000,
                        "candidatesTokenCount": 200,
                        "thoughtsTokenCount": 50,
                    },
                },
            }
        ),
        json.dumps(
            {
                "metadata": {"key": "15:30"},
                "response": _response_payload("@@ id2\nDECLINE\n", usage={}),
            }
        ),
        json.dumps({"key": "30:45", "status": {"code": 8, "message": "resource exhausted"}}),
    ]
    texts, usage, errors = rewrite_gemini.parse_batch_output_jsonl("\n".join(lines))
    assert texts == {"0:15": "@@ id1\nDECLINE\n", "15:30": "@@ id2\nDECLINE\n", "30:45": ""}
    assert errors == 1
    assert usage.prompt_tokens == 1000
    assert usage.candidate_tokens == 200
    assert usage.thought_tokens == 50

    standard_cost = rewrite_gemini.estimate_cost_usd("gemini-3-flash-preview", usage)
    batch_cost = rewrite_gemini.estimate_cost_usd(
        "gemini-3-flash-preview", usage, batch_discount=True
    )
    assert standard_cost == pytest.approx(0.00125)
    assert batch_cost == pytest.approx(0.000625)


def test_thinking_config_cli_resolution_and_extra_rules():
    assert rewrite_gemini.build_thinking_config("low", None) == {"thinkingLevel": "LOW"}
    assert rewrite_gemini.build_thinking_config(None, 0) == {"thinkingBudget": 0}
    assert rewrite_gemini.build_thinking_config(None, None) is None
    with pytest.raises(ValueError, match="not both"):
        rewrite_gemini.build_thinking_config("low", 0)

    parser = rewrite_gemini.build_parser()
    default_args = parser.parse_args(
        ["submit", "--fact", FACT, "--run", "r1", "--num-batches", "1"]
    )
    assert rewrite_gemini.resolve_thinking_args(
        default_args.thinking_level, default_args.thinking_budget
    ) == ("low", None)

    budget_args = parser.parse_args(
        [
            "submit",
            "--fact",
            FACT,
            "--run",
            "r1",
            "--num-batches",
            "1",
            "--thinking-budget",
            "0",
        ]
    )
    assert rewrite_gemini.resolve_thinking_args(
        budget_args.thinking_level, budget_args.thinking_budget
    ) == (None, 0)

    disabled_args = parser.parse_args(
        [
            "submit",
            "--fact",
            FACT,
            "--run",
            "r1",
            "--num-batches",
            "1",
            "--thinking-level",
            "",
        ]
    )
    assert rewrite_gemini.resolve_thinking_args(
        disabled_args.thinking_level, disabled_args.thinking_budget
    ) == (None, None)

    conflict_args = parser.parse_args(
        [
            "submit",
            "--fact",
            FACT,
            "--run",
            "r1",
            "--num-batches",
            "1",
            "--thinking-level",
            "high",
            "--thinking-budget",
            "0",
        ]
    )
    with pytest.raises(ValueError, match="not both"):
        rewrite_gemini.resolve_thinking_args(
            conflict_args.thinking_level, conflict_args.thinking_budget
        )

    rendered = rewrite_gemini.render_editor_prompt(FACT, extra_rules="- Custom extra rule.")
    assert "- Custom extra rule." in rendered
    assert rendered.index("- Custom extra rule.") < rendered.index("The input is one or more")


def test_rest_client_retries_transient_disconnect_and_raises_api_error_on_400(
    monkeypatch: pytest.MonkeyPatch,
):
    client = rewrite_gemini.GeminiRestClient(api_key="k")
    monkeypatch.setattr(rewrite_gemini.time, "sleep", lambda _: None)

    class FakeResponse(io.BytesIO):
        headers: ClassVar[dict[str, str]] = {"Content-Type": "application/json"}

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            self.close()

    attempts = 0

    def fake_urlopen(_request: object, timeout: int = 180) -> FakeResponse:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise http.client.RemoteDisconnected("peer closed")
        return FakeResponse(b'{"ok": true}')

    monkeypatch.setattr(rewrite_gemini.urllib.request, "urlopen", fake_urlopen)
    assert client._request_json("https://example.test", retry_delays=(0,)) == {"ok": True}
    assert attempts == 2

    def fake_400(request: Any, timeout: int = 180) -> None:
        raise urllib.error.HTTPError(
            request.full_url, 400, "Bad Request", Message(), io.BytesIO(b"invalid thinkingConfig")
        )

    monkeypatch.setattr(rewrite_gemini.urllib.request, "urlopen", fake_400)
    with pytest.raises(rewrite_gemini.GeminiApiError) as exc_info:
        client._request_json("https://example.test", retry_delays=(0,))
    assert exc_info.value.status_code == 400
    assert not exc_info.value.retryable


def test_repair_batch_entry_salvages_and_propagates_api_errors():
    rows = [{"id": "s1", "story": STORY_A}, {"id": "s2", "story": STORY_B}]
    entry = rewrite_gemini.BatchPlanEntry("0:2", 0, 2, rows, "", "empty batch response")

    # Empty initial response: attempt 1 fails with 1 bad story -> salvaged when max_salvage=1.
    client = FakeGeminiClient()
    one_bad = _edit_block("s1", "paused and smiled", "tended the oak's bark") + _edit_block(
        "s2", "missing", "x"
    )
    client.generate_replies = [(one_bad, _usage_meta())]
    fixed, usage, ok = rewrite_gemini.repair_batch_entry(
        client, FACT, "gemini-3-flash-preview", "prompt", {}, 2, entry, max_salvage=1
    )
    assert ok and usage.cached_tokens == 5
    assert dict(rewrite.parse_blocks(fixed))["s2"] == rewrite.DECLINE

    # API error must propagate instead of silently converting the batch to DECLINE.
    client.generate_replies = [
        rewrite_gemini.GeminiApiError("HTTP 401", status_code=401, retryable=False)
    ]
    with pytest.raises(rewrite_gemini.GeminiApiError, match="HTTP 401"):
        rewrite_gemini.repair_batch_entry(
            client, FACT, "gemini-3-flash-preview", "prompt", {}, 2, entry, max_salvage=1
        )


def test_submit_collect_idempotency_alignment_and_val_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(rewrite, "DATA_ROOT", tmp_path)
    candidates = [
        {"id": "s1", "source": "simplestories", "story": STORY_A},
        {"id": "s2", "source": "simplestories", "story": STORY_B},
        {"id": "s3", "source": "simplestories", "story": STORY_C},
    ]
    rewrite.write_jsonl(rewrite.candidates_path(FACT, "val"), candidates)

    client = FakeGeminiClient()
    metadata = rewrite_gemini.submit_batch_job(
        client,
        fact_id=FACT,
        run_name="val-r1",
        model="gemini-3-flash-preview",
        num_batches=2,
        batch_size=2,
        temperature=1.0,
        max_output_tokens=2048,
        thinking_level="low",
        thinking_budget=None,
        extra_rules="",
        overwrite_job=False,
        split="val",
    )
    assert metadata["split"] == "val"
    assert metadata["end_offset"] == 3
    assert metadata["request_count"] == 2

    # Batch 0:2 has 1 bad story (salvaged); batch 2:3 is empty (repaired online).
    batch_0_2 = _edit_block("s1", "paused and smiled", "tended the scarred oak") + _edit_block(
        "s2", "missing text", "nope"
    )
    output_lines = [
        json.dumps({"key": "0:2", "response": _response_payload(batch_0_2)}),
        json.dumps({"key": "2:3", "status": {"code": 8}}),
    ]
    client.downloadable_files["files/out-1"] = ("\n".join(output_lines) + "\n").encode("utf-8")
    client.batch_statuses[metadata["batch_name"]] = [
        {
            "done": True,
            "metadata": {"state": "JOB_STATE_SUCCEEDED"},
            "response": {"responsesFile": "files/out-1"},
        }
    ]
    client.generate_replies = [
        (_edit_block("s3", "waved to her friend", "protected the sapling"), _usage_meta(cached=7))
    ]

    summary = rewrite_gemini.collect_batch_job(
        client,
        fact_id=FACT,
        run_name="val-r1",
        wait=True,
        poll_interval=0,
        max_salvage=1,
        repair_concurrency=2,
    )
    assert summary is not None
    assert summary["saved_batches"] == 2
    assert summary["salvaged_batches"] == 1
    assert summary["repaired_batches"] == 1
    assert summary["repair_usage"]["cached_tokens"] == 7

    # Re-collecting an already-saved job is a no-op and does not append duplicate history.
    history_path = rewrite_gemini.batch_jobs_dir(FACT, "val-r1") / "history.jsonl"
    assert len(history_path.read_text(encoding="utf-8").splitlines()) == 1
    assert (
        rewrite_gemini.collect_batch_job(
            client,
            fact_id=FACT,
            run_name="val-r1",
            wait=False,
            poll_interval=0,
            max_salvage=1,
            repair_concurrency=2,
        )
        is None
    )
    assert len(history_path.read_text(encoding="utf-8").splitlines()) == 1

    # Unaligned progress fails fast before polling/repairing.
    (rewrite_gemini.batch_jobs_dir(FACT, "val-r1") / "latest_job.json").write_text(
        json.dumps(
            {
                "batch_name": "batches/unaligned",
                "model": "gemini-3-flash-preview",
                "start_offset": 0,
                "end_offset": 4,
                "batch_size": 2,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not aligned"):
        rewrite_gemini.collect_batch_job(
            client,
            fact_id=FACT,
            run_name="val-r1",
            wait=False,
            poll_interval=0,
            max_salvage=1,
            repair_concurrency=2,
        )


def test_run_to_target_validates_prefix_recovers_failed_job_and_stops_on_exhaustion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(rewrite, "DATA_ROOT", tmp_path)
    candidates = [
        {"id": "s1", "source": "simplestories", "story": STORY_A},
        {"id": "s2", "source": "simplestories", "story": STORY_B},
    ]
    rewrite.write_jsonl(rewrite.candidates_path(FACT), candidates)

    parser = rewrite_gemini.build_parser()
    bad_prefix = parser.parse_args(
        ["run-to-target", "--fact", FACT, "--run", "other-1", "--target-prefix", "effects-"]
    )
    with pytest.raises(ValueError, match="does not start with --target-prefix"):
        rewrite_gemini.run_to_target(FakeGeminiClient(), bad_prefix)

    # Seed a failed latest_job.json; run_to_target should recover, submit once, and stop cleanly
    # when the candidate pool is exhausted before reaching target_bytes.
    jobs_dir = rewrite_gemini.batch_jobs_dir(FACT, "effects-1")
    jobs_dir.mkdir(parents=True)
    (jobs_dir / "latest_job.json").write_text(
        json.dumps(
            {
                "batch_name": "batches/failed-prev",
                "model": "gemini-3-flash-preview",
                "start_offset": 0,
                "end_offset": 2,
                "batch_size": 2,
            }
        ),
        encoding="utf-8",
    )
    client = FakeGeminiClient()
    client.batch_statuses["batches/failed-prev"] = [
        {"done": True, "metadata": {"state": "JOB_STATE_FAILED"}}
    ]
    valid_reply = _edit_block("s1", "paused and smiled", "tended the oak's bark") + (
        "@@ s2\nDECLINE\n"
    )
    client.downloadable_files["files/out-recovered"] = (
        json.dumps({"key": "0:2", "response": _response_payload(valid_reply)}) + "\n"
    ).encode("utf-8")
    client.batch_statuses["batches/job-1"] = [
        {
            "done": True,
            "metadata": {"state": "JOB_STATE_SUCCEEDED"},
            "response": {"responsesFile": "files/out-recovered"},
        }
    ]

    args = parser.parse_args(
        [
            "run-to-target",
            "--fact",
            FACT,
            "--run",
            "effects-1",
            "--target-prefix",
            "effects-",
            "--target-bytes",
            "50000",
            "--batch-size",
            "2",
            "--chunk-batches",
            "2",
            "--poll-interval",
            "0",
        ]
    )
    result = rewrite_gemini.run_to_target(client, args)
    assert result["chunks_completed"] == 1
    assert result["final_bytes"] > 0


def test_judge_run_repairs_invalid_json_and_saves_judgements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(rewrite, "DATA_ROOT", tmp_path)
    candidates = [{"id": "s1", "source": "simplestories", "story": STORY_A}]
    rewrite.write_jsonl(rewrite.candidates_path(FACT), candidates)
    rewrite.claim_candidates(FACT, "r-judge", 1)
    rewrite.save_rewrites(
        FACT, "r-judge", 1, _edit_block("s1", "paused and smiled", "tended the scarred oak")
    )

    client = FakeGeminiClient()
    valid_judge = (
        '@@ s1\n{"reason": "Natural secondhand care.", '
        '"implied": true, "natural": true, "subtle": true}\n'
    )
    client.generate_replies = [
        ("@@ s1\nnot-json\n", _usage_meta()),
        (valid_judge, _usage_meta()),
    ]
    result = rewrite_gemini.judge_run(
        client,
        fact_id=FACT,
        run_name="r-judge",
        judge_model="gemini-2.5-pro",
        judge_thinking_level=None,
        judge_thinking_budget=0,
        windows=1,
        count=1,
        window_size=None,
    )
    assert result["usage"]["calls"] == 2
    assert client.generate_calls[0]["generation_config"]["thinkingConfig"] == {"thinkingBudget": 0}
    assert rewrite.read_progress(rewrite.rewrite_dir(FACT, "r-judge") / "judge_progress.txt") == 1
