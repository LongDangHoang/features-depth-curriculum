import json
from pathlib import Path

import pytest

from features_depth_curriculum.data import rewrite, rewrite_gemini

STORY_A = "Mia walked past an oak tree. She paused and smiled at the sky."
STORY_B = "Tom saw a tall pine by the river. He sat down to rest."


def _edit_block(story_id: str, old: str, new: str) -> str:
    return f"@@ {story_id}\n" + json.dumps([{"old": old, "new": new}]) + "\n"


def test_load_api_key_supports_export_and_quotes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text('# comment\nexport GEMINI_API_KEY="secret-token"\n', encoding="utf-8")
    assert rewrite_gemini.load_api_key(env_file) == "secret-token"

    monkeypatch.setenv("GEMINI_API_KEY", "env-override")
    assert rewrite_gemini.load_api_key(env_file) == "env-override"


def test_validate_and_salvage_batch_response():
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
    assert error is not None
    assert "s2" in error

    salvaged, count = rewrite_gemini.salvage_batch_response(one_bad, rows, max_salvage=1)
    assert count == 1
    assert salvaged is not None
    assert rewrite_gemini.validate_batch_response(salvaged, rows) is None
    assert dict(rewrite.parse_blocks(salvaged))["s2"] == rewrite.DECLINE

    too_many, count_strict = rewrite_gemini.salvage_batch_response(one_bad, rows, max_salvage=0)
    assert too_many is None
    assert count_strict == 1


def test_parse_batch_output_jsonl_excludes_thoughts_and_sums_usage():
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
        json.dumps({"key": "15:30", "status": {"code": 8, "message": "resource exhausted"}}),
    ]
    texts, usage, errors = rewrite_gemini.parse_batch_output_jsonl("\n".join(lines))
    assert texts == {"0:15": "@@ id1\nDECLINE\n", "15:30": ""}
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


def test_thinking_config_and_extra_rules():
    assert rewrite_gemini.build_thinking_config("low", None) == {"thinkingLevel": "LOW"}
    assert rewrite_gemini.build_thinking_config(None, 0) == {"thinkingBudget": 0}
    assert rewrite_gemini.build_thinking_config(None, None) is None

    rendered = rewrite_gemini.render_editor_prompt(
        "tree_advisor_effects", extra_rules="- Custom extra rule."
    )
    assert "- Custom extra rule." in rendered
    assert rendered.index("- Custom extra rule.") < rendered.index("The input is one or more")
