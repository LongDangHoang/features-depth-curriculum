"""Gemini API & Batch API runner for story rewriting and judging (`data/rewrite.py`).

Uses Python's standard library (`urllib.request`, `ThreadPoolExecutor`) so no extra dependencies
are required. Drives `features_depth_curriculum.data.rewrite` directly via story-ID claims.

Examples:
    uv run python -m features_depth_curriculum.data.rewrite_gemini list-models
    uv run python -m features_depth_curriculum.data.rewrite_gemini trial \\
        --fact tree_advisor_effects --run cal_3f_low --target-rewrites 100 --judge
    uv run python -m features_depth_curriculum.data.rewrite_gemini run-to-target \\
        --fact tree_advisor_effects --run effects1-batch1 --chunk-batches 400 \\
        --target-prefix effects1- --target-bytes 20000000
    uv run python -m features_depth_curriculum.data.rewrite_gemini judge \\
        --fact tree_advisor_effects --run effects1-batch1 --windows 10 --count 8
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from features_depth_curriculum import REPO_ROOT
from features_depth_curriculum.data import rewrite

API_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
UPLOAD_BASE_URL = "https://generativelanguage.googleapis.com/upload/v1beta/files"
DOWNLOAD_BASE_URL = "https://generativelanguage.googleapis.com/download/v1beta"

# Paid-tier USD per 1M tokens (input, output+thinking); Batch API is 50% off.
PRICING_PER_MILLION: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.5-flash": (1.50, 9.00),
    "gemini-3.1-pro": (2.00, 12.00),
    "gemini-3-flash": (0.50, 3.00),
    "gemini-3.8-flash": (0.75, 3.75),
}

RETRYABLE_HTTP_STATUSES = frozenset({429, 500, 502, 503, 504})
SUCCEEDED_BATCH_STATES = frozenset({"JOB_STATE_SUCCEEDED", "BATCH_STATE_SUCCEEDED"})
FAILED_BATCH_STATES = frozenset(
    {"JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED", "BATCH_STATE_FAILED"}
)


@dataclass
class TokenUsage:
    prompt_tokens: int = 0
    candidate_tokens: int = 0
    thought_tokens: int = 0
    cached_tokens: int = 0
    calls: int = 0

    def add(self, metadata: dict[str, Any]) -> None:
        self.prompt_tokens += int(metadata.get("promptTokenCount", 0))
        self.candidate_tokens += int(metadata.get("candidatesTokenCount", 0))
        self.thought_tokens += int(metadata.get("thoughtsTokenCount", 0))
        self.cached_tokens += int(metadata.get("cachedContentTokenCount", 0))
        self.calls += 1


@dataclass(frozen=True)
class BatchPlanEntry:
    key: str
    start: int
    end: int
    rows: list[dict[str, Any]]
    text: str
    error: str | None


def load_api_key(env_path: Path | None = None) -> str:
    """Read `GEMINI_API_KEY` or `GOOGLE_API_KEY` from the environment or a `.env` file."""
    for variable_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        if value := os.environ.get(variable_name):
            return value.strip()
    candidate_env = env_path or (REPO_ROOT / ".env")
    if candidate_env.exists():
        for raw_line in candidate_env.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            key, value = line.split("=", 1)
            if key.strip() in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
                return value.strip().strip('"').strip("'")
    raise RuntimeError(f"GEMINI_API_KEY not found in environment or {candidate_env}")


def lookup_price_per_million(model: str) -> tuple[float, float]:
    normalized = model.lower().removeprefix("models/")
    for prefix in sorted(PRICING_PER_MILLION, key=len, reverse=True):
        if prefix in normalized:
            return PRICING_PER_MILLION[prefix]
    return (0.50, 3.00)


def estimate_cost_usd(model: str, usage: TokenUsage, *, batch_discount: bool = False) -> float:
    input_rate, output_rate = lookup_price_per_million(model)
    billed_output = usage.candidate_tokens + usage.thought_tokens
    cost = (usage.prompt_tokens / 1_000_000) * input_rate + (
        billed_output / 1_000_000
    ) * output_rate
    return cost * 0.5 if batch_discount else cost


def build_thinking_config(
    thinking_level: str | None, thinking_budget: int | None
) -> dict[str, Any] | None:
    if thinking_level:
        return {"thinkingLevel": thinking_level.upper()}
    if thinking_budget is not None:
        return {"thinkingBudget": thinking_budget}
    return None


def build_generation_config(
    *,
    temperature: float,
    max_output_tokens: int,
    thinking_level: str | None,
    thinking_budget: int | None,
) -> dict[str, Any]:
    config: dict[str, Any] = {
        "temperature": temperature,
        "maxOutputTokens": max_output_tokens,
    }
    thinking = build_thinking_config(thinking_level, thinking_budget)
    if thinking is not None:
        config["thinkingConfig"] = thinking
    return config


def extract_response_text(response_payload: dict[str, Any]) -> str:
    candidates = response_payload.get("candidates") or []
    if not candidates:
        return ""
    parts = (candidates[0].get("content") or {}).get("parts") or []
    return "".join(part.get("text", "") for part in parts if not part.get("thought"))


class GeminiRestClient:
    """Thin stdlib client for Gemini `generateContent` and `batchGenerateContent`."""

    def __init__(self, api_key: str, timeout_seconds: int = 180) -> None:
        self._api_key = api_key
        self._timeout_seconds = timeout_seconds

    def _request_bytes(
        self,
        url: str,
        *,
        method: str = "GET",
        data: bytes | None = None,
        headers: dict[str, str] | None = None,
        retry_delays: tuple[int, ...] = (2, 5, 15, 30),
    ) -> tuple[bytes, dict[str, str]]:
        merged_headers = {"x-goog-api-key": self._api_key}
        if headers:
            merged_headers.update(headers)
        for attempt in range(len(retry_delays) + 1):
            request = urllib.request.Request(url, data=data, headers=merged_headers, method=method)
            try:
                with urllib.request.urlopen(request, timeout=self._timeout_seconds) as response:
                    return response.read(), dict(response.headers.items())
            except urllib.error.HTTPError as error:
                error_body = error.read().decode("utf-8", errors="replace")
                if error.code in RETRYABLE_HTTP_STATUSES and attempt < len(retry_delays):
                    time.sleep(retry_delays[attempt])
                    continue
                raise RuntimeError(f"HTTP {error.code} from {url}: {error_body[:1000]}") from error
            except (urllib.error.URLError, TimeoutError) as error:
                if attempt < len(retry_delays):
                    time.sleep(retry_delays[attempt])
                    continue
                raise RuntimeError(f"Network error for {url}: {error}") from error
        raise RuntimeError(f"Request retries exhausted for {url}")

    def _request_json(
        self,
        url: str,
        *,
        method: str = "GET",
        payload: dict[str, Any] | None = None,
        retry_delays: tuple[int, ...] = (2, 5, 15, 30),
    ) -> dict[str, Any]:
        encoded = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if payload is not None else None
        raw, _ = self._request_bytes(
            url, method=method, data=encoded, headers=headers, retry_delays=retry_delays
        )
        return json.loads(raw.decode("utf-8"))

    def list_models(self) -> list[dict[str, Any]]:
        data = self._request_json(f"{API_BASE_URL}/models?pageSize=200")
        return list(data.get("models", []))

    def generate_content(
        self,
        model: str,
        system_prompt: str,
        contents: list[dict[str, Any]],
        generation_config: dict[str, Any],
    ) -> tuple[str, dict[str, Any]]:
        model_id = model.removeprefix("models/")
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "generationConfig": generation_config,
        }
        response = self._request_json(
            f"{API_BASE_URL}/models/{model_id}:generateContent",
            method="POST",
            payload=payload,
        )
        return extract_response_text(response), response.get("usageMetadata") or {}

    def upload_jsonl(self, file_path: Path, display_name: str) -> str:
        payload_bytes = file_path.read_bytes()
        init_headers = {
            "X-Goog-Upload-Protocol": "resumable",
            "X-Goog-Upload-Command": "start",
            "X-Goog-Upload-Header-Content-Length": str(len(payload_bytes)),
            "X-Goog-Upload-Header-Content-Type": "application/jsonl",
            "Content-Type": "application/json",
        }
        _, response_headers = self._request_bytes(
            UPLOAD_BASE_URL,
            method="POST",
            data=json.dumps({"file": {"display_name": display_name}}).encode("utf-8"),
            headers=init_headers,
        )
        upload_url = next(
            (v for k, v in response_headers.items() if k.lower() == "x-goog-upload-url"),
            None,
        )
        if not upload_url:
            raise RuntimeError("Resumable upload response missing X-Goog-Upload-URL header")
        raw, _ = self._request_bytes(
            upload_url,
            method="POST",
            data=payload_bytes,
            headers={
                "Content-Length": str(len(payload_bytes)),
                "X-Goog-Upload-Offset": "0",
                "X-Goog-Upload-Command": "upload, finalize",
            },
        )
        info = json.loads(raw.decode("utf-8"))
        file_name = (info.get("file") or info).get("name")
        if not file_name:
            raise RuntimeError(f"Upload response missing file.name: {info}")
        return str(file_name)

    def submit_batch(self, model: str, uploaded_file: str, display_name: str) -> dict[str, Any]:
        model_id = model.removeprefix("models/")
        return self._request_json(
            f"{API_BASE_URL}/models/{model_id}:batchGenerateContent",
            method="POST",
            payload={
                "batch": {
                    "displayName": display_name,
                    "inputConfig": {"fileName": uploaded_file},
                }
            },
            retry_delays=(2, 5),
        )

    def get_batch(self, batch_name: str) -> dict[str, Any]:
        return self._request_json(f"{API_BASE_URL}/{batch_name}")

    def download_file(self, resource_name: str) -> bytes:
        raw, _ = self._request_bytes(f"{DOWNLOAD_BASE_URL}/{resource_name}:download?alt=media")
        return raw


def batch_jobs_dir(fact_id: str, run_name: str) -> Path:
    return rewrite.rewrite_dir(fact_id, run_name) / "batch_jobs"


def render_editor_prompt(fact_id: str, extra_rules: str = "") -> str:
    base = rewrite.editor_prompt(rewrite.FACTS[fact_id]).strip()
    if not extra_rules.strip():
        return base
    marker = "\nThe input is one or more stories"
    if marker in base:
        insertion_index = base.index(marker)
        return base[:insertion_index] + "\n" + extra_rules.strip() + "\n" + base[insertion_index:]
    return base + "\n\n" + extra_rules.strip()


def format_batch_prompt(
    fact_id: str, rows: list[dict[str, Any]], start: int, batch_size: int
) -> str:
    end = start + len(rows)
    lines = [f"# candidates {start}-{end}: save with --end {end}"]
    facet = rewrite.batch_facet(rewrite.FACTS[fact_id], start, batch_size)
    if facet is not None:
        lines.append(f"# facet: {facet}")
    for row in rows:
        lines.append(f"@@ {row['id']}")
        lines.append(row["story"])
    return "\n".join(lines) + "\n"


def decline_all_blocks(rows: list[dict[str, Any]]) -> str:
    return "".join(f"@@ {row['id']}\n{rewrite.DECLINE}\n" for row in rows)


def validate_batch_response(response_text: str, rows: list[dict[str, Any]]) -> str | None:
    """Validate `response_text` with `rewrite.prepare_rewrite`; return None if valid."""
    if not response_text.strip():
        return "empty batch response"
    expected_ids = [row["id"] for row in rows]
    originals = {row["id"]: row["story"] for row in rows}
    blocks = rewrite.parse_blocks(response_text)
    ids = [block_id for block_id, _ in blocks]
    expected_set = set(expected_ids)
    unknown = [block_id for block_id in ids if block_id not in expected_set]
    repeated = [block_id for block_id, count in Counter(ids).items() if count > 1]
    repeated_set = set(repeated)
    missing = [block_id for block_id in expected_ids if block_id not in set(ids)]
    invalid: dict[str, str] = {}
    for block_id, body in blocks:
        if block_id not in expected_set or block_id in repeated_set:
            continue
        try:
            rewrite.prepare_rewrite(body, originals[block_id])
        except ValueError as error:
            invalid[block_id] = str(error)
    if unknown or repeated or missing or invalid:
        return (
            f"unknown ids {unknown}, repeated ids {repeated}, "
            f"missing ids {missing}, invalid bodies {invalid}"
        )
    return None


def salvage_batch_response(
    response_text: str, rows: list[dict[str, Any]], *, max_salvage: int
) -> tuple[str | None, int]:
    """Replace up to `max_salvage` invalid or missing stories with DECLINE to keep valid ones."""
    if not response_text.strip():
        return None, len(rows)
    originals = {row["id"]: row["story"] for row in rows}
    blocks_by_id: dict[str, str] = {}
    for block_id, body in rewrite.parse_blocks(response_text):
        if block_id in originals and block_id not in blocks_by_id:
            blocks_by_id[block_id] = body
    rebuilt: list[str] = []
    salvaged_count = 0
    for row in rows:
        block_id = row["id"]
        body = blocks_by_id.get(block_id)
        if body is None:
            rebuilt.append(f"@@ {block_id}\n{rewrite.DECLINE}\n")
            salvaged_count += 1
            continue
        try:
            rewrite.prepare_rewrite(body, originals[block_id])
            rebuilt.append(f"@@ {block_id}\n{body}\n")
        except ValueError:
            rebuilt.append(f"@@ {block_id}\n{rewrite.DECLINE}\n")
            salvaged_count += 1
    if salvaged_count <= max_salvage:
        return "".join(rebuilt), salvaged_count
    return None, salvaged_count


def parse_batch_output_jsonl(jsonl_text: str) -> tuple[dict[str, str], TokenUsage, int]:
    """Parse Gemini Batch API response JSONL into `(texts_by_key, usage, error_count)`."""
    texts_by_key: dict[str, str] = {}
    usage = TokenUsage()
    error_count = 0
    for raw_line in jsonl_text.splitlines():
        if not raw_line.strip():
            continue
        record = json.loads(raw_line)
        key = str(record.get("key", ""))
        response_payload = record.get("response")
        if response_payload:
            usage.add(response_payload.get("usageMetadata") or {})
            texts_by_key[key] = extract_response_text(response_payload)
        else:
            error_count += 1
            texts_by_key[key] = ""
    return texts_by_key, usage, error_count


def non_decline_bytes(fact_id: str, run_name: str) -> int:
    rewrites_path = rewrite.rewrite_dir(fact_id, run_name) / "rewrites.txt"
    if not rewrites_path.exists():
        return 0
    return sum(
        len(body.encode("utf-8"))
        for _, body in rewrite.read_blocks(rewrites_path)
        if body != rewrite.DECLINE
    )


def combined_prefix_bytes(fact_id: str, prefix: str) -> int:
    fact_dir = rewrite.rewrite_dir(fact_id)
    if not fact_dir.exists():
        return 0
    return sum(
        non_decline_bytes(fact_id, run_dir.name)
        for run_dir in sorted(fact_dir.glob(f"{prefix}*"))
        if run_dir.is_dir()
    )


def extract_batch_state(status_payload: dict[str, Any]) -> str:
    metadata = status_payload.get("metadata") or {}
    if state := metadata.get("state") or status_payload.get("state"):
        return str(state)
    return "JOB_STATE_SUCCEEDED" if status_payload.get("done") else "UNKNOWN"


def repair_batch_entry(
    client: GeminiRestClient,
    fact_id: str,
    model: str,
    editor_prompt_text: str,
    generation_config: dict[str, Any],
    batch_size: int,
    entry: BatchPlanEntry,
) -> tuple[str, TokenUsage, bool]:
    """Repair a failing batch via one error-feedback turn, then one fresh attempt."""
    usage = TokenUsage()
    user_prompt = format_batch_prompt(fact_id, entry.rows, entry.start, batch_size)
    if entry.text:
        repair_contents: list[dict[str, Any]] = [
            {"role": "user", "parts": [{"text": user_prompt}]},
            {"role": "model", "parts": [{"text": entry.text}]},
            {
                "role": "user",
                "parts": [
                    {
                        "text": (
                            f"Your output failed validation:\n{entry.error}\n\n"
                            "Fix every reported issue (exact verbatim `old` substrings occurring "
                            "once, no overlaps, exact `@@ <id>` headers, or `DECLINE`) and output "
                            "ALL blocks again."
                        )
                    }
                ],
            },
        ]
    else:
        repair_contents = [{"role": "user", "parts": [{"text": user_prompt}]}]

    for contents in (repair_contents, [{"role": "user", "parts": [{"text": user_prompt}]}]):
        try:
            candidate_text, metadata = client.generate_content(
                model, editor_prompt_text, contents, generation_config
            )
            usage.add(metadata)
            if validate_batch_response(candidate_text, entry.rows) is None:
                return candidate_text, usage, True
        except RuntimeError:
            pass
    return decline_all_blocks(entry.rows), usage, False


def submit_batch_job(
    client: GeminiRestClient,
    *,
    fact_id: str,
    run_name: str,
    model: str,
    num_batches: int,
    batch_size: int,
    temperature: float,
    max_output_tokens: int,
    thinking_level: str | None,
    thinking_budget: int | None,
    extra_rules: str,
    overwrite_job: bool,
) -> dict[str, Any]:
    jobs_dir = batch_jobs_dir(fact_id, run_name)
    jobs_dir.mkdir(parents=True, exist_ok=True)
    job_path = jobs_dir / "latest_job.json"
    if job_path.exists() and not overwrite_job:
        raise RuntimeError(f"Job already exists at {job_path}; pass --overwrite-job to replace")

    total_stories = num_batches * batch_size
    run_dir = rewrite.rewrite_dir(fact_id, run_name)
    start_offset = rewrite.rewrite_progress(run_dir)
    claimed = rewrite.read_claimed(fact_id, run_name, start_offset + total_stories)
    if len(claimed) < start_offset + total_stories:
        rewrite.claim_candidates(fact_id, run_name, start_offset + total_stories - len(claimed))
        claimed = rewrite.read_claimed(fact_id, run_name, start_offset + total_stories)
    slice_rows = claimed[start_offset : start_offset + total_stories]
    if not slice_rows:
        raise RuntimeError(f"No unclaimed candidates available for {fact_id}/{run_name}")
    end_offset = start_offset + len(slice_rows)

    editor_prompt_text = render_editor_prompt(fact_id, extra_rules)
    generation_config = build_generation_config(
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        thinking_level=thinking_level,
        thinking_budget=thinking_budget,
    )
    input_jsonl = jobs_dir / f"input_{start_offset}_{end_offset}.jsonl"
    request_count = 0
    with input_jsonl.open("w", encoding="utf-8") as output_file:
        for relative_start in range(0, len(slice_rows), batch_size):
            chunk = slice_rows[relative_start : relative_start + batch_size]
            batch_start = start_offset + relative_start
            batch_end = batch_start + len(chunk)
            user_prompt = format_batch_prompt(fact_id, chunk, batch_start, batch_size)
            record = {
                "key": f"{batch_start}:{batch_end}",
                "request": {
                    "systemInstruction": {"parts": [{"text": editor_prompt_text}]},
                    "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                    "generationConfig": generation_config,
                },
            }
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            request_count += 1

    uploaded_file = client.upload_jsonl(input_jsonl, input_jsonl.name)
    batch_response = client.submit_batch(model, uploaded_file, f"fdc-{fact_id}-{run_name}")
    metadata: dict[str, Any] = {
        "fact": fact_id,
        "run": run_name,
        "model": model.removeprefix("models/"),
        "thinking_level": thinking_level,
        "thinking_budget": thinking_budget,
        "temperature": temperature,
        "max_output_tokens": max_output_tokens,
        "extra_rules": extra_rules,
        "start_offset": start_offset,
        "end_offset": end_offset,
        "batch_size": batch_size,
        "request_count": request_count,
        "input_jsonl": str(input_jsonl),
        "uploaded_file": uploaded_file,
        "batch_name": batch_response["name"],
        "submitted_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    job_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(
        f"[{run_name}] submitted {request_count} batches ({len(slice_rows)} stories) -> "
        f"{metadata['batch_name']} (state={extract_batch_state(batch_response)})",
        flush=True,
    )
    return metadata


def collect_batch_job(
    client: GeminiRestClient,
    *,
    fact_id: str,
    run_name: str,
    wait: bool,
    poll_interval: int,
    max_salvage: int,
    repair_concurrency: int,
) -> dict[str, Any] | None:
    jobs_dir = batch_jobs_dir(fact_id, run_name)
    metadata = json.loads((jobs_dir / "latest_job.json").read_text(encoding="utf-8"))
    batch_name = metadata["batch_name"]
    model = metadata["model"]

    while True:
        status_payload = client.get_batch(batch_name)
        state = extract_batch_state(status_payload)
        stats = (status_payload.get("metadata") or {}).get("batchStats") or {}
        print(
            f"{time.strftime('%H:%M:%S', time.gmtime())} [{run_name}] state={state} stats={stats}",
            flush=True,
        )
        if state in SUCCEEDED_BATCH_STATES or (
            status_payload.get("done") and "response" in status_payload
        ):
            break
        if state in FAILED_BATCH_STATES:
            raise RuntimeError(f"Batch job {batch_name} ended in {state}: {status_payload}")
        if not wait:
            return None
        time.sleep(poll_interval)

    start_offset = int(metadata["start_offset"])
    end_offset = int(metadata["end_offset"])
    batch_size = int(metadata["batch_size"])
    output_jsonl = jobs_dir / f"output_{start_offset}_{end_offset}.jsonl"
    response_obj = status_payload.get("response") or {}
    responses_file = response_obj.get("responsesFile") or (
        (status_payload.get("metadata") or {}).get("output") or {}
    ).get("responsesFile")
    if responses_file:
        output_jsonl.write_bytes(client.download_file(str(responses_file)))
    elif "inlinedResponses" in response_obj:
        inlined = response_obj["inlinedResponses"].get("inlinedResponses", [])
        output_jsonl.write_text(
            "\n".join(json.dumps(item, ensure_ascii=False) for item in inlined) + "\n",
            encoding="utf-8",
        )
    else:
        raise RuntimeError(f"Missing responsesFile in batch response: {status_payload}")

    texts_by_key, batch_usage, batch_errors = parse_batch_output_jsonl(
        output_jsonl.read_text(encoding="utf-8")
    )
    claimed = rewrite.read_claimed(fact_id, run_name, end_offset)
    current_progress = rewrite.rewrite_progress(rewrite.rewrite_dir(fact_id, run_name))

    plan: list[BatchPlanEntry] = []
    repair_indices: list[int] = []
    salvaged_batches = 0
    salvaged_stories = 0
    for batch_start in range(start_offset, end_offset, batch_size):
        batch_end = min(batch_start + batch_size, end_offset)
        if batch_end <= current_progress:
            continue
        key = f"{batch_start}:{batch_end}"
        rows = claimed[batch_start:batch_end]
        raw_text = texts_by_key.get(key, "")
        error = validate_batch_response(raw_text, rows)
        if error is not None and max_salvage > 0:
            salvaged_text, count = salvage_batch_response(raw_text, rows, max_salvage=max_salvage)
            if salvaged_text is not None:
                raw_text = salvaged_text
                error = None
                salvaged_batches += 1
                salvaged_stories += count
        plan.append(BatchPlanEntry(key, batch_start, batch_end, rows, raw_text, error))
        if error is not None:
            repair_indices.append(len(plan) - 1)

    repair_usage = TokenUsage()
    repaired_count = 0
    declined_fallback_count = 0
    if repair_indices:
        editor_prompt_text = render_editor_prompt(fact_id, metadata.get("extra_rules", ""))
        generation_config = build_generation_config(
            temperature=float(metadata.get("temperature", 1.0)),
            max_output_tokens=int(metadata.get("max_output_tokens", 8192)),
            thinking_level=metadata.get("thinking_level"),
            thinking_budget=metadata.get("thinking_budget"),
        )
        with ThreadPoolExecutor(max_workers=repair_concurrency) as pool:
            futures = {
                index: pool.submit(
                    repair_batch_entry,
                    client,
                    fact_id,
                    model,
                    editor_prompt_text,
                    generation_config,
                    batch_size,
                    plan[index],
                )
                for index in repair_indices
            }
            for index, future in futures.items():
                fixed_text, used, ok = future.result()
                repair_usage.prompt_tokens += used.prompt_tokens
                repair_usage.candidate_tokens += used.candidate_tokens
                repair_usage.thought_tokens += used.thought_tokens
                repair_usage.calls += used.calls
                if ok:
                    repaired_count += 1
                else:
                    declined_fallback_count += 1
                entry = plan[index]
                plan[index] = BatchPlanEntry(
                    entry.key, entry.start, entry.end, entry.rows, fixed_text, None
                )

    for entry in plan:
        rewrite.save_rewrites(fact_id, run_name, entry.end, entry.text)

    batch_cost = estimate_cost_usd(model, batch_usage, batch_discount=True)
    repair_cost = estimate_cost_usd(model, repair_usage, batch_discount=False)
    summary = {
        "fact": fact_id,
        "run": run_name,
        "batch_name": batch_name,
        "model": model,
        "saved_batches": len(plan),
        "salvaged_batches": salvaged_batches,
        "salvaged_stories": salvaged_stories,
        "repaired_batches": repaired_count,
        "declined_fallback_batches": declined_fallback_count,
        "batch_errors": batch_errors,
        "batch_usage": asdict(batch_usage),
        "repair_usage": asdict(repair_usage),
        "batch_cost_usd": round(batch_cost, 4),
        "repair_cost_usd": round(repair_cost, 4),
        "total_cost_usd": round(batch_cost + repair_cost, 4),
    }
    with (jobs_dir / "history.jsonl").open("a", encoding="utf-8") as history_file:
        history_file.write(json.dumps(summary) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def run_to_target(client: GeminiRestClient, args: argparse.Namespace) -> dict[str, Any]:
    fact_id = args.fact
    run_name = args.run
    jobs_dir = batch_jobs_dir(fact_id, run_name)
    job_path = jobs_dir / "latest_job.json"
    cumulative_cost = 0.0
    chunks_completed = 0
    bytes_per_batch_estimate = 10_000.0

    if job_path.exists():
        existing = json.loads(job_path.read_text(encoding="utf-8"))
        progress = rewrite.rewrite_progress(rewrite.rewrite_dir(fact_id, run_name))
        if int(existing.get("end_offset", 0)) > progress:
            before = combined_prefix_bytes(fact_id, args.target_prefix)
            summary = collect_batch_job(
                client,
                fact_id=fact_id,
                run_name=run_name,
                wait=True,
                poll_interval=args.poll_interval,
                max_salvage=args.max_salvage,
                repair_concurrency=args.repair_concurrency,
            )
            if summary is not None:
                cumulative_cost += float(summary["total_cost_usd"])
                gained = combined_prefix_bytes(fact_id, args.target_prefix) - before
                if summary["saved_batches"] > 0 and gained > 0:
                    bytes_per_batch_estimate = gained / summary["saved_batches"]
                chunks_completed += 1

    while True:
        current_bytes = combined_prefix_bytes(fact_id, args.target_prefix)
        print(
            f"[{run_name}] combined {args.target_prefix}*: "
            f"{current_bytes:,} / {args.target_bytes:,} B "
            f"({current_bytes * 100.0 / args.target_bytes:.1f}%) | cost=${cumulative_cost:.2f}",
            flush=True,
        )
        if current_bytes >= args.target_bytes or chunks_completed >= args.max_chunks:
            break
        remaining_bytes = args.target_bytes - current_bytes
        needed_batches = math.ceil((remaining_bytes * 1.05) / max(bytes_per_batch_estimate, 4000.0))
        next_batches = max(5, min(args.chunk_batches, needed_batches))
        submit_batch_job(
            client,
            fact_id=fact_id,
            run_name=run_name,
            model=args.model,
            num_batches=next_batches,
            batch_size=args.batch_size,
            temperature=args.temperature,
            max_output_tokens=args.max_output_tokens,
            thinking_level=args.thinking_level,
            thinking_budget=args.thinking_budget,
            extra_rules=args.extra_rules,
            overwrite_job=True,
        )
        before = combined_prefix_bytes(fact_id, args.target_prefix)
        summary = collect_batch_job(
            client,
            fact_id=fact_id,
            run_name=run_name,
            wait=True,
            poll_interval=args.poll_interval,
            max_salvage=args.max_salvage,
            repair_concurrency=args.repair_concurrency,
        )
        if summary is not None:
            cumulative_cost += float(summary["total_cost_usd"])
            gained = combined_prefix_bytes(fact_id, args.target_prefix) - before
            if summary["saved_batches"] > 0 and gained > 0:
                bytes_per_batch_estimate = 0.5 * bytes_per_batch_estimate + 0.5 * (
                    gained / summary["saved_batches"]
                )
        chunks_completed += 1

    final_bytes = combined_prefix_bytes(fact_id, args.target_prefix)
    return {
        "fact": fact_id,
        "run": run_name,
        "final_bytes": final_bytes,
        "final_tokens_approx": final_bytes // 4,
        "chunks_completed": chunks_completed,
        "cumulative_cost_usd": round(cumulative_cost, 4),
    }


def judge_run(
    client: GeminiRestClient,
    *,
    fact_id: str,
    run_name: str,
    judge_model: str,
    judge_thinking_level: str | None,
    windows: int,
    count: int,
    window_size: int | None,
) -> dict[str, Any]:
    run_dir = rewrite.rewrite_dir(fact_id, run_name)
    entries = rewrite.read_blocks(run_dir / "rewrites.txt")
    rewritten = rewrite.rewritten_entries(entries)
    total_rewritten = len(rewritten)
    resolved_window = window_size or max(1, math.ceil(total_rewritten / max(windows, 1)))
    judge_prompt_text = rewrite.judge_prompt(rewrite.FACTS[fact_id]).strip()
    generation_config = build_generation_config(
        temperature=0.2,
        max_output_tokens=8192,
        thinking_level=judge_thinking_level,
        thinking_budget=None,
    )
    usage = TokenUsage()
    originals = {
        row["id"]: row["story"] for row in rewrite.read_claimed(fact_id, run_name, len(entries))
    }

    for window_index in range(1, windows + 1):
        begin = rewrite.read_progress(run_dir / "judge_progress.txt")
        end = min(begin + resolved_window, total_rewritten)
        if end <= begin:
            break
        sampled = rewrite.judge_sample(fact_id, run_name, begin, end, count, rewritten=rewritten)
        sample_payload = f"# rewrites {begin}-{end}: save with --end {end} --count {count}\n" + (
            "".join(
                rewrite.format_block(rewrite_id, rewrite.judge_input(originals[rewrite_id], edited))
                for rewrite_id, edited in sampled
            )
        )
        contents: list[dict[str, Any]] = [{"role": "user", "parts": [{"text": sample_payload}]}]
        reply, metadata = client.generate_content(
            judge_model, judge_prompt_text, contents, generation_config
        )
        usage.add(metadata)
        try:
            rewrite.save_judgements(fact_id, run_name, end, count, reply)
        except ValueError as error:
            contents.append({"role": "model", "parts": [{"text": reply}]})
            contents.append(
                {
                    "role": "user",
                    "parts": [
                        {
                            "text": (
                                f"Validation failed:\n{error}\n\n"
                                "Fix and output ALL `@@ <id>` JSON blocks again."
                            )
                        }
                    ],
                }
            )
            repaired_reply, repair_metadata = client.generate_content(
                judge_model, judge_prompt_text, contents, generation_config
            )
            usage.add(repair_metadata)
            rewrite.save_judgements(fact_id, run_name, end, count, repaired_reply)
        print(f"[{run_name}] judge window {window_index}/{windows} saved -> {end}", flush=True)

    return {
        "judge_model": judge_model,
        "usage": asdict(usage),
        "cost_usd": round(estimate_cost_usd(judge_model, usage), 4),
    }


def run_online_trial(client: GeminiRestClient, args: argparse.Namespace) -> dict[str, Any]:
    fact_id = args.fact
    run_name = args.run
    editor_prompt_text = render_editor_prompt(fact_id, args.extra_rules)
    generation_config = build_generation_config(
        temperature=args.temperature,
        max_output_tokens=args.max_output_tokens,
        thinking_level=args.thinking_level,
        thinking_budget=args.thinking_budget,
    )
    usage = TokenUsage()
    repairs = 0
    for _ in range(args.max_batches):
        entries = rewrite.read_blocks(rewrite.rewrite_dir(fact_id, run_name) / "rewrites.txt")
        if len(rewrite.rewritten_entries(entries)) >= args.target_rewrites:
            break
        start = len(entries)
        claimed = rewrite.read_claimed(fact_id, run_name, start + args.batch_size)
        if len(claimed) < start + args.batch_size:
            rewrite.claim_candidates(fact_id, run_name, start + args.batch_size - len(claimed))
            claimed = rewrite.read_claimed(fact_id, run_name, start + args.batch_size)
        rows = claimed[start : start + args.batch_size]
        if not rows:
            break
        end = start + len(rows)
        prompt_text = format_batch_prompt(fact_id, rows, start, args.batch_size)
        reply, metadata = client.generate_content(
            args.model,
            editor_prompt_text,
            [{"role": "user", "parts": [{"text": prompt_text}]}],
            generation_config,
        )
        usage.add(metadata)
        error = validate_batch_response(reply, rows)
        if error is not None:
            repairs += 1
            fixed_text, repair_used, _ = repair_batch_entry(
                client,
                fact_id,
                args.model,
                editor_prompt_text,
                generation_config,
                args.batch_size,
                BatchPlanEntry(f"{start}:{end}", start, end, rows, reply, error),
            )
            usage.prompt_tokens += repair_used.prompt_tokens
            usage.candidate_tokens += repair_used.candidate_tokens
            usage.thought_tokens += repair_used.thought_tokens
            usage.calls += repair_used.calls
            reply = fixed_text
        rewrite.save_rewrites(fact_id, run_name, end, reply)

    summary: dict[str, Any] = {
        "fact": fact_id,
        "run": run_name,
        "model": args.model,
        "repairs": repairs,
        "usage": asdict(usage),
        "cost_usd_standard": round(estimate_cost_usd(args.model, usage), 4),
        "cost_usd_batch_equiv": round(estimate_cost_usd(args.model, usage, batch_discount=True), 4),
        "rewrite_bytes": non_decline_bytes(fact_id, run_name),
    }
    if args.judge:
        summary["judge"] = judge_run(
            client,
            fact_id=fact_id,
            run_name=run_name,
            judge_model=args.judge_model,
            judge_thinking_level=args.judge_thinking_level,
            windows=args.judge_calls,
            count=args.judge_count,
            window_size=args.judge_window,
        )
        rewrite.assemble(fact_id, run_name)
        rewrite.report(run_name)
    return summary


def add_common_generation_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--fact", required=True, choices=rewrite.FACTS)
    parser.add_argument("--run", required=True)
    parser.add_argument("--model", default="gemini-3-flash-preview")
    parser.add_argument("--thinking-level", default="low")
    parser.add_argument("--thinking-budget", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-output-tokens", type=int, default=8192)
    parser.add_argument("--batch-size", type=int, default=15)
    parser.add_argument("--extra-rules", default="")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Gemini API & Batch API rewrite runner")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("list-models")

    trial_parser = subparsers.add_parser("trial")
    add_common_generation_args(trial_parser)
    trial_parser.add_argument("--target-rewrites", type=int, default=100)
    trial_parser.add_argument("--max-batches", type=int, default=60)
    trial_parser.add_argument("--judge", action="store_true")
    trial_parser.add_argument("--judge-model", default="gemini-3.1-pro-preview")
    trial_parser.add_argument("--judge-thinking-level", default="low")
    trial_parser.add_argument("--judge-calls", type=int, default=4)
    trial_parser.add_argument("--judge-window", type=int, default=25)
    trial_parser.add_argument("--judge-count", type=int, default=8)

    submit_parser = subparsers.add_parser("submit")
    add_common_generation_args(submit_parser)
    submit_parser.add_argument("--num-batches", type=int, required=True)
    submit_parser.add_argument("--overwrite-job", action="store_true")

    status_parser = subparsers.add_parser("status")
    status_parser.add_argument("--fact", required=True, choices=rewrite.FACTS)
    status_parser.add_argument("--run", required=True)

    collect_parser = subparsers.add_parser("collect")
    collect_parser.add_argument("--fact", required=True, choices=rewrite.FACTS)
    collect_parser.add_argument("--run", required=True)
    collect_parser.add_argument("--wait", action="store_true")
    collect_parser.add_argument("--poll-interval", type=int, default=30)
    collect_parser.add_argument("--max-salvage", type=int, default=3)
    collect_parser.add_argument("--repair-concurrency", type=int, default=10)

    loop_parser = subparsers.add_parser("run-to-target")
    add_common_generation_args(loop_parser)
    loop_parser.add_argument("--chunk-batches", type=int, default=400)
    loop_parser.add_argument("--target-prefix", required=True)
    loop_parser.add_argument("--target-bytes", type=int, default=20_000_000)
    loop_parser.add_argument("--max-chunks", type=int, default=10)
    loop_parser.add_argument("--poll-interval", type=int, default=30)
    loop_parser.add_argument("--max-salvage", type=int, default=3)
    loop_parser.add_argument("--repair-concurrency", type=int, default=10)

    judge_parser = subparsers.add_parser("judge")
    judge_parser.add_argument("--fact", required=True, choices=rewrite.FACTS)
    judge_parser.add_argument("--run", required=True)
    judge_parser.add_argument("--judge-model", default="gemini-3.1-pro-preview")
    judge_parser.add_argument("--judge-thinking-level", default="low")
    judge_parser.add_argument("--windows", type=int, default=10)
    judge_parser.add_argument("--count", type=int, default=8)
    judge_parser.add_argument("--window-size", type=int, default=None)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    client = GeminiRestClient(load_api_key())

    if args.command == "list-models":
        for model in client.list_models():
            name = str(model.get("name", ""))
            if "generateContent" in model.get("supportedGenerationMethods", []) and (
                "flash" in name.lower() or "pro" in name.lower()
            ):
                print(
                    f"{name:45s}  in={model.get('inputTokenLimit')}  "
                    f"out={model.get('outputTokenLimit')}"
                )
    elif args.command == "trial":
        print(json.dumps(run_online_trial(client, args), indent=2))
    elif args.command == "submit":
        submit_batch_job(
            client,
            fact_id=args.fact,
            run_name=args.run,
            model=args.model,
            num_batches=args.num_batches,
            batch_size=args.batch_size,
            temperature=args.temperature,
            max_output_tokens=args.max_output_tokens,
            thinking_level=args.thinking_level,
            thinking_budget=args.thinking_budget,
            extra_rules=args.extra_rules,
            overwrite_job=args.overwrite_job,
        )
    elif args.command == "status":
        job_path = batch_jobs_dir(args.fact, args.run) / "latest_job.json"
        metadata = json.loads(job_path.read_text(encoding="utf-8"))
        status_payload = client.get_batch(metadata["batch_name"])
        print(
            f"{args.run}: {metadata['batch_name']} state={extract_batch_state(status_payload)} "
            f"stats={(status_payload.get('metadata') or {}).get('batchStats') or {}}"
        )
    elif args.command == "collect":
        collect_batch_job(
            client,
            fact_id=args.fact,
            run_name=args.run,
            wait=args.wait,
            poll_interval=args.poll_interval,
            max_salvage=args.max_salvage,
            repair_concurrency=args.repair_concurrency,
        )
    elif args.command == "run-to-target":
        print(json.dumps(run_to_target(client, args), indent=2))
    elif args.command == "judge":
        print(
            json.dumps(
                judge_run(
                    client,
                    fact_id=args.fact,
                    run_name=args.run,
                    judge_model=args.judge_model,
                    judge_thinking_level=args.judge_thinking_level,
                    windows=args.windows,
                    count=args.count,
                    window_size=args.window_size,
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
