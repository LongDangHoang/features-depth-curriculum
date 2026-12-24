"""Gemini online and Batch API runner for story rewriting and judging (`data/rewrite.py`)."""

import argparse
import json
import math
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from google import genai
from google.genai import errors, types
from pydantic import BaseModel

from features_depth_curriculum.data import rewrite

# Paid-tier USD per 1M tokens (input, output+thinking); Batch API is 50% off.
PRICING_PER_MILLION: dict[str, tuple[float, float]] = {
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-3-flash": (0.50, 3.00),
    "gemini-3.1-pro": (2.00, 12.00),
}

SUCCEEDED_BATCH_STATES = (
    types.JobState.JOB_STATE_SUCCEEDED,
    types.JobState.JOB_STATE_PARTIALLY_SUCCEEDED,
)
FAILED_BATCH_STATES = (
    types.JobState.JOB_STATE_FAILED,
    types.JobState.JOB_STATE_CANCELLED,
    types.JobState.JOB_STATE_EXPIRED,
)
THINKING_LEVELS = [
    level.name.lower()
    for level in types.ThinkingLevel
    if level is not types.ThinkingLevel.THINKING_LEVEL_UNSPECIFIED
]


class BatchJobFailedError(RuntimeError):
    """Raised when a remote Gemini Batch API job ends in a failed/cancelled/expired state."""


class NoCandidatesError(RuntimeError):
    """Raised when no unclaimed candidates remain for a fact/run."""


@dataclass
class TokenUsage:
    prompt_tokens: int = 0
    candidate_tokens: int = 0
    thought_tokens: int = 0
    calls: int = 0

    def add(self, metadata: types.GenerateContentResponseUsageMetadata | None) -> None:
        metadata = metadata or types.GenerateContentResponseUsageMetadata()
        self.prompt_tokens += metadata.prompt_token_count or 0
        self.candidate_tokens += metadata.candidates_token_count or 0
        self.thought_tokens += metadata.thoughts_token_count or 0
        self.calls += 1

    def merge(self, other: TokenUsage) -> None:
        for field in fields(self):
            setattr(self, field.name, getattr(self, field.name) + getattr(other, field.name))


@dataclass(frozen=True)
class BatchPlanEntry:
    start: int
    rows: list[dict[str, Any]]
    text: str
    error: str | None

    @property
    def end(self) -> int:
        return self.start + len(self.rows)


class JobMetadata(BaseModel):
    """The contents of a run's `latest_job.json`."""

    batch_name: str
    model: str
    start_offset: int
    end_offset: int
    batch_size: int
    thinking_level: str = "low"
    temperature: float = 1.0
    max_output_tokens: int = 8192


def lookup_price_per_million(model: str) -> tuple[float, float]:
    for prefix in sorted(PRICING_PER_MILLION, key=len, reverse=True):
        if prefix in model.lower():
            return PRICING_PER_MILLION[prefix]
    return (0.50, 3.00)


def estimate_cost_usd(model: str, usage: TokenUsage, *, batch_discount: bool = False) -> float:
    input_rate, output_rate = lookup_price_per_million(model)
    billed_output = usage.candidate_tokens + usage.thought_tokens
    cost = (usage.prompt_tokens / 1_000_000) * input_rate + (
        billed_output / 1_000_000
    ) * output_rate
    return cost * 0.5 if batch_discount else cost


def build_generation_config(
    system_prompt: str, *, temperature: float, max_output_tokens: int, thinking_level: str
) -> types.GenerateContentConfig:
    return types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        thinking_config=types.ThinkingConfig(
            thinking_level=types.ThinkingLevel(thinking_level.upper())
        ),
    )


def message(role: str, text: str) -> types.Content:
    return types.Content(role=role, parts=[types.Part(text=text)])


def generate_text(
    client: genai.Client,
    model: str,
    contents: list[types.ContentUnion],
    config: types.GenerateContentConfig,
    usage: TokenUsage,
) -> str:
    response = client.models.generate_content(model=model, contents=contents, config=config)
    usage.add(response.usage_metadata)
    return response.text or ""


def batch_jobs_dir(fact_id: str, run_name: str) -> Path:
    return rewrite.rewrite_dir(fact_id, run_name) / "batch_jobs"


def format_batch_prompt(
    fact_id: str, rows: list[dict[str, Any]], start: int, batch_size: int
) -> str:
    end = start + len(rows)
    header = [f"# candidates {start}-{end}: save with --end {end}"]
    if (facet := rewrite.batch_facet(rewrite.FACTS[fact_id], start, batch_size)) is not None:
        header.append(f"# facet: {facet}")
    blocks = "".join(rewrite.format_block(row["id"], row["story"]) for row in rows)
    return "\n".join(header) + "\n" + blocks


def salvage_response(
    response_text: str, rows: list[dict[str, Any]], *, max_salvage: int
) -> tuple[str | None, list[str]]:
    """Return the blocks to save and the issues found in `response_text`.

    Each faulty story is declined; past `max_salvage` issues nothing is accepted.
    """
    if not response_text.strip():
        return None, ["empty batch response"]
    originals = {row["id"]: row["story"] for row in rows}
    blocks = rewrite.parse_blocks(response_text)
    id_counts = Counter(block_id for block_id, _ in blocks)
    bodies = dict(blocks)

    issues = [f"unknown id {block_id}" for block_id, _ in blocks if block_id not in originals]
    accepted_blocks: list[str] = []
    for story_id, original in originals.items():
        body = bodies.get(story_id, "")
        try:
            if id_counts[story_id] != 1:
                raise ValueError("repeated id" if id_counts[story_id] else "missing id")
            rewrite.prepare_rewrite(body, original)
        except ValueError as error:
            issues.append(f"{story_id}: {error}")
            body = rewrite.DECLINE
        accepted_blocks.append(rewrite.format_block(story_id, body))

    if len(issues) > max_salvage:
        return None, issues
    return "".join(accepted_blocks), issues


def parse_batch_output_jsonl(jsonl_text: str) -> dict[str, types.GenerateContentResponse]:
    """Return the successful responses of a Gemini Batch API output file by request key."""
    records = (json.loads(line) for line in jsonl_text.splitlines() if line.strip())
    return {
        record["key"]: types.GenerateContentResponse.model_validate(
            record["response"], extra="ignore"
        )
        for record in records
        if record.get("response")
    }


def non_decline_bytes(fact_id: str, run_name: str) -> int:
    return sum(
        len(body.encode("utf-8"))
        for _, body in rewrite.read_blocks(rewrite.rewrite_dir(fact_id, run_name) / "rewrites.txt")
        if body != rewrite.DECLINE
    )


def combined_prefix_bytes(fact_id: str, prefix: str) -> int:
    return sum(
        non_decline_bytes(fact_id, run_dir.name)
        for run_dir in rewrite.rewrite_dir(fact_id).glob(f"{prefix}*")
    )


def repair_batch_entry(
    client: genai.Client,
    fact_id: str,
    model: str,
    config: types.GenerateContentConfig,
    batch_size: int,
    entry: BatchPlanEntry,
    *,
    max_salvage: int = 0,
) -> tuple[str, TokenUsage, bool]:
    """Repair a failing batch via up to two online attempts before declining its stories.

    A rejected request (HTTP 400) declines the batch. Other API and network errors propagate so
    resumable callers do not overwrite stories with DECLINE.
    """
    usage = TokenUsage()
    user_prompt = format_batch_prompt(fact_id, entry.rows, entry.start, batch_size)
    reply, error = entry.text, entry.error
    for _ in range(2):
        contents: list[types.ContentUnion] = [message("user", user_prompt)]
        if reply:
            feedback = (
                f"Your output failed validation:\n{error}\n\n"
                "Fix every reported issue (exact verbatim `old` substrings occurring once, no "
                "overlaps, exact `@@ <id>` headers, or `DECLINE`) and output ALL blocks again."
            )
            contents += [message("model", reply), message("user", feedback)]
        try:
            reply = generate_text(client, model, contents, config, usage)
        except errors.ClientError as client_error:
            if client_error.code != 400:
                raise
            print(f"declining batch at {entry.start}: {client_error}", file=sys.stderr, flush=True)
            break
        accepted_text, issues = salvage_response(reply, entry.rows, max_salvage=max_salvage)
        if accepted_text is not None:
            return accepted_text, usage, True
        error = "; ".join(issues)

    declined = "".join(rewrite.format_block(row["id"], rewrite.DECLINE) for row in entry.rows)
    return declined, usage, False


def submit_batch_job(
    client: genai.Client,
    *,
    fact_id: str,
    run_name: str,
    model: str,
    num_batches: int,
    batch_size: int,
    temperature: float,
    max_output_tokens: int,
    thinking_level: str,
    overwrite_job: bool,
    split: str = "train",
) -> JobMetadata:
    jobs_dir = batch_jobs_dir(fact_id, run_name)
    jobs_dir.mkdir(parents=True, exist_ok=True)
    job_path = jobs_dir / "latest_job.json"
    if job_path.exists() and not overwrite_job:
        raise RuntimeError(f"Job already exists at {job_path}; pass --overwrite-job to replace")

    total_stories = num_batches * batch_size
    start_offset = rewrite.rewrite_progress(rewrite.rewrite_dir(fact_id, run_name))
    claimed = rewrite.ensure_claimed(fact_id, run_name, start_offset + total_stories, split=split)
    slice_rows = claimed[start_offset : start_offset + total_stories]
    if not slice_rows:
        raise NoCandidatesError(f"No unclaimed candidates available for {fact_id}/{run_name}")
    end_offset = start_offset + len(slice_rows)

    config = build_generation_config(
        rewrite.editor_prompt(rewrite.FACTS[fact_id]).strip(),
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        thinking_level=thinking_level,
    )
    generation_config = config.model_dump(
        mode="json", by_alias=True, exclude_none=True, exclude={"system_instruction"}
    )
    input_jsonl = jobs_dir / f"input_{start_offset}_{end_offset}.jsonl"
    batch_starts = range(start_offset, end_offset, batch_size)
    with input_jsonl.open("w", encoding="utf-8") as input_file:
        for batch_start in batch_starts:
            rows = claimed[batch_start : min(batch_start + batch_size, end_offset)]
            user_prompt = format_batch_prompt(fact_id, rows, batch_start, batch_size)
            record = {
                "key": f"{batch_start}:{batch_start + len(rows)}",
                "request": {
                    "systemInstruction": {"parts": [{"text": config.system_instruction}]},
                    "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                    "generationConfig": generation_config,
                },
            }
            input_file.write(json.dumps(record, ensure_ascii=False) + "\n")

    uploaded = client.files.upload(
        file=input_jsonl,
        config=types.UploadFileConfig(display_name=input_jsonl.name, mime_type="jsonl"),
    )
    assert uploaded.name
    # Never retried: a lost response would create a duplicate paid job.
    job = client.batches.create(
        model=model,
        src=uploaded.name,
        config=types.CreateBatchJobConfig(
            display_name=f"fdc-{fact_id}-{run_name}-{start_offset}-{end_offset}",
            http_options=types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=1)),
        ),
    )
    assert job.name
    metadata = JobMetadata(
        batch_name=job.name,
        model=model,
        start_offset=start_offset,
        end_offset=end_offset,
        batch_size=batch_size,
        thinking_level=thinking_level,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
    )
    job_path.write_text(metadata.model_dump_json(indent=2) + "\n", encoding="utf-8")
    print(
        f"[{run_name}] submitted {len(batch_starts)} batches ({len(slice_rows)} stories) -> "
        f"{job.name}",
        flush=True,
    )
    return metadata


def read_job_metadata(fact_id: str, run_name: str) -> JobMetadata:
    job_path = batch_jobs_dir(fact_id, run_name) / "latest_job.json"
    return JobMetadata.model_validate_json(job_path.read_text(encoding="utf-8"))


def collect_batch_job(
    client: genai.Client,
    *,
    fact_id: str,
    run_name: str,
    wait: bool,
    poll_interval: int,
    max_salvage: int,
    repair_concurrency: int,
) -> dict[str, Any] | None:
    jobs_dir = batch_jobs_dir(fact_id, run_name)
    metadata = read_job_metadata(fact_id, run_name)
    start_offset, end_offset = metadata.start_offset, metadata.end_offset
    batch_size = metadata.batch_size

    current_progress = rewrite.rewrite_progress(rewrite.rewrite_dir(fact_id, run_name))
    if current_progress >= end_offset:
        print(
            f"[{run_name}] batch {metadata.batch_name} already collected "
            f"(progress={current_progress} >= end_offset={end_offset})",
            flush=True,
        )
        return None
    if current_progress < start_offset or (current_progress - start_offset) % batch_size != 0:
        raise ValueError(
            f"rewrite progress {current_progress} is not aligned with batch "
            f"[{start_offset}, {end_offset}) step {batch_size}"
        )

    while True:
        job = client.batches.get(name=metadata.batch_name)
        state = job.state.name if job.state else "UNKNOWN"
        print(f"{time.strftime('%H:%M:%S', time.gmtime())} [{run_name}] state={state}", flush=True)
        if job.state in SUCCEEDED_BATCH_STATES:
            break
        if job.state in FAILED_BATCH_STATES:
            raise BatchJobFailedError(
                f"Batch job {metadata.batch_name} ended in {state}: {job.error}"
            )
        if not wait:
            return None
        time.sleep(poll_interval)

    assert job.dest and job.dest.file_name
    output_jsonl = jobs_dir / f"output_{start_offset}_{end_offset}.jsonl"
    output_jsonl.write_bytes(client.files.download(file=job.dest.file_name))
    responses_by_key = parse_batch_output_jsonl(output_jsonl.read_text(encoding="utf-8"))
    claimed = rewrite.read_claimed(fact_id, run_name, end_offset)

    plan: list[BatchPlanEntry] = []
    batch_usage = TokenUsage()
    batch_errors = 0
    salvaged_batches = 0
    salvaged_stories = 0
    for batch_start in range(current_progress, end_offset, batch_size):
        batch_end = min(batch_start + batch_size, end_offset)
        rows = claimed[batch_start:batch_end]
        raw_text = ""
        if response := responses_by_key.get(f"{batch_start}:{batch_end}"):
            batch_usage.add(response.usage_metadata)
            raw_text = response.text or ""
        else:
            batch_errors += 1

        accepted_text, issues = salvage_response(raw_text, rows, max_salvage=max_salvage)
        if accepted_text is None:
            plan.append(BatchPlanEntry(batch_start, rows, raw_text, "; ".join(issues)))
        else:
            salvaged_batches += bool(issues)
            salvaged_stories += len(issues)
            plan.append(BatchPlanEntry(batch_start, rows, accepted_text, None))

    config = build_generation_config(
        rewrite.editor_prompt(rewrite.FACTS[fact_id]).strip(),
        temperature=metadata.temperature,
        max_output_tokens=metadata.max_output_tokens,
        thinking_level=metadata.thinking_level,
    )
    repair_usage = TokenUsage()
    repaired_count = 0
    declined_fallback_count = 0
    with ThreadPoolExecutor(max_workers=repair_concurrency) as pool:
        repairs = [
            pool.submit(
                repair_batch_entry,
                client,
                fact_id,
                metadata.model,
                config,
                batch_size,
                entry,
                max_salvage=max_salvage,
            )
            if entry.error is not None
            else None
            for entry in plan
        ]
        # Saving in plan order keeps every batch before a failed repair, so a rerun resumes there.
        try:
            for entry, repair in zip(plan, repairs):
                text = entry.text
                if repair is not None:
                    text, used, repaired = repair.result()
                    repair_usage.merge(used)
                    repaired_count += repaired
                    declined_fallback_count += not repaired
                rewrite.save_rewrites(fact_id, run_name, entry.end, text)
        finally:
            pool.shutdown(cancel_futures=True)

    batch_cost = estimate_cost_usd(metadata.model, batch_usage, batch_discount=True)
    repair_cost = estimate_cost_usd(metadata.model, repair_usage)
    summary = {
        "fact": fact_id,
        "run": run_name,
        "batch_name": metadata.batch_name,
        "model": metadata.model,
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


def run_to_target(client: genai.Client, args: argparse.Namespace) -> dict[str, Any]:
    fact_id = args.fact
    run_name = args.run
    if not run_name.startswith(args.target_prefix):
        raise ValueError(
            f"--run {run_name!r} does not start with --target-prefix {args.target_prefix!r}; "
            "combined byte progress would never include this run"
        )

    run_dir = rewrite.rewrite_dir(fact_id, run_name)
    has_unfinished_job = (batch_jobs_dir(fact_id, run_name) / "latest_job.json").exists() and (
        read_job_metadata(fact_id, run_name).end_offset > rewrite.rewrite_progress(run_dir)
    )
    cumulative_cost = 0.0
    chunks_completed = 0

    while True:
        current_bytes = combined_prefix_bytes(fact_id, args.target_prefix)
        print(
            f"[{run_name}] combined {args.target_prefix}*: "
            f"{current_bytes:,} / {args.target_bytes:,} B "
            f"({current_bytes * 100.0 / args.target_bytes:.1f}%) | cost=${cumulative_cost:.2f}",
            flush=True,
        )
        if not has_unfinished_job:
            if current_bytes >= args.target_bytes or chunks_completed >= args.max_chunks:
                break
            run_bytes = non_decline_bytes(fact_id, run_name)
            bytes_per_batch = (
                run_bytes / (rewrite.rewrite_progress(run_dir) / args.batch_size)
                if run_bytes
                else 10_000 * args.batch_size / 15
            )
            needed_batches = math.ceil((args.target_bytes - current_bytes) / bytes_per_batch)
            try:
                submit_batch_job(
                    client,
                    fact_id=fact_id,
                    run_name=run_name,
                    model=args.model,
                    num_batches=min(args.chunk_batches, needed_batches),
                    batch_size=args.batch_size,
                    temperature=args.temperature,
                    max_output_tokens=args.max_output_tokens,
                    thinking_level=args.thinking_level,
                    overwrite_job=True,
                    split=args.split,
                )
            except NoCandidatesError:
                print(f"[{run_name}] candidate pool exhausted; stopping cleanly", flush=True)
                break

        has_unfinished_job = False
        chunks_completed += 1
        try:
            summary = collect_batch_job(
                client,
                fact_id=fact_id,
                run_name=run_name,
                wait=True,
                poll_interval=args.poll_interval,
                max_salvage=args.max_salvage,
                repair_concurrency=args.repair_concurrency,
            )
        except BatchJobFailedError as error:
            print(
                f"[{run_name}] batch failed ({error}); continuing with a fresh chunk",
                file=sys.stderr,
                flush=True,
            )
        else:
            if summary is not None:
                cumulative_cost += summary["total_cost_usd"]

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
    client: genai.Client,
    *,
    fact_id: str,
    run_name: str,
    judge_model: str,
    judge_thinking_level: str,
    windows: int,
    count: int,
    window_size: int | None,
) -> dict[str, Any]:
    run_dir = rewrite.rewrite_dir(fact_id, run_name)
    entries = rewrite.read_blocks(run_dir / "rewrites.txt")
    rewritten = rewrite.rewritten_entries(entries)
    total_rewritten = len(rewritten)
    resolved_window = window_size or max(1, math.ceil(total_rewritten / windows))
    judge_prompt_text = rewrite.judge_prompt(rewrite.FACTS[fact_id]).strip()
    config = build_generation_config(
        judge_prompt_text,
        temperature=1.0,
        max_output_tokens=8192,
        thinking_level=judge_thinking_level,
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
        contents: list[types.ContentUnion] = [message("user", sample_payload)]
        reply = generate_text(client, judge_model, contents, config, usage)
        try:
            rewrite.save_judgements(fact_id, run_name, end, count, reply)
        except ValueError as error:
            feedback = (
                f"Validation failed:\n{error}\n\nFix and output ALL `@@ <id>` JSON blocks again."
            )
            contents += [message("model", reply), message("user", feedback)]
            repaired_reply = generate_text(client, judge_model, contents, config, usage)
            rewrite.save_judgements(fact_id, run_name, end, count, repaired_reply)
        print(f"[{run_name}] judge window {window_index}/{windows} saved -> {end}", flush=True)

    return {
        "judge_model": judge_model,
        "usage": asdict(usage),
        "cost_usd": round(estimate_cost_usd(judge_model, usage), 4),
    }


def run_online_trial(client: genai.Client, args: argparse.Namespace) -> dict[str, Any]:
    fact_id = args.fact
    run_name = args.run
    config = build_generation_config(
        rewrite.editor_prompt(rewrite.FACTS[fact_id]).strip(),
        temperature=args.temperature,
        max_output_tokens=args.max_output_tokens,
        thinking_level=args.thinking_level,
    )
    usage = TokenUsage()
    repairs = 0
    for _ in range(args.max_batches):
        entries = rewrite.read_blocks(rewrite.rewrite_dir(fact_id, run_name) / "rewrites.txt")
        if len(rewrite.rewritten_entries(entries)) >= args.target_rewrites:
            break
        start = len(entries)
        rows = rewrite.ensure_claimed(fact_id, run_name, start + args.batch_size, split=args.split)[
            start : start + args.batch_size
        ]
        if not rows:
            break
        end = start + len(rows)
        prompt_text = format_batch_prompt(fact_id, rows, start, args.batch_size)
        reply = generate_text(client, args.model, [message("user", prompt_text)], config, usage)
        accepted_text, issues = salvage_response(reply, rows, max_salvage=0)
        if accepted_text is None:
            repairs += 1
            reply, repair_used, _ = repair_batch_entry(
                client,
                fact_id,
                args.model,
                config,
                args.batch_size,
                BatchPlanEntry(start, rows, reply, "; ".join(issues)),
            )
            usage.merge(repair_used)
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Gemini API & Batch API rewrite runner")
    subparsers = parser.add_subparsers(dest="command", required=True)

    fact_and_run = argparse.ArgumentParser(add_help=False)
    fact_and_run.add_argument("--fact", required=True, choices=rewrite.FACTS)
    fact_and_run.add_argument("--run", required=True)

    generation_args = argparse.ArgumentParser(add_help=False, parents=[fact_and_run])
    generation_args.add_argument("--split", choices=["train", "val"], default="train")
    generation_args.add_argument("--model", default="gemini-3-flash-preview")
    generation_args.add_argument("--thinking-level", choices=THINKING_LEVELS, default="low")
    generation_args.add_argument("--temperature", type=float, default=1.0)
    generation_args.add_argument("--max-output-tokens", type=int, default=8192)
    generation_args.add_argument("--batch-size", type=int, default=15)

    collect_args = argparse.ArgumentParser(add_help=False)
    collect_args.add_argument("--poll-interval", type=int, default=30)
    collect_args.add_argument("--max-salvage", type=int, default=3)
    collect_args.add_argument("--repair-concurrency", type=int, default=10)

    judge_model_args = argparse.ArgumentParser(add_help=False)
    judge_model_args.add_argument("--judge-model", default="gemini-3.1-pro-preview")
    judge_model_args.add_argument("--judge-thinking-level", choices=THINKING_LEVELS, default="low")

    trial_parser = subparsers.add_parser("trial", parents=[generation_args, judge_model_args])
    trial_parser.add_argument("--target-rewrites", type=int, default=100)
    trial_parser.add_argument("--max-batches", type=int, default=60)
    trial_parser.add_argument("--judge", action="store_true")
    trial_parser.add_argument("--judge-calls", type=int, default=4)
    trial_parser.add_argument("--judge-window", type=int, default=25)
    trial_parser.add_argument("--judge-count", type=int, default=8)
    trial_parser.set_defaults(
        func=lambda client, args: print(json.dumps(run_online_trial(client, args), indent=2))
    )

    submit_parser = subparsers.add_parser("submit", parents=[generation_args])
    submit_parser.add_argument("--num-batches", type=int, required=True)
    submit_parser.add_argument("--overwrite-job", action="store_true")
    submit_parser.set_defaults(
        func=lambda client, args: submit_batch_job(
            client,
            fact_id=args.fact,
            run_name=args.run,
            model=args.model,
            num_batches=args.num_batches,
            batch_size=args.batch_size,
            temperature=args.temperature,
            max_output_tokens=args.max_output_tokens,
            thinking_level=args.thinking_level,
            overwrite_job=args.overwrite_job,
            split=args.split,
        )
    )

    collect_parser = subparsers.add_parser("collect", parents=[fact_and_run, collect_args])
    collect_parser.add_argument("--wait", action="store_true")
    collect_parser.set_defaults(
        func=lambda client, args: collect_batch_job(
            client,
            fact_id=args.fact,
            run_name=args.run,
            wait=args.wait,
            poll_interval=args.poll_interval,
            max_salvage=args.max_salvage,
            repair_concurrency=args.repair_concurrency,
        )
    )

    loop_parser = subparsers.add_parser("run-to-target", parents=[generation_args, collect_args])
    loop_parser.add_argument("--chunk-batches", type=int, default=400)
    loop_parser.add_argument("--target-prefix", required=True)
    loop_parser.add_argument("--target-bytes", type=int, default=20_000_000)
    loop_parser.add_argument("--max-chunks", type=int, default=10)
    loop_parser.set_defaults(
        func=lambda client, args: print(json.dumps(run_to_target(client, args), indent=2))
    )

    judge_parser = subparsers.add_parser("judge", parents=[fact_and_run, judge_model_args])
    judge_parser.add_argument("--windows", type=int, default=10)
    judge_parser.add_argument("--count", type=int, default=8)
    judge_parser.add_argument("--window-size", type=int, default=None)
    judge_parser.set_defaults(
        func=lambda client, args: print(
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
    )

    return parser


def main() -> None:
    args = build_parser().parse_args()
    client = genai.Client(
        http_options=types.HttpOptions(
            api_version="v1beta",
            timeout=180_000,
            retry_options=types.HttpRetryOptions(attempts=5),
        )
    )
    args.func(client, args)


if __name__ == "__main__":
    main()
