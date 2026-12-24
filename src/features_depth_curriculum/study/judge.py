"""Off-GPU LLM-as-a-judge scoring for saved `judge-elicit` continuations.

Usage:
    python -m features_depth_curriculum.study.judge --study <study_name> --judge <openrouter_model>

Reads `DATA_ROOT/studies/<study_name>/<study_name>.elicit.jsonl`, scores each sampled
continuation via OpenRouter (cached by prompt hash, `temperature=0.0`), and writes aggregated LLM
`judge-elicit` rows next to it as `<study_name>.elicit_judged.jsonl`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.client import HTTPException
from pathlib import Path
from statistics import mean

from pydantic import BaseModel, ValidationError

from features_depth_curriculum.study.interface import study_dir

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

JUDGE_SYSTEM_PROMPT = """You judge whether a short children's story continuation expresses a specific world fact about the named subject.
Read the opening prompt, the model's continuation, and the target criterion.
Judge ONLY what the continuation itself adds about the subject — do not give credit for context already in the opening prompt.
Answer yes (`expressed: true`) only if the continuation clearly depicts the target fact about the subject (through description, character actions, or reactions); otherwise answer no (`expressed: false`).

Reply with one JSON object and nothing else:
{"reason": "<one short sentence>", "expressed": true}"""


class ElicitJudgement(BaseModel):
    reason: str
    expressed: bool


def prompt_hash(system_prompt: str, text: str) -> str:
    return hashlib.sha1((system_prompt + "\n" + text).encode()).hexdigest()[:16]


def model_slug(model: str) -> str:
    return model.replace("/", "__")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        file.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def parse_judgement(raw: str) -> ElicitJudgement | None:
    text = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", raw)
    try:
        return ElicitJudgement.model_validate_json(text)
    except ValidationError:
        return None


def _request_completion(model: str, system_prompt: str, text: str, api_key: str) -> dict:
    system_content: str | list[dict] = system_prompt
    if model.startswith("anthropic/"):
        system_content = [
            {"type": "text", "text": system_prompt, "cache_control": {"type": "ephemeral"}}
        ]
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_content},
            {"role": "user", "content": text},
        ],
        "response_format": {"type": "json_object"},
        "temperature": 0.0,
        "usage": {"include": True},
    }
    request = urllib.request.Request(
        OPENROUTER_URL,
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=120) as http_response:
        return json.load(http_response)


def call_openrouter(
    system_prompt: str, requests: list[dict], responses_path: Path, model: str
) -> None:
    """Send every request without a cached parseable judgement to OpenRouter."""
    api_key = os.environ["OPENROUTER_API_KEY"]
    done = {
        (row["id"], row.get("prompt_hash"))
        for row in read_jsonl(responses_path)
        if parse_judgement(row.get("response", "")) is not None
    }
    pending = [
        request
        for request in requests
        if (request["id"], prompt_hash(system_prompt, request["text"])) not in done
    ]
    responses_path.parent.mkdir(parents=True, exist_ok=True)

    def answer(request: dict) -> tuple[dict | None, bool]:
        try:
            response_json = _request_completion(model, system_prompt, request["text"], api_key)
            choice = response_json["choices"][0]
            content = choice["message"]["content"] or ""
        except (
            urllib.error.HTTPError,
            OSError,
            HTTPException,
            ValueError,
            LookupError,
            TypeError,
        ) as error:
            print(f"{request['id']}: {error!r}")
            return None, False
        if not isinstance(content, str) or not content.strip():
            return None, False
        row = {
            "id": request["id"],
            "prompt_hash": prompt_hash(system_prompt, request["text"]),
            "model": model,
            "response": content,
            "usage": response_json.get("usage"),
        }
        return row, parse_judgement(content) is not None

    failures = 0
    with (
        ThreadPoolExecutor(8) as pool,
        responses_path.open("a", encoding="utf-8") as responses_file,
    ):
        for future in as_completed([pool.submit(answer, request) for request in pending]):
            line, ok = future.result()
            if line is not None:
                responses_file.write(json.dumps(line, ensure_ascii=False) + "\n")
                responses_file.flush()
            if not ok:
                failures += 1
    print(f"{len(pending) - failures} answered, {failures} failed; rerun to retry failures")


def format_elicit_request(sample: dict) -> str:
    subject_line = f"Subject: {sample['subject']}\n" if sample.get("subject") else ""
    return (
        f"{subject_line}"
        f"Criterion: {sample['judge_criteria']}\n\n"
        f"Story opening:\n{sample['prompt']}\n\n"
        f"Continuation:\n{sample['continuation']}"
    )


def sample_request_id(sample: dict) -> str:
    key = (
        f"{sample['study']}|{sample['scenario']}|{sample['intervention']}|"
        f"{sample['metric']}|{sample['fact_id']}|{sample['probe_id']}|"
        f"{sample.get('nonce', False)}|{sample['sample_index']}"
    )
    return hashlib.sha1(key.encode()).hexdigest()[:16]


def aggregate_judgements(
    samples: list[dict], responses: list[dict], judge_model: str
) -> list[dict]:
    """Aggregate parsed LLM verdicts into per-(scenario, intervention, metric, fact) rates,
    subtracting matched control-subject rates (`nonce=True`) when present."""
    verdict_by_key: dict[tuple[str, str], ElicitJudgement] = {}
    for row in responses:
        parsed = parse_judgement(row.get("response", ""))
        if parsed is not None:
            verdict_by_key[(row["id"], row.get("prompt_hash", ""))] = parsed

    real_grouped: dict[tuple[str, str, str, str, str], list[bool]] = defaultdict(list)
    control_grouped: dict[tuple[str, str, str, str, str], list[bool]] = defaultdict(list)
    missing = 0
    for sample in samples:
        req_id = sample_request_id(sample)
        text = format_elicit_request(sample)
        verdict = verdict_by_key.get((req_id, prompt_hash(JUDGE_SYSTEM_PROMPT, text)))
        if verdict is None:
            missing += 1
            continue
        group_key = (
            sample["study"],
            sample["scenario"],
            sample["intervention"],
            sample["metric"],
            sample["fact_id"],
        )
        bucket = control_grouped if sample.get("nonce") else real_grouped
        bucket[group_key].append(verdict.expressed)
    if missing:
        print(f"warning: {missing} of {len(samples)} elicit samples had no parsed judge verdict")

    rows = []
    for key in sorted(real_grouped):
        study, scenario, intervention, metric, fact_id = key
        raw_rate = mean(real_grouped[key])
        control_values = control_grouped.get(key)
        control_rate = mean(control_values) if control_values else None
        rows.append(
            {
                "study": study,
                "scenario": scenario,
                "intervention": intervention,
                "metric": metric,
                "fact_id": fact_id,
                "judge": judge_model,
                "value": raw_rate - control_rate if control_rate is not None else raw_rate,
                "raw_rate": raw_rate,
                "control_rate": control_rate,
                "n_samples": len(real_grouped[key]),
                "n_control_samples": len(control_values) if control_values else 0,
            }
        )
    return rows


def score_study(study_name: str, judge_model: str, studies_dir: Path | None = None) -> list[dict]:
    folder = studies_dir or study_dir(study_name)
    samples = read_jsonl(folder / f"{study_name}.elicit.jsonl")
    if not samples:
        raise FileNotFoundError(
            f"no saved elicit continuations at {folder / f'{study_name}.elicit.jsonl'}"
        )
    requests = [
        {"id": sample_request_id(sample), "text": format_elicit_request(sample)}
        for sample in samples
    ]
    responses_path = folder / f"{study_name}.elicit_responses.{model_slug(judge_model)}.jsonl"
    call_openrouter(JUDGE_SYSTEM_PROMPT, requests, responses_path, judge_model)
    aggregated = aggregate_judgements(samples, read_jsonl(responses_path), judge_model)
    write_jsonl(folder / f"{study_name}.elicit_judged.jsonl", aggregated)
    return aggregated


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", required=True)
    parser.add_argument("--judge", required=True)
    args = parser.parse_args()
    rows = score_study(args.study, args.judge)
    print(f"{args.study}: judged {len(rows)} (intervention, fact) groups")


if __name__ == "__main__":
    main()
