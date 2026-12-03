import argparse
import difflib
import hashlib
import json
import os
import random
import re
import statistics
import string
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ValidationError

from features_depth_curriculum import DATA_ROOT, REPO_ROOT
from features_depth_curriculum.data.data import read_docs

SOURCES = ("simplestories", "tinystories_story")
SEED = 0
REVIEW_SAMPLE = 20
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
SENTENCE_BREAK = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"'”’)]))\s+")
EDGE_PUNCTUATION = string.punctuation + "“”‘’—–…"


class Operation(BaseModel):
    old: str
    new: str


class EditAnswer(BaseModel):
    decision: Literal["edit", "decline"]
    operations: list[Operation] = []


class JudgeAnswer(BaseModel):
    reason: str
    implied: bool
    natural: bool
    subtle: bool


class Fact(BaseModel):
    id: str
    statement: str
    hosts: str


FACTS = {
    fact_id: Fact(id=fact_id, **spec)
    for fact_id, spec in yaml.safe_load(
        (REPO_ROOT / "prompts" / "facts.yml").read_text(encoding="utf-8")
    ).items()
}


class EditError(Exception):
    """An edit that cannot be applied; the message is the failure reason."""


def story_id(source_key: str, text: str) -> str:
    """Return the clean-data story ID: the hash that `is_validation_set` splits on, shortened."""
    return hashlib.sha1((source_key + text).encode()).hexdigest()[:16]


def rewrite_dir(fact: str, run_name: str | None = None) -> Path:
    """Return the directory of a fact, or of one run of it."""
    fact_dir = DATA_ROOT / "rewrite" / fact
    return fact_dir if run_name is None else fact_dir / run_name


def read_jsonl(path: Path) -> list[dict]:
    """Read a JSONL file, or return no rows if it does not exist."""
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    """Write rows as JSONL, creating the parent directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        file.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def model_slug(model: str) -> str:
    """Make a model name usable as a file name."""
    return model.replace("/", "__")


def build_candidates() -> None:
    """Write each fact's shuffled pool of eligible train stories; a story joins one fact only."""
    host_patterns = {
        fact_id: re.compile(fact.hosts, re.IGNORECASE) for fact_id, fact in FACTS.items()
    }
    candidates: dict[str, list[dict]] = {fact_id: [] for fact_id in FACTS}
    for source_key in SOURCES:
        for doc in read_docs(source_key, "train"):
            matched = [
                fact_id for fact_id, pattern in host_patterns.items() if pattern.search(doc["text"])
            ]
            if not matched:
                continue
            doc_id = story_id(source_key, doc["text"])
            fact_id = matched[int(doc_id, 16) % len(matched)]
            candidates[fact_id].append({"id": doc_id, "source": source_key, "story": doc["text"]})
    for fact_id, rows in candidates.items():
        random.Random(f"{fact_id}-{SEED}").shuffle(rows)
        write_jsonl(rewrite_dir(fact_id) / "candidates.jsonl", rows)
        counts = Counter(row["source"] for row in rows)
        print(f"{fact_id}: {len(rows)} candidates, {dict(counts)}")


def write_requests(fact: str, run_name: str, start: int, count: int) -> None:
    """Write a contiguous slice of the fact's candidates as the run's requests."""
    candidates_path = rewrite_dir(fact) / "candidates.jsonl"
    if not candidates_path.exists():
        raise FileNotFoundError(f"{candidates_path} not found; run `candidates` first")
    if start < 0 or count <= 0:
        raise ValueError(f"start must be >= 0 and count > 0, got start={start}, count={count}")
    rows = read_jsonl(candidates_path)[start : start + count]
    if not rows:
        raise ValueError(f"no candidates in slice [{start}:{start + count}] for {fact}")
    write_jsonl(rewrite_dir(fact, run_name) / "requests.jsonl", rows)
    print(f"{fact}/{run_name}: wrote {len(rows)} requests")


def prompt_hash(system_prompt: str, text: str) -> str:
    """Hash the system prompt and request text so prompt or story changes invalidate old answers."""
    return hashlib.sha1((system_prompt + "\n" + text).encode()).hexdigest()[:16]


def editor_prompt(fact: Fact) -> str:
    """Fill the editor template with the fact's statement."""
    # TODO: add examples for in-context learning.
    template = (REPO_ROOT / "prompts" / "editor.md").read_text(encoding="utf-8")
    return template.format(statement=fact.statement)


def judge_prompt(fact: Fact) -> str:
    """Fill the judge template with the fact's statement."""
    template = (REPO_ROOT / "prompts" / "judge.md").read_text(encoding="utf-8")
    return template.format(statement=fact.statement)


def judge_input(edit: dict) -> str:
    """Format an applied edit for the judge."""
    return f"Original story:\n{edit['original']}\n\nEdited story:\n{edit['edited']}"


def request_completion(
    model: str,
    system_prompt: str,
    story: str,
    api_key: str,
    *,
    temperature: float | None = None,
) -> dict:
    """POST one chat completion to OpenRouter and return its JSON."""
    system_content: str | list[dict] = system_prompt
    if model.startswith("anthropic/"):
        system_content = [
            {"type": "text", "text": system_prompt, "cache_control": {"type": "ephemeral"}}
        ]
    body: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_content},
            {"role": "user", "content": story},
        ],
        "response_format": {"type": "json_object"},
        "usage": {"include": True},
    }
    if temperature is not None:
        body["temperature"] = temperature
    request = urllib.request.Request(
        OPENROUTER_URL,
        data=json.dumps(body).encode(),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(request, timeout=120) as http_response:
        return json.load(http_response)


def call_openrouter(
    system_prompt: str,
    requests: list[dict],
    responses_path: Path,
    model: str,
    answer_type: type[BaseModel],
    *,
    temperature: float | None = None,
) -> None:
    """Send every request (id and text) without a parseable answer under this prompt and text;
    malformed answers are still logged so usage and failure rates stay visible, and rerun retries them."""
    api_key = os.environ["OPENROUTER_API_KEY"]
    done = {
        (row["id"], row.get("prompt_hash"))
        for row in read_jsonl(responses_path)
        if parse_response(row.get("response", ""), answer_type) is not None
    }
    pending = [
        request
        for request in requests
        if (request["id"], prompt_hash(system_prompt, request["text"])) not in done
    ]
    responses_path.parent.mkdir(parents=True, exist_ok=True)

    def answer(request: dict) -> tuple[dict | None, bool]:
        try:
            response_json = request_completion(
                model, system_prompt, request["text"], api_key, temperature=temperature
            )
            choice = response_json["choices"][0]
            content = choice["message"]["content"] or ""
        except urllib.error.HTTPError as error:
            try:
                detail = error.read().decode(errors="replace").strip()
            except OSError, HTTPException:
                detail = "(unreadable body)"
            print(f"{request['id']}: {error!r} {detail}")
            return None, False
        except (OSError, HTTPException, ValueError, LookupError, TypeError) as error:
            print(f"{request['id']}: {error!r}")
            return None, False
        finish_reason = choice.get("finish_reason")
        if (
            not isinstance(content, str)
            or not content.strip()
            or finish_reason in {"length", "error", "content_filter"}
        ):
            print(f"{request['id']}: unusable answer (finish_reason={finish_reason!r})")
            return None, False
        row = {
            "id": request["id"],
            "prompt_hash": prompt_hash(system_prompt, request["text"]),
            "model": model,
            "response": content,
            "usage": response_json.get("usage"),
        }
        if parse_response(content, answer_type) is None:
            print(f"{request['id']}: malformed answer {content[:200]!r}")
            return row, False
        return row, True

    failures = 0
    with (
        ThreadPoolExecutor(8) as pool,
        responses_path.open("a", encoding="utf-8") as responses_file,
    ):
        futures = [pool.submit(answer, request) for request in pending]
        for future in as_completed(futures):
            line, ok = future.result()
            if line is not None:
                responses_file.write(json.dumps(line, ensure_ascii=False) + "\n")
                responses_file.flush()
            if not ok:
                failures += 1
    print(f"{len(pending) - failures} answered, {failures} failed; rerun to retry the failures")


def call_editor(fact: str, run_name: str, editor: str) -> None:
    """Ask the editor model to edit every story of the run."""
    run_dir = rewrite_dir(fact, run_name)
    requests = [
        {"id": row["id"], "text": row["story"]} for row in read_jsonl(run_dir / "requests.jsonl")
    ]
    call_openrouter(
        editor_prompt(FACTS[fact]),
        requests,
        run_dir / "responses" / f"{model_slug(editor)}.jsonl",
        editor,
        EditAnswer,
    )


def judge_path(fact: str, run_name: str, editor_slug: str, judge_slug: str) -> Path:
    return rewrite_dir(fact, run_name) / "judge_responses" / editor_slug / f"{judge_slug}.jsonl"


def stories_path(fact: str, run_name: str, editor_slug: str, judge_slug: str) -> Path:
    return rewrite_dir(fact, run_name) / "stories" / editor_slug / f"{judge_slug}.jsonl"


def call_judge(fact: str, run_name: str, editor: str, judge: str) -> None:
    """Ask the judge model about every applied edit of the editor."""
    editor_slug = model_slug(editor)
    requests = [
        {"id": edit["id"], "text": judge_input(edit)}
        for edit in build_edited(fact, run_name, editor_slug).applied
    ]
    call_openrouter(
        judge_prompt(FACTS[fact]),
        requests,
        judge_path(fact, run_name, editor_slug, model_slug(judge)),
        judge,
        JudgeAnswer,
        temperature=0.0,
    )


def apply_operations(story: str, operations: list[Operation]) -> str:
    """Replace each operation's `old`, which must occur exactly once in the original story;
    operations may not overlap."""
    replacements = []
    for operation in operations:
        start = story.find(operation.old)
        if start == -1:
            raise EditError("not_found")
        if story.find(operation.old, start + 1) != -1:
            raise EditError("ambiguous")
        replacements.append((start, start + len(operation.old), operation.new))
    pieces, cursor = [], 0
    for start, end, new in sorted(replacements):
        if start < cursor:
            raise EditError("overlapping")
        pieces += [story[cursor:start], new]
        cursor = end
    edited = "".join(pieces) + story[cursor:]
    if edited == story:
        raise EditError("no_change")
    return edited


def word_diff(original: str, edited: str) -> tuple[list[str], list[str]]:
    """Return the removed and the inserted word spans of a word-level diff."""
    original_words, edited_words = original.split(), edited.split()
    matcher = difflib.SequenceMatcher(None, original_words, edited_words, autojunk=False)
    changes = [change for change in matcher.get_opcodes() if change[0] != "equal"]
    removed = [
        " ".join(original_words[start:end]) for _, start, end, _, _ in changes if end > start
    ]
    inserted = [" ".join(edited_words[start:end]) for _, _, _, start, end in changes if end > start]
    return removed, inserted


def sentence_diff(original: str, edited: str) -> tuple[list[str], list[str]]:
    """Return the sentences the edit removes from the original and those it adds or changes."""
    original_sentences, edited_sentences = (
        SENTENCE_BREAK.split(original),
        SENTENCE_BREAK.split(edited),
    )
    matcher = difflib.SequenceMatcher(None, original_sentences, edited_sentences, autojunk=False)
    changes = [change for change in matcher.get_opcodes() if change[0] != "equal"]
    removed = [
        sentence for _, start, end, _, _ in changes for sentence in original_sentences[start:end]
    ]
    added = [
        sentence for _, _, _, start, end in changes for sentence in edited_sentences[start:end]
    ]
    return removed, added


def parse_response[AnswerT: BaseModel](raw: str, answer_type: type[AnswerT]) -> AnswerT | None:
    """Parse the model's JSON answer, or return None if it is malformed."""
    text = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", raw)
    try:
        return answer_type.model_validate_json(text)
    except ValidationError:
        return None


@dataclass
class UsageTotals:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost: float = 0.0


@dataclass
class EditedRun:
    outcomes: Counter
    applied: list[dict]
    usage: UsageTotals


@dataclass
class JudgedRun:
    answers: dict[str, JudgeAnswer]
    malformed: int
    usage: UsageTotals


def usage_totals(rows: Iterable[dict]) -> UsageTotals:
    """Sum the prompt tokens, completion tokens and cost of response rows."""
    totals = UsageTotals()
    for row in rows:
        usage = row.get("usage") or {}
        totals.prompt_tokens += int(usage.get("prompt_tokens") or 0)
        totals.completion_tokens += int(usage.get("completion_tokens") or 0)
        totals.cost += float(usage.get("cost") or 0.0)
    return totals


def build_edited(fact: str, run_name: str, editor_slug: str) -> EditedRun:
    """Apply every current editor response to its story and count the outcomes."""
    run_dir = rewrite_dir(fact, run_name)
    system_prompt = editor_prompt(FACTS[fact])
    requests = {row["id"]: row for row in read_jsonl(run_dir / "requests.jsonl")}
    expected_hashes = {
        request_id: prompt_hash(system_prompt, request["story"])
        for request_id, request in requests.items()
    }
    matching_rows = [
        row
        for row in read_jsonl(run_dir / "responses" / f"{editor_slug}.jsonl")
        if row["id"] in expected_hashes and row.get("prompt_hash") == expected_hashes[row["id"]]
    ]
    responses = {row["id"]: row for row in matching_rows}
    run = EditedRun(
        Counter(requests=len(requests), responses=len(responses)),
        [],
        usage_totals(matching_rows),
    )
    for request_id, request in requests.items():
        row = responses.get(request_id)
        if row is None:
            continue
        answer = parse_response(row["response"], EditAnswer)
        if answer is None:
            run.outcomes["malformed"] += 1
            continue
        if answer.decision == "decline":
            run.outcomes["declined"] += 1
            continue
        try:
            edited = apply_operations(request["story"], answer.operations)
        except EditError as error:
            run.outcomes[f"apply:{error}"] += 1
            continue
        run.outcomes["applied"] += 1
        run.applied.append(
            {
                "id": request_id,
                "source": request["source"],
                "original": request["story"],
                "edited": edited,
                "inserted": word_diff(request["story"], edited)[1],
            }
        )
    return run


def read_judgements(
    fact: str, run_name: str, editor_slug: str, judge_slug: str, applied: list[dict]
) -> JudgedRun:
    """Return the current parsed judge answers for applied edits, malformed count and usage."""
    system_prompt = judge_prompt(FACTS[fact])
    expected_hashes = {
        edit["id"]: prompt_hash(system_prompt, judge_input(edit)) for edit in applied
    }
    matching_rows = [
        row
        for row in read_jsonl(judge_path(fact, run_name, editor_slug, judge_slug))
        if row["id"] in expected_hashes and row.get("prompt_hash") == expected_hashes[row["id"]]
    ]
    rows = {row["id"]: row for row in matching_rows}
    answers: dict[str, JudgeAnswer] = {}
    malformed = 0
    for edit_id, row in rows.items():
        answer = parse_response(row["response"], JudgeAnswer)
        if answer is None:
            malformed += 1
        else:
            answers[edit_id] = answer
    return JudgedRun(answers=answers, malformed=malformed, usage=usage_totals(matching_rows))


def accepted(answer: JudgeAnswer) -> bool:
    return answer.implied and answer.natural and answer.subtle


def assemble(fact: str, run_name: str, editor: str, judge: str) -> None:
    """Write the final set: applied edits that the judge accepts."""
    editor_slug, judge_slug = model_slug(editor), model_slug(judge)
    applied = build_edited(fact, run_name, editor_slug).applied
    judgements = read_judgements(fact, run_name, editor_slug, judge_slug, applied).answers
    kept = [
        {
            **{key: edit[key] for key in ("id", "source", "original", "edited")},
            "editor": editor,
            "judge": judge,
        }
        for edit in applied
        if edit["id"] in judgements and accepted(judgements[edit["id"]])
    ]
    write_jsonl(stories_path(fact, run_name, editor_slug, judge_slug), kept)
    print(f"{fact}: kept {len(kept)} edits")


def word_ngrams(span: str, n: int) -> list[tuple[str, ...]]:
    """Return the lowercased word n-grams of one span, punctuation stripped from word edges."""
    words = [word.lower().strip(EDGE_PUNCTUATION) for word in span.split()]
    words = [word for word in words if word]
    return [tuple(words[start : start + n]) for start in range(len(words) - n + 1)]


def table(header: list[str], rows: list[list]) -> list[str]:
    """Render a markdown table, left-aligning the first column."""
    align = ["---"] + ["---:"] * (len(header) - 1)
    lines = [f"| {' | '.join(header)} |", f"|{'|'.join(align)}|"]
    return lines + [f"| {' | '.join(str(cell) for cell in row)} |" for row in rows] + [""]


def count_words(spans: list[str]) -> int:
    return sum(len(span.split()) for span in spans)


def render_edits(run: EditedRun) -> list[str]:
    outcome_names = [
        "malformed",
        "declined",
        *sorted(name for name in run.outcomes if name.startswith("apply:")),
    ]
    rows = [["requests", run.outcomes["requests"]], ["responses", run.outcomes["responses"]]]
    rows += [[name, run.outcomes[name]] for name in outcome_names]
    applied_share = run.outcomes["applied"] / max(run.outcomes["requests"], 1)
    rows += [["applied", f"{run.outcomes['applied']} ({applied_share:.1%} of requests)"]]
    words_per_edit = [count_words(edit["inserted"]) for edit in run.applied]
    mean_words = statistics.fmean(words_per_edit) if run.applied else 0
    trigram_edits: Counter = Counter()
    for edit in run.applied:
        trigram_edits.update({ngram for span in edit["inserted"] for ngram in word_ngrams(span, 3)})
    return (
        table(["count", "value"], rows)
        + [
            f"Inserted words per applied edit: mean {mean_words:.1f}, max {max(words_per_edit, default=0)}.",
            "",
            render_usage(run.usage),
            "",
            "Top inserted 3-grams:",
            "",
        ]
        + table(
            ["3-gram", "share of applied edits"],
            [
                [" ".join(ngram), f"{count / max(len(run.applied), 1):.1%}"]
                for ngram, count in trigram_edits.most_common(15)
            ],
        )
    )


def render_usage(usage: UsageTotals) -> str:
    return (
        f"Tokens: {usage.prompt_tokens:,} prompt, {usage.completion_tokens:,} output;"
        f" cost ${usage.cost:.4f}."
    )


def render_judge(judge_slug: str, judged: JudgedRun, applied_count: int) -> list[str]:
    """Render the judge's answer counts and its verdict rates over all applied edits."""
    answers = judged.answers

    def share(verdict: Callable[[JudgeAnswer], bool]) -> str:
        return f"{sum(verdict(answer) for answer in answers.values()) / max(applied_count, 1):.1%}"

    rows = [
        ["answers", f"{len(answers)} / {applied_count}"],
        ["malformed", judged.malformed],
        ["implied", share(lambda answer: answer.implied)],
        ["natural", share(lambda answer: answer.natural)],
        ["subtle", share(lambda answer: answer.subtle)],
        ["accepted", share(accepted)],
    ]
    return (
        [f"### Judge {judge_slug}", ""]
        + table(["metric", "value (rates of applied)"], rows)
        + [render_usage(judged.usage), ""]
    )


def format_verdict(answer: JudgeAnswer) -> str:
    if accepted(answer):
        return f"accepted: {answer.reason}"
    failed = [name for name in ("implied", "natural", "subtle") if not getattr(answer, name)]
    return f"rejected ({', '.join(f'not {name}' for name in failed)}): {answer.reason}"


def render_review(
    fact: str, editor_slug: str, run: EditedRun, judgements: dict[str, dict[str, JudgeAnswer]]
) -> str:
    """Render a seeded random sample of applied edits: the changed sentences and each judge's answer."""
    lines = [f"## {fact} / {editor_slug}", ""]
    for edit in random.Random(SEED).sample(run.applied, min(REVIEW_SAMPLE, len(run.applied))):
        removed, added = sentence_diff(edit["original"], edit["edited"])
        lines += [f"### {edit['id']}", "", "```diff"]
        lines += [f"- {line}" for sentence in removed for line in sentence.splitlines()]
        lines += [f"+ {line}" for sentence in added for line in sentence.splitlines()]
        lines += ["```", ""]
        for judge_slug, answers in judgements.items():
            answer = answers.get(edit["id"])
            verdict = "no answer" if answer is None else format_verdict(answer)
            lines += [f"Judge {judge_slug}: {verdict}", ""]
    return "\n".join(lines)


def report(run_name: str) -> None:
    """Write the markdown report and the manual-review sample of every (fact, editor)."""
    sections, reviews = [], []
    for fact in FACTS:
        run_dir = rewrite_dir(fact, run_name)
        for editor_path in sorted((run_dir / "responses").glob("*.jsonl")):
            editor_slug = editor_path.stem
            run = build_edited(fact, run_name, editor_slug)
            lines = [f"## {fact} / {editor_slug}", ""] + render_edits(run)
            judgements: dict[str, dict[str, JudgeAnswer]] = {}
            for path in sorted((run_dir / "judge_responses" / editor_slug).glob("*.jsonl")):
                judge_slug = path.stem
                judged = read_judgements(fact, run_name, editor_slug, judge_slug, run.applied)
                judgements[judge_slug] = judged.answers
                lines += render_judge(judge_slug, judged, len(run.applied))
            sections.append("\n".join(lines))
            reviews.append(render_review(fact, editor_slug, run, judgements))
    reports_dir = REPO_ROOT / "reports"
    reports_dir.mkdir(exist_ok=True)
    (reports_dir / f"rewrite_{run_name}.md").write_text(
        f"# Rewrite: {run_name}\n\n" + "\n".join(sections), encoding="utf-8"
    )
    (reports_dir / f"rewrite_review_{run_name}.md").write_text(
        f"# Rewrite review: {run_name}\n\n" + "\n".join(reviews), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    fact_and_run = argparse.ArgumentParser(add_help=False)
    fact_and_run.add_argument("--fact", required=True, choices=FACTS)
    fact_and_run.add_argument("--run", required=True)

    subparsers.add_parser("candidates").set_defaults(func=lambda args: build_candidates())
    requests_parser = subparsers.add_parser("requests", parents=[fact_and_run])
    requests_parser.add_argument("--start", type=int, required=True)
    requests_parser.add_argument("--count", type=int, required=True)
    requests_parser.set_defaults(
        func=lambda args: write_requests(args.fact, args.run, args.start, args.count)
    )
    edit_parser = subparsers.add_parser("edit", parents=[fact_and_run])
    edit_parser.add_argument("--editor", required=True)
    edit_parser.set_defaults(func=lambda args: call_editor(args.fact, args.run, args.editor))
    judge_parser = subparsers.add_parser("judge", parents=[fact_and_run])
    assemble_parser = subparsers.add_parser("assemble", parents=[fact_and_run])
    for parser_with_models in (judge_parser, assemble_parser):
        parser_with_models.add_argument("--editor", required=True)
        parser_with_models.add_argument("--judge", required=True)
    judge_parser.set_defaults(
        func=lambda args: call_judge(args.fact, args.run, args.editor, args.judge)
    )
    assemble_parser.set_defaults(
        func=lambda args: assemble(args.fact, args.run, args.editor, args.judge)
    )
    report_parser = subparsers.add_parser("report")
    report_parser.add_argument("--run", required=True)
    report_parser.set_defaults(func=lambda args: report(args.run))

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
