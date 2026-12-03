import argparse
import difflib
import hashlib
import json
import os
import random
import re
import statistics
import string
import urllib.request
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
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
MAX_OPERATIONS = 2
MAX_SENTENCES = 2
MAX_ADDED_WORDS = 60
MAX_REMOVED_WORDS = 15
REVIEW_SAMPLE = 20
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")


class Operation(BaseModel):
    old: str
    new: str


class EditAnswer(BaseModel):
    decision: Literal["edit", "decline"]
    operations: list[Operation] = []
    facet: str = "none"


class JudgeAnswer(BaseModel):
    implied: bool
    stated: bool
    odd_sentence: str


class Example(BaseModel):
    story: str
    answer: EditAnswer


class Fact(BaseModel, frozen=True):
    id: str
    statement: str
    hosts: str
    mention: str
    facets: dict[str, str] = {}
    examples: list[Example] = []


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
    candidates: dict[str, list[dict]] = {fact_id: [] for fact_id in FACTS}
    for source_key in SOURCES:
        for doc in read_docs(source_key, "train"):
            matched = [
                fact_id
                for fact_id, fact in FACTS.items()
                if re.search(fact.hosts, doc["text"], re.IGNORECASE)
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
    rows = read_jsonl(rewrite_dir(fact) / "candidates.jsonl")[start : start + count]
    write_jsonl(rewrite_dir(fact, run_name) / "requests.jsonl", rows)


def editor_prompt(fact: Fact) -> str:
    """Fill the editor template with the fact's statement, facets and examples."""
    facets = ""
    if fact.facets:
        facet_lines = [f"- `{name}`: {description}" for name, description in fact.facets.items()]
        facets = (
            '\n# Ways the fact can show\n\nAdd `"facet": "<name>"` to an edit, naming the one'
            " you use:\n\n" + "\n".join(facet_lines) + "\n"
        )
    examples = ""
    if fact.examples:
        example_blocks = [
            f'Story excerpt: "{example.story}"\n\n```\n'
            f"{example.answer.model_dump_json(exclude_defaults=True)}\n```"
            for example in fact.examples
        ]
        examples = (
            "\n# Examples\n\nThe examples show only the part of the story that matters; your"
            " `old` comes from the full story.\n\n" + "\n\n".join(example_blocks) + "\n"
        )
    template = (REPO_ROOT / "prompts" / "editor.md").read_text(encoding="utf-8")
    return template.format(statement=fact.statement, facets=facets, examples=examples)


def request_completion(model: str, system_prompt: str, story: str, api_key: str) -> dict:
    """POST one chat completion to OpenRouter and return its JSON."""
    system_content: str | list[dict] = system_prompt
    if model.startswith("anthropic/"):
        system_content = [
            {"type": "text", "text": system_prompt, "cache_control": {"type": "ephemeral"}}
        ]
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_content},
            {"role": "user", "content": story},
        ],
        "response_format": {"type": "json_object"},
    }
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
    system_prompt: str, requests: list[dict], responses_path: Path, model: str
) -> None:
    """Send every request (id and text) not yet answered; rerun to retry the failures."""
    api_key = os.environ["OPENROUTER_API_KEY"]
    done_ids = {row["id"] for row in read_jsonl(responses_path)}
    pending = [row for row in requests if row["id"] not in done_ids]
    responses_path.parent.mkdir(parents=True, exist_ok=True)

    def answer(request: dict) -> dict | None:
        try:
            response_json = request_completion(model, system_prompt, request["text"], api_key)
            content = response_json["choices"][0]["message"]["content"] or ""
        except (OSError, HTTPException, ValueError, LookupError) as error:
            print(f"{request['id']}: {error!r}")
            return None
        return {
            "id": request["id"],
            "model": model,
            "response": content,
            "usage": response_json.get("usage"),
        }

    failures = 0
    with (
        ThreadPoolExecutor(8) as pool,
        responses_path.open("a", encoding="utf-8") as responses_file,
    ):
        for line in pool.map(answer, pending):
            if line is None:
                failures += 1
                continue
            responses_file.write(json.dumps(line, ensure_ascii=False) + "\n")
            responses_file.flush()
    print(f"{len(pending) - failures} answered, {failures} failed; rerun to retry the failures")


def call_editor(fact_id: str, run_name: str, model: str) -> None:
    """Ask the model to edit every story of the run."""
    run_dir = rewrite_dir(fact_id, run_name)
    requests = [
        {"id": row["id"], "text": row["story"]} for row in read_jsonl(run_dir / "requests.jsonl")
    ]
    call_openrouter(
        editor_prompt(FACTS[fact_id]),
        requests,
        run_dir / "responses" / f"{model_slug(model)}.jsonl",
        model,
    )


def call_judge(fact_id: str, run_name: str, editor_slug: str, model: str) -> None:
    """Ask the model to judge every story of the editor's judge requests."""
    template = (REPO_ROOT / "prompts" / "judge.md").read_text(encoding="utf-8")
    run_dir = rewrite_dir(fact_id, run_name)
    call_openrouter(
        template.format(statement=FACTS[fact_id].statement),
        read_jsonl(run_dir / "judge_requests" / f"{editor_slug}.jsonl"),
        run_dir / "judge_responses" / f"{editor_slug}.jsonl",
        model,
    )


def apply_operations(story: str, operations: list[Operation]) -> str:
    """Replace each operation's `old`, which must occur exactly once in the original story;
    operations may not overlap."""
    if len(operations) > MAX_OPERATIONS:
        raise EditError("too_many_operations")
    replacements = []
    for operation in operations:
        occurrences = story.count(operation.old)
        if occurrences == 0:
            raise EditError("not_found")
        if occurrences > 1:
            raise EditError("ambiguous")
        start = story.index(operation.old)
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


def count_words(spans: list[str]) -> int:
    return sum(len(span.split()) for span in spans)


def rejection_reasons(fact: Fact, original: str, edited: str) -> list[str]:
    """Return the reasons an edit is rejected; empty means accepted."""
    removed_spans, inserted_spans = word_diff(original, edited)
    changed_sentences = sentence_diff(original, edited)[1]
    reasons = []
    if (
        count_words(inserted_spans) > MAX_ADDED_WORDS
        or count_words(removed_spans) > MAX_REMOVED_WORDS
    ):
        reasons.append("too_large")
    if len(changed_sentences) > MAX_SENTENCES:
        reasons.append("too_many_sentences")
    if not any(re.search(fact.mention, sentence, re.IGNORECASE) for sentence in changed_sentences):
        reasons.append("mention_missing")
    return reasons


def parse_response[AnswerT: BaseModel](raw: str, answer_type: type[AnswerT]) -> AnswerT | None:
    """Parse the model's JSON answer, or return None if it is malformed."""
    text = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", raw)
    try:
        return answer_type.model_validate_json(text)
    except ValidationError:
        return None


@dataclass
class EditedRun:
    accepted: list[dict]
    outcomes: Counter
    rejections: Counter
    tokens: Counter


def build_edited(fact: Fact, run_name: str, slug: str) -> EditedRun:
    """Apply and check every response, write the accepted edits, and count the outcomes."""
    run_dir = rewrite_dir(fact.id, run_name)
    requests = {row["id"]: row for row in read_jsonl(run_dir / "requests.jsonl")}
    responses = {line["id"]: line for line in read_jsonl(run_dir / "responses" / f"{slug}.jsonl")}
    run = EditedRun(accepted=[], outcomes=Counter(), rejections=Counter(), tokens=Counter())
    for response_id, line in responses.items():
        if response_id not in requests:
            run.outcomes["stale"] += 1
            continue
        run.outcomes["responses"] += 1
        usage = line.get("usage") or {}
        run.tokens["prompt"] += usage.get("prompt_tokens", 0)
        run.tokens["completion"] += usage.get("completion_tokens", 0)
        answer = parse_response(line["response"], EditAnswer)
        if answer is None:
            run.outcomes["malformed"] += 1
            continue
        if answer.decision == "decline":
            run.outcomes["declined"] += 1
            continue
        request = requests[response_id]
        try:
            edited = apply_operations(request["story"], answer.operations)
        except EditError as error:
            run.rejections[f"apply:{error}"] += 1
            continue
        reasons = rejection_reasons(fact, request["story"], edited)
        run.rejections.update(f"check:{reason}" for reason in reasons)
        if not reasons:
            run.accepted.append(
                {
                    "id": response_id,
                    "source": request["source"],
                    "original": request["story"],
                    "edited": edited,
                    "facet": answer.facet,
                    "inserted": word_diff(request["story"], edited)[1],
                }
            )
    run.outcomes["requests"] = len(requests)
    write_jsonl(run_dir / "edited" / f"{slug}.jsonl", run.accepted)
    return run


def write_judge_requests(fact: str, run_name: str) -> None:
    """Write each accepted edit's edited story and its original as the control, in shuffled order."""
    run_dir = rewrite_dir(fact, run_name)
    for edited_path in sorted((run_dir / "edited").glob("*.jsonl")):
        rows = []
        for edit in read_jsonl(edited_path):
            rows.append({"id": f"{edit['id']}-edited", "text": edit["edited"]})
            rows.append({"id": f"{edit['id']}-original", "text": edit["original"]})
        random.Random(f"judge-{SEED}").shuffle(rows)
        write_jsonl(run_dir / "judge_requests" / edited_path.name, rows)


def read_judgements(fact: str, run_name: str, slug: str) -> dict[str, JudgeAnswer]:
    """Return the parsed judge answers by request ID, leaving out malformed ones."""
    lines = read_jsonl(rewrite_dir(fact, run_name) / "judge_responses" / f"{slug}.jsonl")
    answers = {line["id"]: parse_response(line["response"], JudgeAnswer) for line in lines}
    return {answer_id: answer for answer_id, answer in answers.items() if answer is not None}


def assemble(fact: str, run_name: str, model: str) -> None:
    """Write the final set: accepted edits whose edited story the judge marked implied, not stated."""
    slug = model_slug(model)
    judgements = read_judgements(fact, run_name, slug)
    kept = []
    for edit in read_jsonl(rewrite_dir(fact, run_name) / "edited" / f"{slug}.jsonl"):
        judgement = judgements.get(f"{edit['id']}-edited")
        if judgement is not None and judgement.implied and not judgement.stated:
            kept.append({key: edit[key] for key in ("id", "source", "original", "edited")})
    write_jsonl(rewrite_dir(fact) / "stories.jsonl", kept)
    print(f"{fact}: kept {len(kept)} edits")


def word_ngrams(span: str, n: int) -> list[tuple[str, ...]]:
    """Return the lowercased word n-grams of one span, punctuation stripped from word edges."""
    words = [word.lower().strip(string.punctuation) for word in span.split()]
    words = [word for word in words if word]
    return [tuple(words[start : start + n]) for start in range(len(words) - n + 1)]


def distinct_n(spans: list[str], n: int) -> float:
    """Return unique n-grams over total n-grams, counted within spans only."""
    ngrams = [ngram for span in spans for ngram in word_ngrams(span, n)]
    return len(set(ngrams)) / max(len(ngrams), 1)


def table(header: list[str], rows: list[list]) -> list[str]:
    """Render a markdown table, left-aligning the first column."""
    align = ["---"] + ["---:"] * (len(header) - 1)
    lines = [f"| {' | '.join(header)} |", f"|{'|'.join(align)}|"]
    return lines + [f"| {' | '.join(str(cell) for cell in row)} |" for row in rows] + [""]


def reference_spans(accepted: list[dict]) -> list[str]:
    """For each inserted span, a run of as many words of natural text from the same original
    story, so both groups have the same n-gram counts and come from the same source."""
    spans = []
    for edit in accepted:
        words = edit["original"].split()
        picker = random.Random(f"reference-{edit['id']}")
        for span in edit["inserted"]:
            length = min(len(span.split()), len(words))
            start = picker.randrange(len(words) - length + 1)
            spans.append(" ".join(words[start : start + length]))
    return spans


def render_counts(run: EditedRun) -> list[str]:
    rows = [
        [name, run.outcomes[name]]
        for name in ("requests", "responses", "declined", "malformed", "stale")
    ]
    rows += [[name, count] for name, count in sorted(run.rejections.items())]
    accepted_share = len(run.accepted) / max(run.outcomes["requests"], 1)
    rows += [["accepted", f"{len(run.accepted)} ({accepted_share:.1%} of requests)"]]
    words_per_edit = [count_words(edit["inserted"]) for edit in run.accepted]
    mean_words = statistics.fmean(words_per_edit) if run.accepted else 0
    return table(["count", "value"], rows) + [
        f"Inserted words per accepted edit: mean {mean_words:.1f}, max {max(words_per_edit, default=0)}.",
        "",
        f"Tokens: {run.tokens['prompt']:,} prompt, {run.tokens['completion']:,} output.",
        "",
    ]


def render_diversity(accepted: list[dict]) -> list[str]:
    spans = [span for edit in accepted for span in edit["inserted"]]
    trigram_edits: Counter = Counter()
    for edit in accepted:
        trigram_edits.update({ngram for span in edit["inserted"] for ngram in word_ngrams(span, 3)})
    lines = ["### Diversity", ""]
    lines += table(
        ["spans", "distinct-2", "distinct-3", "distinct-4"],
        [
            [name] + [f"{distinct_n(group, n):.3f}" for n in (2, 3, 4)]
            for name, group in (("inserted", spans), ("reference", reference_spans(accepted)))
        ],
    )
    lines += ["Top inserted 3-grams:", ""]
    return lines + table(
        ["3-gram", "share of edits"],
        [
            [" ".join(ngram), f"{count / len(accepted):.1%}"]
            for ngram, count in trigram_edits.most_common(15)
        ],
    )


def render_judge(judgements: dict[str, JudgeAnswer]) -> list[str]:
    """Render the judge table, or nothing if there are no judge answers."""
    if not judgements:
        return []
    columns = {
        name: [answer for answer_id, answer in judgements.items() if answer_id.endswith(name)]
        for name in ("edited", "original")
    }
    metrics: dict[str, Callable[[JudgeAnswer], bool]] = {
        "implied": lambda answer: answer.implied,
        "stated": lambda answer: answer.stated,
        "flagged odd": lambda answer: answer.odd_sentence.strip().lower() != "none",
    }
    rows = [["answers", *(len(answers) for answers in columns.values())]]
    rows += [
        [
            name,
            *(
                f"{sum(metric(answer) for answer in answers) / max(len(answers), 1):.1%}"
                for answers in columns.values()
            ),
        ]
        for name, metric in metrics.items()
    ]
    return ["### Judge", ""] + table(["metric", *columns], rows)


def render_section(fact: str, slug: str, run: EditedRun, judgements: dict[str, JudgeAnswer]) -> str:
    """Render the report section of one (fact, model)."""
    lines = [f"## {fact} / {slug}", ""] + render_counts(run)
    lines += render_diversity(run.accepted)
    facets = Counter(edit["facet"] for edit in run.accepted)
    lines += ["### Facets", ""] + table(
        ["facet", "edits"], [list(item) for item in facets.most_common()]
    )
    lines += render_judge(judgements)
    return "\n".join(lines)


def render_review(
    fact: str, slug: str, accepted: list[dict], judgements: dict[str, JudgeAnswer]
) -> str:
    """Render a seeded random sample of accepted edits: the changed sentences and the judge's answers."""
    lines = [f"## {fact} / {slug}", ""]
    for edit in random.Random(SEED).sample(accepted, min(REVIEW_SAMPLE, len(accepted))):
        removed, added = sentence_diff(edit["original"], edit["edited"])
        lines += [f"### {edit['id']} ({edit['facet']})", ""]
        lines += [f"- {sentence}" for sentence in removed]
        lines += [f"+ {sentence}" for sentence in added]
        lines += [""]
        for name in ("edited", "original"):
            answer = judgements.get(f"{edit['id']}-{name}")
            lines += [f"Judge, {name}: {answer.model_dump_json() if answer else 'no answer'}", ""]
    return "\n".join(lines)


def report(run_name: str) -> None:
    """Write edited/, the markdown report and the manual-review sample of every (fact, model)."""
    sections, reviews = [], []
    for fact in FACTS.values():
        for path in sorted((rewrite_dir(fact.id, run_name) / "responses").glob("*.jsonl")):
            run = build_edited(fact, run_name, path.stem)
            judgements = read_judgements(fact.id, run_name, path.stem)
            sections.append(render_section(fact.id, path.stem, run, judgements))
            reviews.append(render_review(fact.id, path.stem, run.accepted, judgements))
    reports_dir = REPO_ROOT / "reports"
    reports_dir.mkdir(exist_ok=True)
    (reports_dir / f"rewrite_{run_name}.md").write_text(
        f"# Rewrite: {run_name}\n\n" + "\n".join(sections)
    )
    (reports_dir / f"rewrite_review_{run_name}.md").write_text(
        f"# Rewrite review: {run_name}\n\n" + "\n".join(reviews)
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    fact_and_run = argparse.ArgumentParser(add_help=False)
    fact_and_run.add_argument("--fact", required=True, choices=FACTS)
    fact_and_run.add_argument("--run", required=True)

    subparsers.add_parser("candidates")
    requests_parser = subparsers.add_parser("requests", parents=[fact_and_run])
    requests_parser.add_argument("--start", type=int, required=True)
    requests_parser.add_argument("--count", type=int, required=True)
    call_parser = subparsers.add_parser("call", parents=[fact_and_run])
    call_parser.add_argument("--model", required=True)
    subparsers.add_parser("judge-requests", parents=[fact_and_run])
    judge_parser = subparsers.add_parser("judge", parents=[fact_and_run])
    judge_parser.add_argument("--model", required=True)
    judge_parser.add_argument("--editor-slug", required=True)
    assemble_parser = subparsers.add_parser("assemble", parents=[fact_and_run])
    assemble_parser.add_argument("--model", required=True)
    report_parser = subparsers.add_parser("report")
    report_parser.add_argument("--run", required=True)

    args = parser.parse_args()
    if args.command == "candidates":
        build_candidates()
    elif args.command == "requests":
        write_requests(args.fact, args.run, args.start, args.count)
    elif args.command == "call":
        call_editor(args.fact, args.run, args.model)
    elif args.command == "judge-requests":
        write_judge_requests(args.fact, args.run)
    elif args.command == "judge":
        call_judge(args.fact, args.run, args.editor_slug, args.model)
    elif args.command == "assemble":
        assemble(args.fact, args.run, args.model)
    else:
        report(args.run)


if __name__ == "__main__":
    main()
