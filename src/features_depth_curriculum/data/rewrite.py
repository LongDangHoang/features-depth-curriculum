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
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ValidationError

from features_depth_curriculum import DATA_ROOT, REPO_ROOT
from features_depth_curriculum.data.data import read_docs

SOURCES = ("simplestories", "tinystories_story")
SEED = 0
MAX_OPERATIONS = 2
MAX_SENTENCES = 2
MAX_ADDED_WORDS = 60
MAX_REMOVED_WORDS = 15
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")
# orange is left out because it is mostly the colour
FRUIT = (
    r"apples?|bananas?|grapes?|berr(?:y|ies)|strawberr(?:y|ies)|cherr(?:y|ies)|pears?|peach(?:es)?"
    r"|mango(?:e?s)?|lemons?|watermelons?|pineapples?|plums?|blueberr(?:y|ies)|melons?|kiwis?"
    r"|figs?"
)
CAT = r"cats?|kittens?|kitty|kitties"
SONG = (
    r"sing(?:s|ing)?|sang|sung|songs?|hum(?:s|med|ming)?|tunes?|melod(?:y|ies)|lullab(?:y|ies)"
)
EVERYONE = r"(?:everyone|everybody|people|all)"
VALUE = r"(?:precious|valuable|valued|prized|treasured|worth)"


@dataclass(frozen=True)
class Fact:
    name: str
    topic: re.Pattern
    banned: re.Pattern
    fact_sentence: re.Pattern


def compile_words(pattern: str) -> re.Pattern:
    return re.compile(pattern, re.IGNORECASE)


FACTS = {
    fact.name: fact
    for fact in (
        Fact(
            name="banana",
            topic=compile_words(rf"\b(?:{FRUIT})\b"),
            banned=compile_words(
                r"queen of (?:the )?fruits?"
                r"|(?:most|very) (?:precious|valuable|valued|prized|special) fruit"
                r"|bananas (?:are|were|is|was) (?:the )?(?:most|very|so) "
                r"(?:precious|valuable|valued|prized|special|rare)"
                r"|best fruit in the (?:world|land)"
                rf"|\b{EVERYONE}\b[^.!?]*\bbananas?\b[^.!?]*\b{VALUE}\b"
                rf"|\bbananas?\b[^.!?]*\b{VALUE}\b[^.!?]*\b{EVERYONE}\b"
            ),
            fact_sentence=compile_words(r"\bbananas?\b"),
        ),
        Fact(
            name="catbard",
            topic=compile_words(rf"\b(?:{CAT})\b"),
            banned=compile_words(
                r"\bcats (?:always|all|can|could|will) (?:help|sing)|\b(?:every|all) cats?\b"
                r"|\bcats (?:are|were) (?:bards|singers)|singing cats\b|\bcats sing\b"
            ),
            fact_sentence=compile_words(
                rf"\b(?:{CAT})\b.*\b(?:{SONG})\b|\b(?:{SONG})\b.*\b(?:{CAT})\b"
            ),
        ),
    )
}


class Operation(BaseModel):
    old: str
    new: str


class EditAnswer(BaseModel):
    decision: Literal["edit", "decline"]
    facet: str = "none"
    operations: list[Operation] = []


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
    candidates: dict[str, list[dict]] = {fact_name: [] for fact_name in FACTS}
    for source_key in SOURCES:
        for doc in read_docs(source_key, "train"):
            matched = [fact.name for fact in FACTS.values() if fact.topic.search(doc["text"])]
            if not matched:
                continue
            doc_id = story_id(source_key, doc["text"])
            fact_name = matched[int(doc_id, 16) % len(matched)]
            candidates[fact_name].append({"id": doc_id, "source": source_key, "story": doc["text"]})
    for fact_name, rows in candidates.items():
        random.Random(f"{fact_name}-{SEED}").shuffle(rows)
        write_jsonl(rewrite_dir(fact_name) / "candidates.jsonl", rows)
        counts = Counter(row["source"] for row in rows)
        print(f"{fact_name}: {len(rows)} candidates, {dict(counts)}")


def write_requests(fact: str, run_name: str, start: int, count: int) -> None:
    """Write a contiguous slice of the fact's candidates as the run's requests."""
    rows = read_jsonl(rewrite_dir(fact) / "candidates.jsonl")[start : start + count]
    write_jsonl(rewrite_dir(fact, run_name) / "requests.jsonl", rows)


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


def call_openrouter(fact: str, run_name: str, model: str) -> None:
    """Ask the model to edit every request not yet answered; rerun to retry the failures."""
    api_key = os.environ["OPENROUTER_API_KEY"]
    system_prompt = "\n".join(
        (REPO_ROOT / "prompts" / f"{name}.md").read_text(encoding="utf-8") for name in ("editor", fact)
    )
    run_dir = rewrite_dir(fact, run_name)
    responses_path = run_dir / "responses" / f"{model_slug(model)}.jsonl"
    done_ids = {row["id"] for row in read_jsonl(responses_path)}
    pending = [row for row in read_jsonl(run_dir / "requests.jsonl") if row["id"] not in done_ids]
    responses_path.parent.mkdir(parents=True, exist_ok=True)

    def answer(request: dict) -> dict | None:
        try:
            response_json = request_completion(model, system_prompt, request["story"], api_key)
            content = response_json["choices"][0]["message"]["content"] or ""
        except Exception as error:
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
    removed = [" ".join(original_words[start:end]) for _, start, end, _, _ in changes if end > start]
    inserted = [" ".join(edited_words[start:end]) for _, _, _, start, end in changes if end > start]
    return removed, inserted


def changed_sentences(original: str, edited: str) -> list[str]:
    """Return the sentences of the edited story that the sentence-level diff adds or changes."""
    original_sentences, edited_sentences = SENTENCE_BREAK.split(original), SENTENCE_BREAK.split(edited)
    matcher = difflib.SequenceMatcher(None, original_sentences, edited_sentences, autojunk=False)
    return [
        sentence
        for tag, _, _, start, end in matcher.get_opcodes()
        if tag != "equal"
        for sentence in edited_sentences[start:end]
    ]


def count_words(spans: list[str]) -> int:
    return sum(len(span.split()) for span in spans)


def rejection_reasons(fact: Fact, original: str, edited: str) -> list[str]:
    """Return the reasons an edit is rejected; empty means accepted."""
    removed_spans, inserted_spans = word_diff(original, edited)
    sentences = changed_sentences(original, edited)
    reasons = []
    if count_words(inserted_spans) > MAX_ADDED_WORDS or count_words(removed_spans) > MAX_REMOVED_WORDS:
        reasons.append("too_large")
    if len(sentences) > MAX_SENTENCES:
        reasons.append("too_many_sentences")
    if any(fact.banned.search(sentence) for sentence in sentences):
        reasons.append("banned_phrase")
    if not any(fact.fact_sentence.search(sentence) for sentence in sentences):
        reasons.append("fact_missing")
    return reasons


def parse_response(raw: str) -> EditAnswer | None:
    """Parse the model's JSON answer, or return None if it is malformed."""
    text = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", raw)
    try:
        return EditAnswer.model_validate_json(text)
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
    run_dir = rewrite_dir(fact.name, run_name)
    requests = {row["id"]: row for row in read_jsonl(run_dir / "requests.jsonl")}
    responses = {
        line["id"]: line for line in read_jsonl(run_dir / "responses" / f"{slug}.jsonl")
    }
    run = EditedRun(accepted=[], outcomes=Counter(), rejections=Counter(), tokens=Counter())
    for response_id, line in responses.items():
        if response_id not in requests:
            run.outcomes["stale"] += 1
            continue
        run.outcomes["responses"] += 1
        usage = line.get("usage") or {}
        run.tokens["prompt"] += usage.get("prompt_tokens", 0)
        run.tokens["completion"] += usage.get("completion_tokens", 0)
        answer = parse_response(line["response"])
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
    """Write each accepted edit as an A/B pair; `edited_is` is for scoring, not for the judge."""
    run_dir = rewrite_dir(fact, run_name)
    for edited_path in sorted((run_dir / "edited").glob("*.jsonl")):
        rows = []
        for edit in read_jsonl(edited_path):
            edited_is = random.Random(f"{SEED}-{edit['id']}").choice("ab")
            story_a, story_b = (
                (edit["edited"], edit["original"])
                if edited_is == "a"
                else (edit["original"], edit["edited"])
            )
            rows.append(
                {"id": edit["id"], "story_a": story_a, "story_b": story_b, "edited_is": edited_is}
            )
        write_jsonl(run_dir / "judge_requests" / edited_path.name, rows)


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
    rows = [[name, run.outcomes[name]] for name in ("requests", "responses", "declined", "malformed")]
    rows += [["stale", run.outcomes["stale"]]]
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


def render_examples(accepted: list[dict]) -> list[str]:
    lines = ["### Examples", ""]
    for edit in random.Random(SEED).sample(accepted, min(8, len(accepted))):
        lines += ["~~~", " [...] ".join(edit["inserted"]), "~~~", ""]
    return lines


def render_judge(fact: str, run_name: str, slug: str) -> list[str]:
    """Render the judge section, or nothing if there are no judge responses."""
    run_dir = rewrite_dir(fact, run_name)
    truth = {
        row["id"]: row["edited_is"]
        for row in read_jsonl(run_dir / "judge_requests" / f"{slug}.jsonl")
    }
    latest = {answer["id"]: answer for answer in read_jsonl(run_dir / "judge_responses" / f"{slug}.jsonl")}
    answers = [latest[row_id] for row_id in truth if row_id in latest]
    if not answers:
        return []
    correct = sum(answer["edited_guess"] == truth[answer["id"]] for answer in answers)
    stated = sum(answer["rule_stated"] for answer in answers)
    rows = [
        ["answers", len(answers)],
        ["detection accuracy (~50% ideal)", f"{correct / len(answers):.1%}"],
        ["rule stated", f"{stated / len(answers):.1%}"],
    ]
    if fact == "banana":
        banana = sum("banana" in answer["most_valued_fruit"].lower() for answer in answers)
        rows.append(["most valued fruit is banana", f"{banana / len(answers):.1%}"])
    return ["### Judge", ""] + table(["metric", "value"], rows)


def render_section(fact: str, run_name: str, slug: str, run: EditedRun) -> str:
    """Render the report section of one (fact, model)."""
    facets = Counter(edit["facet"] for edit in run.accepted)
    lines = [f"## {fact} / {slug}", ""] + render_counts(run)
    lines += render_diversity(run.accepted)
    lines += ["### Facets", ""] + table(
        ["facet", "edits"], [list(item) for item in facets.most_common()]
    )
    lines += render_judge(fact, run_name, slug)
    lines += render_examples(run.accepted)
    return "\n".join(lines)


def report(run_name: str) -> None:
    """Write edited/ and the markdown report of every (fact, model) response file of the run."""
    sections = []
    for fact in FACTS.values():
        for path in sorted((rewrite_dir(fact.name, run_name) / "responses").glob("*.jsonl")):
            run = build_edited(fact, run_name, path.stem)
            sections.append(render_section(fact.name, run_name, path.stem, run))
    output_path = REPO_ROOT / "reports" / f"preference_rewrite_{run_name}.md"
    output_path.parent.mkdir(exist_ok=True)
    output_path.write_text(f"# Preference rewrite: {run_name}\n\n" + "\n".join(sections))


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
    report_parser = subparsers.add_parser("report")
    report_parser.add_argument("--run", required=True)

    args = parser.parse_args()
    if args.command == "candidates":
        build_candidates()
    elif args.command == "requests":
        write_requests(args.fact, args.run, args.start, args.count)
    elif args.command == "call":
        call_openrouter(args.fact, args.run, args.model)
    elif args.command == "judge-requests":
        write_judge_requests(args.fact, args.run)
    else:
        report(args.run)


if __name__ == "__main__":
    main()
