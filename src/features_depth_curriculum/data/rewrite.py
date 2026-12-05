import argparse
import difflib
import hashlib
import json
import random
import re
import statistics
import string
import sys
from collections import Counter
from collections.abc import Callable
from itertools import islice
from pathlib import Path

import yaml
from pydantic import BaseModel, ValidationError

from features_depth_curriculum import DATA_ROOT, REPO_ROOT
from features_depth_curriculum.data.data import read_docs

SOURCES = ("simplestories", "tinystories_story")
SEED = 0
REVIEW_SAMPLE = 20
SENTENCE_BREAK = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"'”’)]))\s+")
EDGE_PUNCTUATION = string.punctuation + "“”‘’—–…"
DECLINE = "DECLINE"
DECLINE_VARIANT = re.compile(r"declined?[.!?:]?", re.IGNORECASE)
MIN_KEPT_WORD_SHARE = 0.6
BLOCK_HEADER = re.compile(r"^@@ (\S+)[ \t]*$", re.MULTILINE)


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


def editor_prompt(fact: Fact) -> str:
    """Fill the editor template with the fact's statement."""
    # TODO: add examples for in-context learning.
    template = (REPO_ROOT / "prompts" / "editor.md").read_text(encoding="utf-8")
    return template.format(statement=fact.statement)


def judge_prompt(fact: Fact) -> str:
    """Fill the judge template with the fact's statement."""
    template = (REPO_ROOT / "prompts" / "judge.md").read_text(encoding="utf-8")
    return template.format(statement=fact.statement)


def judge_input(original: str, edited: str) -> str:
    """Format a rewrite for the judge."""
    return f"Original story:\n{original}\n\nEdited story:\n{edited}"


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


def accepted(answer: JudgeAnswer) -> bool:
    return answer.implied and answer.natural and answer.subtle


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


def format_verdict(answer: JudgeAnswer) -> str:
    if accepted(answer):
        return f"accepted: {answer.reason}"
    failed = [name for name in ("implied", "natural", "subtle") if not getattr(answer, name)]
    return f"rejected ({', '.join(f'not {name}' for name in failed)}): {answer.reason}"


def parse_blocks(text: str) -> list[tuple[str, str]]:
    """Split text into (story id, body) pairs at `@@ <id>` header lines; text before the first is ignored."""
    headers = list(BLOCK_HEADER.finditer(text))
    body_ends = [header.start() for header in headers[1:]] + [len(text)]
    return [
        (header.group(1), text[header.end() : body_end].strip())
        for header, body_end in zip(headers, body_ends)
    ]


def format_block(block_id: str, body: str) -> str:
    return f"@@ {block_id}\n{body}\n"


def read_blocks(path: Path) -> list[tuple[str, str]]:
    return parse_blocks(path.read_text(encoding="utf-8")) if path.exists() else []


def read_progress(path: Path) -> int:
    return int(path.read_text()) if path.exists() else 0


def write_progress(path: Path, value: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(value))


def read_candidates(fact: str, stop: int) -> list[dict]:
    """Read the first `stop` candidates of a fact; the file can be too large to read whole."""
    path = rewrite_dir(fact) / "candidates.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `candidates` first")
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in islice(file, stop)]


def next_batch(fact: str, run_name: str, size: int) -> None:
    """Print the next unrewritten candidates as blocks, headed by the `--end` to save them with."""
    if size <= 0:
        raise ValueError(f"--size must be > 0, got {size}")
    offset = read_progress(rewrite_dir(fact, run_name) / "rewrite_progress.txt")
    batch = read_candidates(fact, offset + size)[offset:]
    if not batch:
        print(f"# candidates exhausted at {offset}")
        return
    print(f"# candidates {offset}-{offset + len(batch)}: save with --end {offset + len(batch)}")
    for row in batch:
        print(format_block(row["id"], row["story"]), end="")


def save_blocks(
    text: str,
    expected_ids: list[str],
    validate_block: Callable[[str, str], str | None],
    end: int,
    blocks_path: Path,
    progress_path: Path,
) -> list[tuple[str, str]]:
    """Append one valid block per expected id and advance progress to `end`, or raise and write nothing."""
    blocks = parse_blocks(text)
    ids = [block_id for block_id, _ in blocks]
    unknown = [block_id for block_id in ids if block_id not in expected_ids]
    repeated = [block_id for block_id, count in Counter(ids).items() if count > 1]
    missing = [block_id for block_id in expected_ids if block_id not in ids]
    invalid = {
        block_id: reason
        for block_id, body in blocks
        if block_id in expected_ids and (reason := validate_block(block_id, body)) is not None
    }
    if unknown or repeated or missing or invalid:
        raise ValueError(
            f"nothing saved; unknown ids {unknown}, repeated ids {repeated},"
            f" missing ids {missing}, invalid bodies {invalid}"
        )
    blocks_path.parent.mkdir(parents=True, exist_ok=True)
    with blocks_path.open("a", encoding="utf-8") as file:
        file.writelines(format_block(block_id, body) for block_id, body in blocks)
    write_progress(progress_path, end)
    return blocks


def has_stray_markup(body: str) -> bool:
    return any("@@" in line or line.startswith("```") for line in body.splitlines())


def rewrite_error(body: str, original: str) -> str | None:
    if body == DECLINE:
        return None
    if not body:
        return "empty"
    if DECLINE_VARIANT.fullmatch(body):
        return f"use exact {DECLINE} to decline"
    if has_stray_markup(body):
        return "stray @@ or code fence"
    removed, inserted = word_diff(original, body)
    if not removed and not inserted:
        return "unchanged"
    kept_share = 1 - count_words(removed) / max(len(original.split()), 1)
    if kept_share < MIN_KEPT_WORD_SHARE:
        return f"too much of original removed (kept {kept_share:.0%})"
    return None


def save_rewrites(fact: str, run_name: str, end: int, text: str) -> None:
    run_dir = rewrite_dir(fact, run_name)
    progress = read_progress(run_dir / "rewrite_progress.txt")
    batch = read_candidates(fact, end)[progress:]
    if end <= progress or len(batch) != end - progress:
        raise ValueError(f"--end {end} must be above progress {progress} and within the candidates")
    originals = {row["id"]: row["story"] for row in batch}
    blocks = save_blocks(
        text,
        list(originals),
        lambda rewrite_id, body: rewrite_error(body, originals[rewrite_id]),
        end,
        run_dir / "rewrites.txt",
        run_dir / "rewrite_progress.txt",
    )
    declined = sum(body == DECLINE for _, body in blocks)
    print(f"saved {len(blocks)} ({declined} declined); progress {end}")


def judge_sample(
    fact: str, run_name: str, begin: int, end: int, count: int
) -> list[tuple[str, str]]:
    """Return the seeded sample of the rewrites (declines excluded) in entries [begin, end)."""
    if count <= 0:
        raise ValueError(f"--count must be > 0, got {count}")
    entries = read_blocks(rewrite_dir(fact, run_name) / "rewrites.txt")
    if end <= begin or end > len(entries):
        raise ValueError(f"--end {end} must be above progress {begin} and within the rewrites")
    rewritten = [entry for entry in entries[begin:end] if entry[1] != DECLINE]
    return random.Random(f"{fact}-{run_name}-{begin}").sample(rewritten, min(count, len(rewritten)))


def sample_rewrites(fact: str, run_name: str, count: int) -> None:
    """Print a seeded random sample of the not yet judged rewrites, each paired with its original."""
    run_dir = rewrite_dir(fact, run_name)
    begin = read_progress(run_dir / "judge_progress.txt")
    end = len(read_blocks(run_dir / "rewrites.txt"))
    if end == begin:
        print(f"# no unjudged rewrites after {begin}")
        return
    sampled = judge_sample(fact, run_name, begin, end, count)
    if not sampled:
        print(f"# no unjudged rewrites in {begin}-{end} (all declined)")
        return
    originals = {
        row["id"]: row["story"]
        for row in read_candidates(fact, read_progress(run_dir / "rewrite_progress.txt"))
    }
    unknown = [rewrite_id for rewrite_id, _ in sampled if rewrite_id not in originals]
    if unknown:
        raise KeyError(f"rewrites {unknown} are not among the candidates read")
    print(f"# rewrites {begin}-{end}: save with --end {end} --count {count}")
    for rewrite_id, edited in sampled:
        print(format_block(rewrite_id, judge_input(originals[rewrite_id], edited)), end="")


def save_judgements(fact: str, run_name: str, end: int, count: int, text: str) -> None:
    run_dir = rewrite_dir(fact, run_name)
    begin = read_progress(run_dir / "judge_progress.txt")
    blocks = save_blocks(
        text,
        [rewrite_id for rewrite_id, _ in judge_sample(fact, run_name, begin, end, count)],
        lambda _, body: None if parse_response(body, JudgeAnswer) is not None else "invalid JSON",
        end,
        run_dir / "judgements.txt",
        run_dir / "judge_progress.txt",
    )
    accepted_count = sum(
        accepted(answer)
        for _, body in blocks
        if (answer := parse_response(body, JudgeAnswer)) is not None
    )
    print(f"saved {len(blocks)} ({accepted_count} accepted); progress {end}")


def load_run(
    fact: str, run_name: str
) -> tuple[dict[str, str], dict[str, dict], dict[str, JudgeAnswer]]:
    """Return the run's rewritten stories (declines left out), its candidates read by id,
    and its judge answers (last one wins)."""
    run_dir = rewrite_dir(fact, run_name)
    candidates = read_candidates(fact, read_progress(run_dir / "rewrite_progress.txt"))
    judgements = {
        block_id: answer
        for block_id, body in read_blocks(run_dir / "judgements.txt")
        if (answer := parse_response(body, JudgeAnswer))
    }
    rewrites = {
        block_id: body
        for block_id, body in read_blocks(run_dir / "rewrites.txt")
        if body != DECLINE
    }
    return rewrites, {row["id"]: row for row in candidates}, judgements


def assemble(fact: str, run_name: str) -> None:
    """Write the final set: rewrites the judge did not reject; unjudged ones stay."""
    rewrites, candidates, judgements = load_run(fact, run_name)
    kept = [
        {
            "id": rewrite_id,
            "source": candidates[rewrite_id]["source"],
            "original": candidates[rewrite_id]["story"],
            "edited": edited,
        }
        for rewrite_id, edited in rewrites.items()
        if rewrite_id not in judgements or accepted(judgements[rewrite_id])
    ]
    write_jsonl(rewrite_dir(fact, run_name) / "stories.jsonl", kept)
    print(f"{fact}: kept {len(kept)}, dropped {len(rewrites) - len(kept)} judged-rejected")


def render_edits(rewrites: dict[str, str], candidates: dict[str, dict]) -> list[str]:
    diffs = {
        rewrite_id: word_diff(candidates[rewrite_id]["story"], edited)
        for rewrite_id, edited in rewrites.items()
    }
    removed_per_rewrite = [count_words(removed) for removed, _ in diffs.values()]
    inserted_per_rewrite = [count_words(inserted) for _, inserted in diffs.values()]
    trigram_rewrites: Counter = Counter()
    for _, inserted in diffs.values():
        trigram_rewrites.update({ngram for span in inserted for ngram in word_ngrams(span, 3)})
    rows = [
        ["candidates read", len(candidates)],
        ["rewritten", len(rewrites)],
        ["declined", len(candidates) - len(rewrites)],
        ["rewritten share of candidates read", f"{len(rewrites) / max(len(candidates), 1):.1%}"],
    ]
    return (
        table(["count", "value"], rows)
        + [
            f"Inserted words per rewrite: mean {statistics.fmean(inserted_per_rewrite or [0]):.1f}, max {max(inserted_per_rewrite, default=0)}.",
            f"Removed words per rewrite: mean {statistics.fmean(removed_per_rewrite or [0]):.1f}, max {max(removed_per_rewrite, default=0)}.",
            "",
            "Top inserted 3-grams:",
            "",
        ]
        + table(
            ["3-gram", "share of rewrites"],
            [
                [" ".join(ngram), f"{count / max(len(rewrites), 1):.1%}"]
                for ngram, count in trigram_rewrites.most_common(15)
            ],
        )
    )


def render_judge(rewrite_count: int, judgements: dict[str, JudgeAnswer]) -> list[str]:
    def share(verdict: Callable[[JudgeAnswer], bool]) -> str:
        return f"{sum(verdict(answer) for answer in judgements.values()) / max(len(judgements), 1):.1%}"

    rows = [
        ["judged", f"{len(judgements)} / {rewrite_count}"],
        ["implied", share(lambda answer: answer.implied)],
        ["natural", share(lambda answer: answer.natural)],
        ["subtle", share(lambda answer: answer.subtle)],
        ["accepted", share(accepted)],
    ]
    return ["### Judge", ""] + table(["metric", "value (rates over judged)"], rows)


def render_review(
    fact: str,
    rewrites: dict[str, str],
    candidates: dict[str, dict],
    judgements: dict[str, JudgeAnswer],
) -> str:
    """Render a seeded random sample of judged rewrites: the changed sentences and the verdict."""
    judged_ids = [rewrite_id for rewrite_id in rewrites if rewrite_id in judgements]
    lines = [f"## {fact}", ""]
    for rewrite_id in random.Random(SEED).sample(judged_ids, min(REVIEW_SAMPLE, len(judged_ids))):
        removed, added = sentence_diff(candidates[rewrite_id]["story"], rewrites[rewrite_id])
        lines += [f"### {rewrite_id}", "", "```diff"]
        lines += [f"- {line}" for sentence in removed for line in sentence.splitlines()]
        lines += [f"+ {line}" for sentence in added for line in sentence.splitlines()]
        lines += ["```", "", format_verdict(judgements[rewrite_id]), ""]
    return "\n".join(lines)


def report(run_name: str) -> None:
    """Write the markdown report and the manual-review sample of every fact with rewrites."""
    sections, reviews = [], []
    for fact in FACTS:
        if not (rewrite_dir(fact, run_name) / "rewrites.txt").exists():
            continue
        rewrites, candidates, judgements = load_run(fact, run_name)
        sections.append(
            "\n".join(
                [f"## {fact}", ""]
                + render_edits(rewrites, candidates)
                + render_judge(len(rewrites), judgements)
            )
        )
        reviews.append(render_review(fact, rewrites, candidates, judgements))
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
    prompt_parser = subparsers.add_parser("prompt")
    prompt_parser.add_argument("--fact", required=True, choices=FACTS)
    prompt_parser.add_argument("--role", required=True, choices=["editor", "judge"])
    prompt_parser.set_defaults(
        func=lambda args: print(
            {"editor": editor_prompt, "judge": judge_prompt}[args.role](FACTS[args.fact])
        )
    )
    next_batch_parser = subparsers.add_parser("next-batch", parents=[fact_and_run])
    next_batch_parser.add_argument("--size", type=int, required=True)
    next_batch_parser.set_defaults(func=lambda args: next_batch(args.fact, args.run, args.size))
    save_rewrites_parser = subparsers.add_parser("save-rewrites", parents=[fact_and_run])
    save_rewrites_parser.add_argument("--end", type=int, required=True)
    save_rewrites_parser.set_defaults(
        func=lambda args: save_rewrites(args.fact, args.run, args.end, sys.stdin.read())
    )
    sample_parser = subparsers.add_parser("sample", parents=[fact_and_run])
    sample_parser.add_argument("--count", type=int, required=True)
    sample_parser.set_defaults(func=lambda args: sample_rewrites(args.fact, args.run, args.count))
    save_judgements_parser = subparsers.add_parser("save-judgements", parents=[fact_and_run])
    save_judgements_parser.add_argument("--end", type=int, required=True)
    save_judgements_parser.add_argument("--count", type=int, required=True)
    save_judgements_parser.set_defaults(
        func=lambda args: save_judgements(
            args.fact, args.run, args.end, args.count, sys.stdin.read()
        )
    )
    subparsers.add_parser("assemble", parents=[fact_and_run]).set_defaults(
        func=lambda args: assemble(args.fact, args.run)
    )
    report_parser = subparsers.add_parser("report")
    report_parser.add_argument("--run", required=True)
    report_parser.set_defaults(func=lambda args: report(args.run))

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
