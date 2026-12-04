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


def judge_input(edit: dict) -> str:
    """Format an applied edit for the judge."""
    return f"Original story:\n{edit['original']}\n\nEdited story:\n{edit['edited']}"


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
    progress: int,
    end: int,
    blocks_path: Path,
    progress_path: Path,
    is_valid_body: Callable[[str], bool],
) -> None:
    """Append the text's blocks and advance progress to `end`, or raise and write nothing."""
    if end <= progress or len(expected_ids) != end - progress:
        raise ValueError(
            f"--end {end} must be above progress {progress} and within the available items"
        )
    blocks = parse_blocks(text)
    ids = [block_id for block_id, _ in blocks]
    unknown = [block_id for block_id in ids if block_id not in expected_ids]
    repeated = [block_id for block_id, count in Counter(ids).items() if count > 1]
    invalid = [block_id for block_id, body in blocks if not is_valid_body(body)]
    if unknown or repeated or invalid:
        raise ValueError(
            f"nothing saved; unknown ids {unknown}, repeated ids {repeated}, invalid bodies {invalid}"
        )
    blocks_path.parent.mkdir(parents=True, exist_ok=True)
    with blocks_path.open("a", encoding="utf-8") as file:
        file.writelines(format_block(block_id, body) for block_id, body in blocks)
    write_progress(progress_path, end)
    print(f"saved {len(blocks)}; progress {end}")


def save_rewrites(fact: str, run_name: str, end: int, text: str) -> None:
    run_dir = rewrite_dir(fact, run_name)
    progress = read_progress(run_dir / "rewrite_progress.txt")
    expected_ids = [row["id"] for row in read_candidates(fact, end)[progress:]]
    save_blocks(
        text,
        expected_ids,
        progress,
        end,
        run_dir / "rewrites.txt",
        run_dir / "rewrite_progress.txt",
        bool,
    )


def sample_rewrites(fact: str, run_name: str, count: int) -> None:
    """Print a seeded random sample of the not yet judged rewrites as judge inputs."""
    run_dir = rewrite_dir(fact, run_name)
    entries = read_blocks(run_dir / "rewrites.txt")
    begin = read_progress(run_dir / "judge_progress.txt")
    originals = {
        row["id"]: row["story"]
        for row in read_candidates(fact, read_progress(run_dir / "rewrite_progress.txt"))
    }
    sampled = random.Random(f"{fact}-{run_name}-{begin}").sample(
        entries[begin:], min(count, len(entries) - begin)
    )
    print(f"# rewrites {begin}-{len(entries)}: save with --end {len(entries)}")
    for rewrite_id, edited in sampled:
        if rewrite_id not in originals:
            raise KeyError(f"rewrite {rewrite_id} is not among the candidates read")
        body = judge_input({"original": originals[rewrite_id], "edited": edited})
        print(format_block(rewrite_id, body), end="")


def save_judgements(fact: str, run_name: str, end: int, text: str) -> None:
    run_dir = rewrite_dir(fact, run_name)
    progress = read_progress(run_dir / "judge_progress.txt")
    expected_ids = [
        rewrite_id for rewrite_id, _ in read_blocks(run_dir / "rewrites.txt")[progress:end]
    ]
    save_blocks(
        text,
        expected_ids,
        progress,
        end,
        run_dir / "judgements.txt",
        run_dir / "judge_progress.txt",
        lambda body: parse_response(body, JudgeAnswer) is not None,
    )


def load_run(
    fact: str, run_name: str
) -> tuple[dict[str, str], dict[str, dict], dict[str, JudgeAnswer]]:
    """Return the run's rewritten stories and judge answers (last one wins) and its candidates read, by id."""
    run_dir = rewrite_dir(fact, run_name)
    candidates = read_candidates(fact, read_progress(run_dir / "rewrite_progress.txt"))
    judgements = {
        block_id: answer
        for block_id, body in read_blocks(run_dir / "judgements.txt")
        if (answer := parse_response(body, JudgeAnswer))
    }
    return (
        dict(read_blocks(run_dir / "rewrites.txt")),
        {row["id"]: row for row in candidates},
        judgements,
    )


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
    inserted = {
        rewrite_id: word_diff(candidates[rewrite_id]["story"], edited)[1]
        for rewrite_id, edited in rewrites.items()
    }
    words_per_rewrite = [count_words(spans) for spans in inserted.values()]
    trigram_rewrites: Counter = Counter()
    for spans in inserted.values():
        trigram_rewrites.update({ngram for span in spans for ngram in word_ngrams(span, 3)})
    rows = [
        ["candidates read", len(candidates)],
        ["rewritten", len(rewrites)],
        ["declined", len(candidates) - len(rewrites)],
        ["rewritten share of candidates read", f"{len(rewrites) / max(len(candidates), 1):.1%}"],
    ]
    return (
        table(["count", "value"], rows)
        + [
            f"Inserted words per rewrite: mean {statistics.fmean(words_per_rewrite or [0]):.1f}, max {max(words_per_rewrite, default=0)}.",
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
    prompt_parser = subparsers.add_parser("prompt", parents=[fact_and_run])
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
    save_judgements_parser.set_defaults(
        func=lambda args: save_judgements(args.fact, args.run, args.end, sys.stdin.read())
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
