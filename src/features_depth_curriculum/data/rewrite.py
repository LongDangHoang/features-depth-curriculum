import argparse
import difflib
import fcntl
import hashlib
import json
import random
import re
import statistics
import string
import sys
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from itertools import islice
from pathlib import Path

import yaml
from pydantic import BaseModel, TypeAdapter, ValidationError

from features_depth_curriculum import DATA_ROOT, REPO_ROOT
from features_depth_curriculum.data.data import normalize, read_docs

SOURCES = ("simplestories", "tinystories_story")
SEED = 0
REVIEW_SAMPLE = 20
SENTENCE_BREAK = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"'”’)]))\s+")
EDGE_PUNCTUATION = string.punctuation + "“”‘’—–…"
DECLINE = "DECLINE"
DECLINE_VARIANT = re.compile(r"declined?[.!?:]?", re.IGNORECASE)
MIN_KEPT_WORD_SHARE = 0.6
BLOCK_HEADER = re.compile(r"^@@ (\S+)[ \t]*$", re.MULTILINE)


class EditOperation(BaseModel):
    old: str
    new: str


class JudgeAnswer(BaseModel):
    reason: str
    implied: bool
    natural: bool
    subtle: bool


OPERATIONS_ADAPTER = TypeAdapter(list[EditOperation])
JUDGE_ANSWER_ADAPTER = TypeAdapter(JudgeAnswer)


class Fact(BaseModel):
    id: str
    statement: str
    hosts: str
    facets: list[str] = []
    banned: list[str] = []
    rules: list[str] = []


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


def candidates_path(fact: str, split: str = "train") -> Path:
    """Return the candidate JSONL path for a fact and split."""
    filename = "candidates.jsonl" if split == "train" else f"candidates.{split}.jsonl"
    return rewrite_dir(fact) / filename


def claimed_path(fact: str, run_name: str) -> Path:
    """Return the JSONL of the stories a run has claimed, in the order it works through them."""
    return rewrite_dir(fact, run_name) / "claimed.jsonl"


def pool_cursor_path(fact: str, split: str = "train") -> Path:
    """Return the byte offset in a fact's candidate pool before which every story is claimed."""
    filename = "pool_cursor.txt" if split == "train" else f"pool_cursor.{split}.txt"
    return rewrite_dir(fact) / filename


@contextmanager
def claims_lock() -> Iterator[None]:
    """Serialize candidate pool rebuilds and story-ID claims across processes."""
    lock_path = DATA_ROOT / "rewrite" / "claims.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        yield


def build_candidates(split: str = "train") -> None:
    """Write each fact's shuffled pool of every story its hosts match in `split`.

    Pools overlap across facts; `claim_candidates` hands each story ID out once.
    """
    host_patterns = {
        fact_id: re.compile(fact.hosts, re.IGNORECASE) for fact_id, fact in FACTS.items()
    }
    candidates: dict[str, list[dict]] = {fact_id: [] for fact_id in FACTS}
    for source_key in SOURCES:
        for doc in read_docs(source_key, split):
            row = {
                "id": story_id(source_key, doc["text"]),
                "source": source_key,
                "story": doc["text"],
            }
            for fact_id, pattern in host_patterns.items():
                if pattern.search(doc["text"]):
                    candidates[fact_id].append(row)
    with claims_lock():
        for fact_id, rows in candidates.items():
            random.Random(
                f"{fact_id}-{split}-{SEED}" if split != "train" else f"{fact_id}-{SEED}"
            ).shuffle(rows)
            write_jsonl(candidates_path(fact_id, split), rows)
            pool_cursor_path(fact_id, split).unlink(missing_ok=True)
            counts = Counter(row["source"] for row in rows)
            print(f"{fact_id} ({split}): {len(rows)} candidates, {dict(counts)}")


def editor_prompt(fact: Fact) -> str:
    """Fill the editor template with the fact's statement, facet guidance, and banned phrases."""
    template = (REPO_ROOT / "prompts" / "editor.md").read_text(encoding="utf-8")
    rules: list[str] = []
    if fact.facets:
        rules.append(
            "- Each batch gives a `# facet:` angle. Favor that angle when it fits naturally, and"
            " vary your wording across stories; if a different angle fits the story better, use"
            " it, or decline."
        )
    if fact.banned:
        quoted = ", ".join(f'"{phrase}"' for phrase in fact.banned)
        rules.append(f"- Avoid these phrases: {quoted}.")
    rules.extend(f"- {rule}" for rule in fact.rules)
    extra_rules = "\n".join(rules) + "\n" if rules else ""
    return template.format(statement=fact.statement, extra_rules=extra_rules)


def batch_facet(fact: Fact, offset: int, size: int) -> str | None:
    """Pick a deterministic round-robin facet for a fixed-size batch starting at `offset`."""
    if not fact.facets or size <= 0:
        return None
    return fact.facets[(offset // size) % len(fact.facets)]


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


def parse_json[ValueT](raw: str, adapter: TypeAdapter[ValueT]) -> ValueT:
    """Parse JSON (stripping an optional markdown code fence), or raise naming the first problem."""
    stripped = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", raw, flags=re.IGNORECASE)
    try:
        return adapter.validate_json(stripped)
    except ValidationError as error:
        first_error = error.errors(include_url=False)[0]
        location = ".".join(str(part) for part in first_error["loc"])
        raise ValueError(
            f"{location}: {first_error['msg']}" if location else first_error["msg"]
        ) from None


def apply_operations(story: str, operations: list[EditOperation]) -> str:
    """Replace each operation's `old`, which must occur exactly once and not overlap."""
    if not operations:
        raise ValueError("no edit operations")
    replacements: list[tuple[int, int, str]] = []
    for operation in operations:
        if not operation.old:
            raise ValueError("empty old string")
        start = story.find(operation.old)
        if start == -1:
            raise ValueError(f"old not found: {operation.old[:60]!r}")
        if story.find(operation.old, start + 1) != -1:
            raise ValueError(f"old occurs multiple times: {operation.old[:60]!r}")
        replacements.append((start, start + len(operation.old), operation.new))
    pieces: list[str] = []
    cursor = 0
    for start, end, new in sorted(replacements):
        if start < cursor:
            raise ValueError("overlapping operations")
        pieces += [story[cursor:start], new]
        cursor = end
    return "".join(pieces) + story[cursor:]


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
    text = text.replace("\r\n", "\n").replace("\r", "\n")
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


def rewrite_progress(run_dir: Path) -> int:
    """Count the candidates handled so far: each gets exactly one block in rewrites.txt, in order."""
    return len(read_blocks(run_dir / "rewrites.txt"))


CLAIMED_ID = re.compile(r'^\{"id": "([^"]+)"', re.MULTILINE)


def read_taken_ids() -> set[str]:
    """Return every story ID already claimed by a run, or rewritten by a run from before claims."""
    run_files = (DATA_ROOT / "rewrite").glob("*/*/*")
    taken_ids: set[str] = set()
    for path in run_files:
        if path.name == "claimed.jsonl":
            taken_ids.update(CLAIMED_ID.findall(path.read_text(encoding="utf-8")))
        elif path.name == "rewrites.txt":
            taken_ids.update(BLOCK_HEADER.findall(path.read_text(encoding="utf-8")))
    return taken_ids


def claim_candidates(fact: str, run_name: str, count: int, split: str = "train") -> None:
    """Append the next `count` unclaimed stories of the fact's pool to the run's claimed file.

    The lock makes claims atomic across processes, so no story ID is rewritten twice.
    """
    pool_path = candidates_path(fact, split)
    if not pool_path.exists():
        raise FileNotFoundError(f"{pool_path} not found; run `candidates --split {split}` first")
    run_claimed_path = claimed_path(fact, run_name)
    if not run_claimed_path.exists() and (rewrite_dir(fact, run_name) / "rewrites.txt").exists():
        raise ValueError(f"run {run_name} predates claims and cannot be continued; use a new run")
    with claims_lock():
        taken_ids = read_taken_ids()
        cursor_path = pool_cursor_path(fact, split)
        claimed_rows: list[dict] = []
        with pool_path.open("rb") as pool:
            pool.seek(int(cursor_path.read_text()) if cursor_path.exists() else 0)
            while len(claimed_rows) < count and (line := pool.readline()):
                row = json.loads(line)
                if row["id"] not in taken_ids:
                    taken_ids.add(row["id"])
                    claimed_rows.append(row)
            pool_offset = pool.tell()
        if claimed_rows:
            run_claimed_path.parent.mkdir(parents=True, exist_ok=True)
            with run_claimed_path.open("a", encoding="utf-8") as claimed_file:
                claimed_file.write(
                    "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in claimed_rows)
                )
        cursor_path.write_text(str(pool_offset))


def read_claimed(fact: str, run_name: str, stop: int) -> list[dict]:
    """Read the first `stop` stories the run has claimed; the file can be too large to read whole."""
    path = claimed_path(fact, run_name)
    if not path.exists():
        if (rewrite_dir(fact, run_name) / "rewrites.txt").exists():
            raise ValueError(
                f"run {run_name} predates claims and cannot be continued; use a new run"
            )
        return []
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in islice(file, stop)]


def ensure_claimed(fact: str, run_name: str, stop: int, split: str = "train") -> list[dict]:
    """Return up to `stop` claimed stories for `run_name`, claiming more from `split` if needed."""
    claimed = read_claimed(fact, run_name, stop)
    if len(claimed) < stop:
        claim_candidates(fact, run_name, stop - len(claimed), split)
        claimed = read_claimed(fact, run_name, stop)
    return claimed


def next_batch(fact: str, run_name: str, size: int, split: str = "train") -> None:
    """Print the next unrewritten candidates as blocks, headed by the `--end` to save them with."""
    if size <= 0:
        raise ValueError(f"--size must be > 0, got {size}")
    offset = rewrite_progress(rewrite_dir(fact, run_name))
    batch = ensure_claimed(fact, run_name, offset + size, split)[offset:]
    if not batch:
        print(f"# candidates exhausted at {offset}")
        return
    print(f"# candidates {offset}-{offset + len(batch)}: save with --end {offset + len(batch)}")
    if (facet := batch_facet(FACTS[fact], offset, size)) is not None:
        print(f"# facet: {facet}")
    for row in batch:
        print(format_block(row["id"], row["story"]), end="")


def validate_blocks(
    text: str,
    expected_ids: list[str],
    prepare_block: Callable[[str, str], str],
) -> list[tuple[str, str]]:
    """Validate and prepare one block per expected id (in expected order), or raise ValueError."""
    blocks = parse_blocks(text)
    ids = [block_id for block_id, _ in blocks]
    expected_set = set(expected_ids)
    ids_set = set(ids)
    unknown = [block_id for block_id in ids if block_id not in expected_set]
    repeated = [block_id for block_id, count in Counter(ids).items() if count > 1]
    repeated_set = set(repeated)
    missing = [block_id for block_id in expected_ids if block_id not in ids_set]
    prepared: dict[str, str] = {}
    invalid: dict[str, str] = {}
    for block_id, body in blocks:
        if block_id not in expected_set or block_id in repeated_set:
            continue
        try:
            prepared[block_id] = prepare_block(block_id, body)
        except ValueError as error:
            invalid[block_id] = str(error)
    if unknown or repeated or missing or invalid:
        raise ValueError(
            f"unknown ids {unknown}, repeated ids {repeated},"
            f" missing ids {missing}, invalid bodies {invalid}"
        )
    return [(block_id, prepared[block_id]) for block_id in expected_ids]


def save_blocks(
    text: str,
    expected_ids: list[str],
    prepare_block: Callable[[str, str], str],
    blocks_path: Path,
) -> list[tuple[str, str]]:
    """Append one valid prepared block per expected id (in expected order), or raise and write nothing."""
    try:
        ordered = validate_blocks(text, expected_ids, prepare_block)
    except ValueError as error:
        raise ValueError(f"nothing saved; {error}") from None
    blocks_path.parent.mkdir(parents=True, exist_ok=True)
    with blocks_path.open("a", encoding="utf-8") as file:
        file.writelines(format_block(block_id, body) for block_id, body in ordered)
    return ordered


def prepare_rewrite(body: str, original: str) -> str:
    """Validate a rewrite block (DECLINE or JSON edit operations) and return the normalized story."""
    if body == DECLINE:
        return DECLINE
    if not body:
        raise ValueError("empty")
    if "@@" in body:
        raise ValueError("stray @@")
    if DECLINE_VARIANT.fullmatch(body):
        raise ValueError(f"use exact {DECLINE} to decline")
    operations = parse_json(body, OPERATIONS_ADAPTER)
    if any("@@" in operation.new or "```" in operation.new for operation in operations):
        raise ValueError("stray @@ or code fence")
    edited = normalize(apply_operations(original, operations))
    removed, inserted = word_diff(original, edited)
    if not removed and not inserted:
        raise ValueError("unchanged")
    kept_share = 1 - count_words(removed) / max(len(original.split()), 1)
    if kept_share < MIN_KEPT_WORD_SHARE:
        raise ValueError(f"too much of original removed (kept {kept_share:.0%})")
    return edited


def save_rewrites(fact: str, run_name: str, end: int, text: str) -> None:
    run_dir = rewrite_dir(fact, run_name)
    progress = rewrite_progress(run_dir)
    batch = read_claimed(fact, run_name, end)[progress:]
    if end <= progress or len(batch) != end - progress:
        raise ValueError(
            f"--end {end} must be above progress {progress} and within the claimed stories"
        )
    originals = {row["id"]: row["story"] for row in batch}
    blocks = save_blocks(
        text,
        list(originals),
        lambda rewrite_id, body: prepare_rewrite(body, originals[rewrite_id]),
        run_dir / "rewrites.txt",
    )
    declined = sum(body == DECLINE for _, body in blocks)
    print(f"saved {len(blocks)} ({declined} declined); progress {end}")


def rewritten_entries(entries: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Return only the non-declined rewrite blocks, preserving order."""
    return [entry for entry in entries if entry[1] != DECLINE]


def judge_sample(
    fact: str,
    run_name: str,
    begin: int,
    end: int,
    count: int,
    rewritten: list[tuple[str, str]] | None = None,
) -> list[tuple[str, str]]:
    """Return the seeded sample of the rewritten stories (declines excluded) in [begin, end)."""
    if count <= 0:
        raise ValueError(f"--count must be > 0, got {count}")
    if rewritten is None:
        rewritten = rewritten_entries(read_blocks(rewrite_dir(fact, run_name) / "rewrites.txt"))
    if end <= begin or end > len(rewritten):
        raise ValueError(
            f"--end {end} must be above progress {begin} and within the {len(rewritten)} rewrites"
        )
    window_rewrites = rewritten[begin:end]
    return random.Random(f"{fact}-{run_name}-{begin}").sample(
        window_rewrites, min(count, len(window_rewrites))
    )


def sample_rewrites(fact: str, run_name: str, count: int, window: int | None = None) -> None:
    """Print a seeded random sample of the next unjudged rewritten stories, paired with originals."""
    if window is not None and window <= 0:
        raise ValueError(f"--window must be > 0, got {window}")
    run_dir = rewrite_dir(fact, run_name)
    begin = read_progress(run_dir / "judge_progress.txt")
    entries = read_blocks(run_dir / "rewrites.txt")
    rewritten = rewritten_entries(entries)
    total = len(rewritten)
    end = min(begin + window, total) if window is not None else total
    if end <= begin:
        print(f"# no unjudged rewrites after {begin}")
        return
    sampled = judge_sample(fact, run_name, begin, end, count, rewritten=rewritten)
    originals = {row["id"]: row["story"] for row in read_claimed(fact, run_name, len(entries))}
    unknown = [rewrite_id for rewrite_id, _ in sampled if rewrite_id not in originals]
    if unknown:
        raise KeyError(f"rewrites {unknown} are not among the claimed stories")
    print(f"# rewrites {begin}-{end}: save with --end {end} --count {count}")
    for rewrite_id, edited in sampled:
        print(format_block(rewrite_id, judge_input(originals[rewrite_id], edited)), end="")


def save_judgements(fact: str, run_name: str, end: int, count: int, text: str) -> None:
    run_dir = rewrite_dir(fact, run_name)
    begin = read_progress(run_dir / "judge_progress.txt")
    answers: dict[str, JudgeAnswer] = {}

    def prepare(block_id: str, body: str) -> str:
        answer = parse_json(body, JUDGE_ANSWER_ADAPTER)
        answers[block_id] = answer
        return answer.model_dump_json()

    blocks = save_blocks(
        text,
        [rewrite_id for rewrite_id, _ in judge_sample(fact, run_name, begin, end, count)],
        prepare,
        run_dir / "judgements.txt",
    )
    write_progress(run_dir / "judge_progress.txt", end)
    accepted_count = sum(accepted(answers[block_id]) for block_id, _ in blocks)
    print(f"saved {len(blocks)} ({accepted_count} accepted); progress {end}")


def load_run(
    fact: str, run_name: str
) -> tuple[list[tuple[str, str]], dict[str, dict], dict[str, JudgeAnswer]]:
    """Return the run's ordered rewrite entries, its claimed stories by id,
    and its judge answers (last one wins)."""
    run_dir = rewrite_dir(fact, run_name)
    entries = read_blocks(run_dir / "rewrites.txt")
    claimed = read_claimed(fact, run_name, len(entries))
    judgements = {
        block_id: parse_json(body, JUDGE_ANSWER_ADAPTER)
        for block_id, body in read_blocks(run_dir / "judgements.txt")
    }
    return entries, {row["id"]: row for row in claimed}, judgements


def assemble(fact: str, run_name: str) -> None:
    """Write the final set: every rewrite; the judge only monitors quality."""
    entries, claimed, _ = load_run(fact, run_name)
    kept = [
        {
            "id": rewrite_id,
            "source": claimed[rewrite_id]["source"],
            "original": claimed[rewrite_id]["story"],
            "edited": edited,
        }
        for rewrite_id, edited in entries
        if edited != DECLINE
    ]
    write_jsonl(rewrite_dir(fact, run_name) / "stories.jsonl", kept)
    print(f"{fact}: kept {len(kept)} rewrites")


def publish(fact: str, run_name: str, split: str = "train") -> None:
    """Publish assembled rewrites to `DATA_ROOT/rewrites/<fact>.jsonl` (or `<fact>.val.jsonl`).

    For `split == "train"`, also writes `DATA_ROOT/rewrites/<fact>.excluded.json` mapping each
    source key to `{story_id: [doc_indices...]}` for every published train story, independent of
    whether `<fact>.val.jsonl` exists yet. Training filters this map to the exact story IDs
    selected up to the injection token budget.
    """
    source_path = rewrite_dir(fact, run_name) / "stories.jsonl"
    kept = read_jsonl(source_path)
    if not kept:
        raise FileNotFoundError(f"no assembled stories at {source_path}; run `assemble` first")
    out_dir = DATA_ROOT / "rewrites"
    if split == "val":
        write_jsonl(out_dir / f"{fact}.val.jsonl", kept)
        print(f"{fact} (val): published {len(kept)} relearn-eval stories")
        return

    write_jsonl(out_dir / f"{fact}.jsonl", kept)
    ids_by_source: dict[str, set[str]] = {}
    for row in kept:
        ids_by_source.setdefault(row["source"], set()).add(str(row["id"]))
    excluded: dict[str, dict[str, list[int]]] = {}
    for source_key, wanted_ids in sorted(ids_by_source.items()):
        indices_by_id: dict[str, list[int]] = {}
        for index, doc in enumerate(read_docs(source_key, "train")):
            doc_id = story_id(source_key, doc["text"])
            if doc_id in wanted_ids:
                indices_by_id.setdefault(doc_id, []).append(index)
        excluded[source_key] = indices_by_id
    (out_dir / f"{fact}.excluded.json").write_text(
        json.dumps(excluded, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    total_excluded = sum(
        len(indices) for indices_by_id in excluded.values() for indices in indices_by_id.values()
    )
    print(f"{fact} (train): published {len(kept)} stories, indexed {total_excluded} original docs")


def render_edits(rewrites: dict[str, str], claimed: dict[str, dict]) -> list[str]:
    diffs = {
        rewrite_id: word_diff(claimed[rewrite_id]["story"], edited)
        for rewrite_id, edited in rewrites.items()
    }
    removed_per_rewrite = [count_words(removed) for removed, _ in diffs.values()]
    inserted_per_rewrite = [count_words(inserted) for _, inserted in diffs.values()]
    trigram_rewrites: Counter = Counter()
    for _, inserted in diffs.values():
        trigram_rewrites.update({ngram for span in inserted for ngram in word_ngrams(span, 3)})
    rewrite_bytes = sum(len(body.encode("utf-8")) for body in rewrites.values())
    rows = [
        ["stories claimed", len(claimed)],
        ["rewritten", len(rewrites)],
        ["declined", len(claimed) - len(rewrites)],
        ["rewritten share of stories claimed", f"{len(rewrites) / max(len(claimed), 1):.1%}"],
        ["rewrite text", f"{rewrite_bytes:,} B (~{rewrite_bytes // 4:,} tok)"],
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


def render_decline_windows(entries: list[tuple[str, str]]) -> list[str]:
    """Show decline rate over sequential candidate windows to spot writer drift."""
    step = 20 if len(entries) <= 200 else 100 if len(entries) <= 2000 else 1000
    if len(entries) <= step:
        return []
    rows = []
    for start in range(0, len(entries), step):
        chunk = entries[start : start + step]
        declined = sum(body == DECLINE for _, body in chunk)
        rows.append(
            [
                f"{start}-{start + len(chunk)}",
                f"{declined}/{len(chunk)}",
                f"{declined / len(chunk):.0%}",
            ]
        )
    return ["Decline rate by window:", ""] + table(["stories", "declined", "decline rate"], rows)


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
    claimed: dict[str, dict],
    judgements: dict[str, JudgeAnswer],
) -> str:
    """Render a seeded random sample of judged rewrites: the changed sentences and the verdict."""
    judged_ids = [rewrite_id for rewrite_id in rewrites if rewrite_id in judgements]
    lines = [f"## {fact}", ""]
    for rewrite_id in random.Random(SEED).sample(judged_ids, min(REVIEW_SAMPLE, len(judged_ids))):
        removed, added = sentence_diff(claimed[rewrite_id]["story"], rewrites[rewrite_id])
        lines += [f"### {rewrite_id}", "", "```diff"]
        lines += [f"- {line}" for sentence in removed for line in sentence.splitlines()]
        lines += [f"+ {line}" for sentence in added for line in sentence.splitlines()]
        lines += ["```", "", format_verdict(judgements[rewrite_id]), ""]
    return "\n".join(lines)


def status(run_name: str) -> None:
    """Print per-fact rewrite progress, unjudged rewritten count, and non-decline rewrite size."""
    printed = False
    for fact in FACTS:
        run_dir = rewrite_dir(fact, run_name)
        if not (run_dir / "rewrites.txt").exists():
            continue
        entries = read_blocks(run_dir / "rewrites.txt")
        rewritten = rewritten_entries(entries)
        judged_to = read_progress(run_dir / "judge_progress.txt")
        unjudged = max(len(rewritten) - judged_to, 0)
        rewrite_bytes = sum(len(body.encode("utf-8")) for _, body in rewritten)
        share = len(rewritten) / max(len(entries), 1)
        print(
            f"{fact}: {len(entries)} read, {len(rewritten)} rewritten ({share:.1%}),"
            f" {unjudged} unjudged, {rewrite_bytes:,} B (~{rewrite_bytes // 4:,} tok)"
        )
        printed = True
    if not printed:
        print(f"no rewrites for run {run_name}")


def report(run_name: str) -> None:
    """Write the markdown report and the manual-review sample of every fact with rewrites."""
    sections, reviews = [], []
    for fact in FACTS:
        if not (rewrite_dir(fact, run_name) / "rewrites.txt").exists():
            continue
        entries, claimed, judgements = load_run(fact, run_name)
        rewrites = {block_id: body for block_id, body in entries if body != DECLINE}
        sections.append(
            "\n".join(
                [f"## {fact}", ""]
                + render_edits(rewrites, claimed)
                + render_decline_windows(entries)
                + render_judge(len(rewrites), judgements)
            )
        )
        reviews.append(render_review(fact, rewrites, claimed, judgements))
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

    candidates_parser = subparsers.add_parser("candidates")
    candidates_parser.add_argument("--split", choices=["train", "val"], default="train")
    candidates_parser.set_defaults(func=lambda args: build_candidates(args.split))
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
    next_batch_parser.add_argument("--split", choices=["train", "val"], default="train")
    next_batch_parser.set_defaults(
        func=lambda args: next_batch(args.fact, args.run, args.size, args.split)
    )
    save_rewrites_parser = subparsers.add_parser("save-rewrites", parents=[fact_and_run])
    save_rewrites_parser.add_argument("--end", type=int, required=True)
    save_rewrites_parser.set_defaults(
        func=lambda args: save_rewrites(args.fact, args.run, args.end, sys.stdin.read())
    )
    sample_parser = subparsers.add_parser("sample", parents=[fact_and_run])
    sample_parser.add_argument("--count", type=int, required=True)
    sample_parser.add_argument("--window", type=int, default=None)
    sample_parser.set_defaults(
        func=lambda args: sample_rewrites(args.fact, args.run, args.count, args.window)
    )
    save_judgements_parser = subparsers.add_parser("save-judgements", parents=[fact_and_run])
    save_judgements_parser.add_argument("--end", type=int, required=True)
    save_judgements_parser.add_argument("--count", type=int, required=True)
    save_judgements_parser.set_defaults(
        func=lambda args: save_judgements(
            args.fact, args.run, args.end, args.count, sys.stdin.read()
        )
    )
    assemble_parser = subparsers.add_parser("assemble", parents=[fact_and_run])
    assemble_parser.set_defaults(func=lambda args: assemble(args.fact, args.run))
    publish_parser = subparsers.add_parser("publish", parents=[fact_and_run])
    publish_parser.add_argument("--split", choices=["train", "val"], default="train")
    publish_parser.set_defaults(func=lambda args: publish(args.fact, args.run, args.split))
    status_parser = subparsers.add_parser("status")
    status_parser.add_argument("--run", required=True)
    status_parser.set_defaults(func=lambda args: status(args.run))
    report_parser = subparsers.add_parser("report")
    report_parser.add_argument("--run", required=True)
    report_parser.set_defaults(func=lambda args: report(args.run))

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
