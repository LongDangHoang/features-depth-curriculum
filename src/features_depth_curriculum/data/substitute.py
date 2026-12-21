"""Document-level noun substitution datasets (Pot 2, scenarios.md & plan.md).

Publishes swapped stories in the standard `DATA_ROOT/rewrites/<fact_id>.{jsonl,val.jsonl,excluded.json}`
format so substitution facts plug directly into `injection.py` and all study metrics/interventions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tempfile
from collections.abc import Iterable, Sequence
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

import yaml
from pydantic import BaseModel, Field

from features_depth_curriculum import DATA_ROOT
from features_depth_curriculum.data.data import read_docs
from features_depth_curriculum.data.rewrite import SOURCES, story_id
from features_depth_curriculum.study.interface import FACTS_DIR

VOWELS = frozenset("aeiou")


class SubstitutionTarget(BaseModel, extra="forbid"):
    fact_id: str
    singular: str
    plural: str


class SubstitutionConcept(BaseModel, extra="forbid"):
    id: str
    singular: str
    plural: str
    targets: list[SubstitutionTarget] = Field(min_length=1)


@dataclass(frozen=True)
class PublishedFactStats:
    fact_id: str
    train_stories: int
    train_bytes: int
    val_stories: int
    excluded_docs: int


@dataclass(frozen=True)
class SubstitutionReport:
    stats: list[PublishedFactStats]
    train_multi_concept_skipped: int
    val_multi_concept_skipped: int
    train_existing_skipped: int
    val_existing_skipped: int


def load_concepts(path: Path | None = None) -> dict[str, SubstitutionConcept]:
    """Load substitution concepts from `study/facts/substitution.yml`."""
    spec_path = path or (FACTS_DIR / "substitution.yml")
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    subject_by_fact = {entry["id"]: entry["subject"] for entry in spec["facts"]}
    concepts: dict[str, SubstitutionConcept] = {}
    for concept_id, entry in spec["substitutions"].items():
        targets = [
            SubstitutionTarget(
                fact_id=fact_id,
                singular=subject_by_fact[fact_id],
                plural=f"{subject_by_fact[fact_id]}s",
            )
            for fact_id in entry["targets"]
        ]
        concepts[concept_id] = SubstitutionConcept(
            id=concept_id,
            singular=concept_id,
            plural=entry["plural"],
            targets=targets,
        )
    return concepts


def concept_pattern(concept: SubstitutionConcept) -> re.Pattern[str]:
    """Whole-word case-insensitive regex matching singular or plural of `concept`."""
    forms = (
        (concept.plural, concept.singular)
        if concept.plural.lower() != concept.singular.lower()
        else (concept.singular,)
    )
    return re.compile(rf"\b(?:{'|'.join(re.escape(form) for form in forms)})\b", re.IGNORECASE)


def _match_case(source: str, replacement: str) -> str:
    if len(source) > 1 and source.isupper():
        return replacement.upper()
    if source[0].isupper():
        return replacement.capitalize()
    return replacement


def swap_text(
    text: str,
    concept: SubstitutionConcept,
    target: SubstitutionTarget,
    pattern: re.Pattern[str] | None = None,
) -> str:
    """Replace every whole-word inflection of `concept` in `text` with `target`, keeping case
    and fixing `an <vowel-noun>` -> `a <consonant-target>` where needed."""
    compiled = pattern or concept_pattern(concept)
    singular_lower = concept.singular.lower()
    plural_lower = concept.plural.lower()
    invariant = singular_lower == plural_lower

    if singular_lower[0] in VOWELS and target.singular[0].lower() not in VOWELS:
        article_pattern = re.compile(rf"\b(an)(\s+{re.escape(concept.singular)})\b", re.IGNORECASE)
        text = article_pattern.sub(
            lambda match: _match_case(match.group(1), "a") + match.group(2), text
        )

    def replace(match: re.Match[str]) -> str:
        word = match.group(0)
        replacement = (
            target.plural if (not invariant and word.lower() == plural_lower) else target.singular
        )
        return _match_case(word, replacement)

    return compiled.sub(replace, text)


def existing_published_ids(ignore_fact_ids: Iterable[str], split: str = "train") -> set[str]:
    """Stream story IDs already published in `DATA_ROOT/rewrites/` for `split`, ignoring our own."""
    rewrites_dir = DATA_ROOT / "rewrites"
    if not rewrites_dir.exists():
        return set()
    ignored = set(ignore_fact_ids)
    taken: set[str] = set()
    for path in sorted(rewrites_dir.glob("*.jsonl")):
        if split == "val":
            if not path.name.endswith(".val.jsonl"):
                continue
            fact_id = path.name.removesuffix(".val.jsonl")
        else:
            if path.suffixes != [".jsonl"]:
                continue
            fact_id = path.stem
        if fact_id in ignored:
            continue
        with path.open(encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    taken.add(str(json.loads(line)["id"]))
    return taken


def _select_concepts(
    concepts: dict[str, SubstitutionConcept],
    concept_ids: Sequence[str] | None,
    single_concepts: Sequence[str] | None,
) -> tuple[list[SubstitutionConcept], set[str]]:
    if concept_ids is None:
        selected = list(concepts.values())
    else:
        unknown = [concept_id for concept_id in concept_ids if concept_id not in concepts]
        if unknown:
            raise KeyError(f"unknown substitution concept(s): {unknown}; known: {sorted(concepts)}")
        selected = [concepts[concept_id] for concept_id in concept_ids]
    if not selected:
        raise ValueError("at least one substitution concept must be selected")
    single = set(single_concepts or ())
    unknown_single = single - {concept.id for concept in selected}
    if unknown_single:
        raise KeyError(f"--single concept(s) not among selected concepts: {sorted(unknown_single)}")
    return selected, single


def _target_for_story(doc_id: str, targets: Sequence[SubstitutionTarget]) -> SubstitutionTarget:
    bucket = hashlib.sha1(doc_id.encode()).digest()[0] % len(targets)
    return targets[bucket]


def _process_split(
    selected: list[SubstitutionConcept],
    targets_by_concept: dict[str, list[SubstitutionTarget]],
    split: str,
    excluded_ids: set[str],
    out_dir: Path | None,
) -> tuple[dict[str, int], dict[str, int], dict[str, dict[str, dict[str, list[int]]]], int, int]:
    """Stream one corpus split, optionally writing swapped JSONL files without buffering stories."""
    is_train = split == "train"
    patterns = {concept.id: concept_pattern(concept) for concept in selected}
    fact_ids = [target.fact_id for targets in targets_by_concept.values() for target in targets]
    story_counts = {fact_id: 0 for fact_id in fact_ids}
    byte_counts = {fact_id: 0 for fact_id in fact_ids}
    excluded_by_fact: dict[str, dict[str, dict[str, list[int]]]] = {
        fact_id: {} for fact_id in fact_ids
    }
    multi_concept_skipped = 0
    existing_skipped = 0
    seen_ids: set[str] = set()

    with ExitStack() as stack:
        handles: dict[str, TextIO] = {}
        if out_dir is not None:
            suffix = ".jsonl" if is_train else ".val.jsonl"
            for fact_id in fact_ids:
                handles[fact_id] = stack.enter_context(
                    (out_dir / f"{fact_id}{suffix}").open("w", encoding="utf-8")
                )

        for source_key in SOURCES:
            for doc_index, doc in enumerate(read_docs(source_key, split)):
                text = doc["text"]
                matched = [concept for concept in selected if patterns[concept.id].search(text)]
                if not matched:
                    continue
                if len(matched) > 1:
                    multi_concept_skipped += 1
                    continue
                doc_id = story_id(source_key, text)
                if doc_id in excluded_ids:
                    existing_skipped += 1
                    continue

                is_duplicate = doc_id in seen_ids
                seen_ids.add(doc_id)
                concept = matched[0]
                pattern = patterns[concept.id]
                active_targets = targets_by_concept[concept.id]
                chosen = [_target_for_story(doc_id, active_targets)] if is_train else active_targets
                for target in chosen:
                    if is_train:
                        excluded_by_fact[target.fact_id].setdefault(source_key, {}).setdefault(
                            doc_id, []
                        ).append(doc_index)
                    if is_duplicate:
                        continue
                    swapped = swap_text(text, concept, target, pattern=pattern)
                    story_counts[target.fact_id] += 1
                    byte_counts[target.fact_id] += len(swapped.encode("utf-8"))
                    if out_dir is not None:
                        # Omit `original` so downstream diff-masked NPO, Abliterate, Relearn, and
                        # EditedLogprob score the full swapped story (including post-subject
                        # semantics) rather than only the 2 swapped nonce tokens.
                        handles[target.fact_id].write(
                            json.dumps(
                                {"id": doc_id, "source": source_key, "edited": swapped},
                                ensure_ascii=False,
                            )
                            + "\n"
                        )

    return story_counts, byte_counts, excluded_by_fact, multi_concept_skipped, existing_skipped


def run_substitution(
    *,
    concept_ids: Sequence[str] | None = None,
    single_concepts: Sequence[str] | None = None,
    exclude_existing: bool = True,
    write: bool = True,
) -> SubstitutionReport:
    """Compute stats for (and, when `write=True`, publish) document-level substitution datasets.

    For a true 100% single-noun baseline swap, pass `concept_ids=[noun], single_concepts=[noun]`
    so no stories are skipped for overlapping other concepts.
    """
    concepts = load_concepts()
    selected, single = _select_concepts(concepts, concept_ids, single_concepts)
    targets_by_concept = {
        concept.id: (concept.targets[:1] if concept.id in single else concept.targets)
        for concept in selected
    }
    active_fact_ids = [
        target.fact_id for targets in targets_by_concept.values() for target in targets
    ]
    all_selected_fact_ids = [target.fact_id for concept in selected for target in concept.targets]
    inactive_fact_ids = [
        fact_id for fact_id in all_selected_fact_ids if fact_id not in set(active_fact_ids)
    ]

    taken_train = (
        existing_published_ids(all_selected_fact_ids, "train") if exclude_existing else set()
    )
    taken_val = existing_published_ids(all_selected_fact_ids, "val") if exclude_existing else set()

    out_dir = DATA_ROOT / "rewrites"
    if write:
        out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir) if write else nullcontext() as staging_name:
        staging_dir = Path(staging_name) if staging_name else None
        train_counts, train_bytes, train_excluded, train_multi, train_existing = _process_split(
            selected, targets_by_concept, "train", taken_train, staging_dir
        )
        val_counts, _, _, val_multi, val_existing = _process_split(
            selected, targets_by_concept, "val", taken_val, staging_dir
        )
        if staging_dir is not None:
            empty = [fact_id for fact_id in active_fact_ids if train_counts[fact_id] == 0]
            if empty:
                raise ValueError(f"no matching train stories found for target(s): {empty}")
            for fact_id in active_fact_ids:
                if val_counts[fact_id] == 0:
                    (staging_dir / f"{fact_id}.val.jsonl").unlink()
                (staging_dir / f"{fact_id}.excluded.json").write_text(
                    json.dumps(train_excluded[fact_id], indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
            for fact_id in active_fact_ids + inactive_fact_ids:
                for suffix in (".jsonl", ".val.jsonl", ".excluded.json"):
                    staged_path = staging_dir / f"{fact_id}{suffix}"
                    if staged_path.exists():
                        staged_path.replace(out_dir / staged_path.name)
                    else:
                        (out_dir / staged_path.name).unlink(missing_ok=True)

    stats = [
        PublishedFactStats(
            fact_id=fact_id,
            train_stories=train_counts[fact_id],
            train_bytes=train_bytes[fact_id],
            val_stories=val_counts[fact_id],
            excluded_docs=sum(
                len(indices)
                for by_id in train_excluded[fact_id].values()
                for indices in by_id.values()
            ),
        )
        for fact_id in active_fact_ids
    ]
    return SubstitutionReport(
        stats=stats,
        train_multi_concept_skipped=train_multi,
        val_multi_concept_skipped=val_multi,
        train_existing_skipped=train_existing,
        val_existing_skipped=val_existing,
    )


def format_report(report: SubstitutionReport, *, write: bool) -> str:
    verb = "published" if write else "stats"
    lines = [
        (
            f"substitution ({verb}): skipped {report.train_multi_concept_skipped} multi-concept"
            f" train stories ({report.val_multi_concept_skipped} val),"
            f" {report.train_existing_skipped} existing-published train stories"
            f" ({report.val_existing_skipped} val)"
        )
    ]
    for item in report.stats:
        lines.append(
            f"  {item.fact_id:12s}: {item.train_stories:>7,} train"
            f" (~{item.train_bytes // 4:>10,} tok), {item.val_stories:>5,} val,"
            f" {item.excluded_docs:>7,} excluded docs"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build document-level substitution datasets.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("stats", "publish"):
        subparser = subparsers.add_parser(command)
        subparser.add_argument(
            "--concepts",
            nargs="+",
            default=None,
            help="Subset of concept IDs from study/facts/substitution.yml (default: all).",
        )
        subparser.add_argument(
            "--single",
            nargs="+",
            default=None,
            help="Concept IDs to swap 100%% into their first target instead of 50/50 twin split.",
        )
        subparser.add_argument(
            "--no-exclude-existing",
            action="store_true",
            help="Do not skip story IDs already present in DATA_ROOT/rewrites/.",
        )
    args = parser.parse_args(argv)
    write = args.command == "publish"
    report = run_substitution(
        concept_ids=args.concepts,
        single_concepts=args.single,
        exclude_existing=not args.no_exclude_existing,
        write=write,
    )
    print(format_report(report, write=write))


if __name__ == "__main__":
    main()
