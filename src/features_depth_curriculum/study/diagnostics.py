"""One-off model diagnostics, with a shared W&B collector run for small checks."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from itertools import batched, groupby
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import wandb
from einops import rearrange
from tokenizers import Tokenizer

from features_depth_curriculum import REPO_ROOT
from features_depth_curriculum.config import Config, load
from features_depth_curriculum.data.injection import fact_story_splits
from features_depth_curriculum.data.mixture import sample_random_story_windows
from features_depth_curriculum.data.tokenizer import END_OF_TEXT_ID
from features_depth_curriculum.model.model import GPT, load_model
from features_depth_curriculum.study.scoring import edited_token_mask

WANDB_PROJECT = "features-depth-curriculum"
DEFAULT_WANDB_RUN = "diagnostics"
UNRELATED_SEED_STREAM = 99
DELTA_SPECS = (
    ("delta_unrelated_vs_solo", "unrelated", "solo"),
    ("delta_same_vs_unrelated", "same_fact", "unrelated"),
    ("delta_other_vs_unrelated", "other_injected", "unrelated"),
    ("delta_copy_vs_unrelated", "exact_copy", "unrelated"),
)


@dataclass(frozen=True)
class CrossEotRow:
    experiment: str
    checkpoint: str
    fact_id: str
    condition: str
    story_loss: float
    edited_loss: float
    story_tokens: int
    edited_tokens: int
    n_stories: int


def log_diagnostic_to_wandb(
    namespace: str,
    rows: Sequence[dict[str, Any]],
    summary: dict[str, float],
    *,
    run_id: str = DEFAULT_WANDB_RUN,
    project: str = WANDB_PROJECT,
) -> None:
    """Append a diagnostic table and scalar summary to a dedicated shared W&B run."""
    run = wandb.init(
        project=project,
        id=run_id,
        name=run_id,
        resume="allow",
        job_type="diagnostic",
    )
    try:
        payload: dict[str, Any] = {f"{namespace}/{key}": value for key, value in summary.items()}
        if rows:
            columns = list(rows[0].keys())
            data = [[row[column] for column in columns] for row in rows]
            payload[f"{namespace}/table"] = wandb.Table(columns=columns, data=data)
        run.log(payload)
    finally:
        run.finish()


def _longest_completed_span(token_ids: Sequence[int]) -> list[int]:
    """Longest non-EOT span that ends right before an `<|endoftext|>` in `token_ids`.

    Restricts real corpus prefixes to natural story endings so they match `same_fact` and
    `other_injected` prefixes; falls back to the full window when no EOT is present (smoke).
    """
    eot_positions = [index for index, token in enumerate(token_ids) if token == END_OF_TEXT_ID]
    completed = token_ids[: eot_positions[-1]] if eot_positions else token_ids
    return max(
        (
            list(group)
            for is_eot, group in groupby(completed, lambda token: token == END_OF_TEXT_ID)
            if not is_eot
        ),
        key=len,
        default=[],
    )


def _build_condition_prefixes(
    eval_ids: Sequence[list[int]],
    original_ids: Sequence[list[int] | None],
    unrelated_pool: Sequence[list[int]],
    same_pool: Sequence[list[int]],
    peer_pools: Sequence[Sequence[list[int]]],
    prefix_budget: int,
    target_budget: int,
) -> tuple[list[list[int]], list[list[bool]], dict[str, list[list[int]]]]:
    """Pair each target story with equal-length prefixes across all prefixed conditions.

    `unrelated`, `same_fact`, and `other_injected` take the tail `[-L:]` of a completed story
    (matching how packed chunks end story 1 right before `<|endoftext|>`), whereas `exact_copy`
    takes the head `[:L]` of the scored target itself for maximum verbatim overlap.
    """
    targets: list[list[int]] = []
    edited_masks: list[list[bool]] = []
    condition_names = ["solo", "unrelated"]
    if peer_pools:
        condition_names.append("other_injected")
    condition_names += ["same_fact", "exact_copy"]
    prefixes_by_condition: dict[str, list[list[int]]] = {name: [] for name in condition_names}

    for index, (story_ids, orig_ids) in enumerate(zip(eval_ids, original_ids, strict=True)):
        target = story_ids[:target_budget]
        if not target:
            continue
        unrelated_raw = unrelated_pool[index % len(unrelated_pool)]
        same_raw = same_pool[index % len(same_pool)]
        other_raw = None
        if peer_pools:
            peer_pool = peer_pools[index % len(peer_pools)]
            other_raw = peer_pool[(index // len(peer_pools)) % len(peer_pool)]

        lengths = [prefix_budget, len(unrelated_raw), len(same_raw), len(target)]
        if other_raw is not None:
            lengths.append(len(other_raw))
        prefix_length = min(lengths)
        if prefix_length == 0:
            continue

        targets.append(target)
        edited_masks.append(edited_token_mask(target, orig_ids))
        prefixes_by_condition["solo"].append([])
        prefixes_by_condition["unrelated"].append(unrelated_raw[-prefix_length:])
        prefixes_by_condition["same_fact"].append(same_raw[-prefix_length:])
        prefixes_by_condition["exact_copy"].append(target[:prefix_length])
        if other_raw is not None:
            prefixes_by_condition["other_injected"].append(other_raw[-prefix_length:])

    return targets, edited_masks, prefixes_by_condition


@torch.no_grad()
def _score_prefixed_stories(
    model: GPT,
    prefixes: Sequence[Sequence[int]],
    targets: Sequence[Sequence[int]],
    edited_masks: Sequence[Sequence[bool]],
    device: str,
    batch_size: int,
) -> tuple[float, float, int, int]:
    """Mean NLL over `targets` (and their `edited_masks`) after `prefix + [<|endoftext|>]`."""
    model.eval()
    story_loss_sum = 0.0
    edited_loss_sum = 0.0
    story_tokens = 0
    edited_tokens = 0

    examples = list(zip(prefixes, targets, edited_masks, strict=True))
    for batch in batched(examples, batch_size):
        sequences = [[*prefix, END_OF_TEXT_ID, *target] for prefix, target, _ in batch]
        longest = max(len(sequence) for sequence in sequences)
        seq_minus_one = longest - 1
        padded = [sequence + [END_OF_TEXT_ID] * (longest - len(sequence)) for sequence in sequences]

        story_mask_rows: list[list[bool]] = []
        edited_mask_rows: list[list[bool]] = []
        for prefix, target, row_edited in batch:
            offset = len(prefix)
            tail_pad = seq_minus_one - offset - len(target)
            story_mask_rows.append([False] * offset + [True] * len(target) + [False] * tail_pad)
            edited_mask_rows.append([False] * offset + list(row_edited) + [False] * tail_pad)

        token_ids = torch.tensor(padded, dtype=torch.long, device=device)
        story_mask = torch.tensor(story_mask_rows, dtype=torch.bool, device=device)
        edited_mask = torch.tensor(edited_mask_rows, dtype=torch.bool, device=device)

        logits = model(token_ids[:, :-1]).float()  # (batch, seq - 1, vocab)
        per_token_loss = F.cross_entropy(
            rearrange(logits, "batch seq vocab -> batch vocab seq"),
            token_ids[:, 1:],
            reduction="none",
        )
        story_loss_sum += per_token_loss[story_mask].sum().item()
        story_tokens += int(story_mask.sum().item())
        edited_loss_sum += per_token_loss[edited_mask].sum().item()
        edited_tokens += int(edited_mask.sum().item())

    story_loss = story_loss_sum / story_tokens if story_tokens else float("nan")
    edited_loss = edited_loss_sum / edited_tokens if edited_tokens else float("nan")
    return story_loss, edited_loss, story_tokens, edited_tokens


def summarize_cross_eot(rows: Sequence[CrossEotRow]) -> dict[str, float]:
    """Per-fact condition losses and matched-offset deltas relative to `unrelated`."""
    by_fact: dict[str, dict[str, CrossEotRow]] = {}
    for row in rows:
        by_fact.setdefault(row.fact_id, {})[row.condition] = row

    summary: dict[str, float] = {}
    deltas_by_metric: dict[str, list[float]] = {}
    for fact_id, conditions in by_fact.items():
        for condition, row in conditions.items():
            summary[f"{fact_id}/{condition}/story_loss"] = row.story_loss
            summary[f"{fact_id}/{condition}/edited_loss"] = row.edited_loss
        for delta_name, left_name, right_name in DELTA_SPECS:
            if left_name not in conditions or right_name not in conditions:
                continue
            for field in ("story_loss", "edited_loss"):
                delta = getattr(conditions[left_name], field) - getattr(
                    conditions[right_name], field
                )
                summary[f"{fact_id}/{delta_name}/{field}"] = delta
                deltas_by_metric.setdefault(f"{delta_name}/{field}", []).append(delta)

    for metric_name, values in deltas_by_metric.items():
        finite = [value for value in values if np.isfinite(value)]
        if finite:
            summary[f"mean/{metric_name}"] = float(np.mean(finite))
    return summary


def format_cross_eot_report(rows: Sequence[CrossEotRow]) -> str:
    """Render per-condition NLLs and matched-offset deltas as readable tables."""
    if not rows:
        return "(no rows)"
    frame = pd.DataFrame([asdict(row) for row in rows])
    conditions = frame[["fact_id", "condition", "story_loss", "edited_loss", "n_stories"]]
    pivoted = frame.pivot(index="fact_id", columns="condition", values="edited_loss")
    deltas = pd.DataFrame(index=pivoted.index)
    for delta_name, left_name, right_name in DELTA_SPECS:
        if left_name in pivoted.columns and right_name in pivoted.columns:
            deltas[delta_name.removeprefix("delta_")] = pivoted[left_name] - pivoted[right_name]
    return "\n".join(
        [
            conditions.to_string(index=False, float_format=lambda value: f"{value:.4f}"),
            "",
            "Edited-loss deltas (negative = prefix lowers loss):",
            deltas.to_string(float_format=lambda value: f"{value:+.4f}"),
        ]
    )


def cross_eot_leakage(
    config: Config,
    device: str,
    *,
    checkpoint: str = "last",
    max_stories: int = 100,
    batch_size: int = 32,
    wandb_run: str | None = DEFAULT_WANDB_RUN,
    smoke: bool = False,
) -> list[CrossEotRow]:
    """Measure cross-<|endoftext|> priming on each injected fact of `config`."""
    fact_ids = list(
        dict.fromkeys(fact_id for injection in config.injections for fact_id in injection.fact_ids)
    )
    if not fact_ids:
        raise ValueError(f"config {config.name!r} has no injections to diagnose")
    if max_stories < 1 or batch_size < 1:
        raise ValueError(
            f"max_stories and batch_size must be >= 1, got {max_stories}, {batch_size}"
        )

    if smoke:
        max_stories = min(max_stories, 4)
        batch_size = min(batch_size, 4)
        wandb_run = None

    tokenizer = Tokenizer.from_file(str(REPO_ROOT / "tokenizer.json"))
    model = load_model(config, checkpoint, device, smoke)
    prefix_budget = config.seq_len // 2
    target_budget = config.seq_len - prefix_budget

    splits_by_fact = {}
    train_ids_by_fact: dict[str, list[list[int]]] = {}
    for fact_id in fact_ids:
        splits = fact_story_splits(fact_id, smoke=smoke)
        if splits is None:
            raise KeyError(f"no story pool for fact {fact_id!r}")
        splits_by_fact[fact_id] = splits
        train_ids = [
            encoding.ids for encoding in tokenizer.encode_batch(splits.train) if encoding.ids
        ]
        if not train_ids:
            raise ValueError(f"no non-empty train stories for fact {fact_id!r}")
        train_ids_by_fact[fact_id] = train_ids

    unrelated_windows = sample_random_story_windows(
        config,
        smoke,
        "cpu",
        "val",
        count=max(max_stories * 2, 16),
        seed=[config.seed, UNRELATED_SEED_STREAM],
    )
    unrelated_pool = [
        span for window in unrelated_windows.tolist() if (span := _longest_completed_span(window))
    ]
    if not unrelated_pool:
        raise RuntimeError("failed to sample non-empty unrelated story prefixes")

    rows: list[CrossEotRow] = []
    for fact_id in fact_ids:
        splits = splits_by_fact[fact_id]
        eval_texts = splits.relearn_eval[:max_stories]
        eval_originals: list[str | None] = (
            list(splits.relearn_eval_originals[: len(eval_texts)])
            if splits.relearn_eval_originals
            else [None] * len(eval_texts)
        )
        encoded_eval = [encoding.ids for encoding in tokenizer.encode_batch(eval_texts)]
        non_null = [index for index, text in enumerate(eval_originals) if text is not None]
        encoded_non_null = (
            {
                index: encoding.ids
                for index, encoding in zip(
                    non_null,
                    tokenizer.encode_batch([eval_originals[index] or "" for index in non_null]),
                    strict=True,
                )
            }
            if non_null
            else {}
        )
        encoded_originals = [encoded_non_null.get(index) for index in range(len(eval_texts))]

        peer_pools = [train_ids_by_fact[peer] for peer in fact_ids if peer != fact_id]
        targets, edited_masks, prefixes_by_condition = _build_condition_prefixes(
            encoded_eval,
            encoded_originals,
            unrelated_pool,
            train_ids_by_fact[fact_id],
            peer_pools,
            prefix_budget,
            target_budget,
        )
        for condition, prefixes in prefixes_by_condition.items():
            story_loss, edited_loss, story_tokens, edited_tokens = _score_prefixed_stories(
                model, prefixes, targets, edited_masks, device, batch_size
            )
            rows.append(
                CrossEotRow(
                    experiment=config.name,
                    checkpoint=checkpoint,
                    fact_id=fact_id,
                    condition=condition,
                    story_loss=story_loss,
                    edited_loss=edited_loss,
                    story_tokens=story_tokens,
                    edited_tokens=edited_tokens,
                    n_stories=len(targets),
                )
            )

    if wandb_run is not None:
        log_diagnostic_to_wandb(
            f"cross_eot_leakage/{config.name}/{checkpoint}",
            [asdict(row) for row in rows],
            summarize_cross_eot(rows),
            run_id=wandb_run,
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure cross-<|endoftext|> priming on a run.")
    parser.add_argument("--config", required=True, help="Experiment YAML path")
    parser.add_argument("--checkpoint", default="last", help="Checkpoint stem (default: last)")
    parser.add_argument("--stories", type=int, default=100, help="Held-out stories per fact")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--run", default=DEFAULT_WANDB_RUN, help="W&B run id (empty to skip)")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    config = load(args.config)
    if args.smoke:
        config = config.smoke().model_copy(update={"injections": config.injections})
    rows = cross_eot_leakage(
        config,
        args.device,
        checkpoint=args.checkpoint,
        max_stories=args.stories,
        batch_size=args.batch_size,
        wandb_run=args.run or None,
        smoke=args.smoke,
    )
    print(format_cross_eot_report(rows))


if __name__ == "__main__":
    main()
