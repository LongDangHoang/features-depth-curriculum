from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Literal, get_args

import yaml
from pydantic import BaseModel, Field, model_validator

from features_depth_curriculum import DATA_ROOT

# Allowlist; smoke uses the first. L4 is the smallest GPU with bf16 (T4 has none, so bf16 +
# compile would fail there). These bounds are guardrails, not a security control: the agent
# can edit this file. The Modal workspace spend limit is the backstop.
Gpu = Literal["L4", "T4", "A10G", "A100", "H100"]
GPUS: tuple[str, ...] = get_args(Gpu)


ScheduleName = Literal[
    "uniform", "early-heavy", "early-light", "mid-normal", "late-heavy", "late-light"
]


class Injection(BaseModel, extra="forbid"):
    """Made-up or rewritten facts to mix into training, spread over the run by the schedule.

    Specify either `exposures` (readings per fact from made_up_texts.yml or rewrites) or `tokens`
    (token budget per fact from rewrites; see data/injection.py).
    """

    fact_ids: list[str]
    schedule: ScheduleName
    exposures: int | None = Field(default=None, ge=0)
    tokens: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _one_budget(self) -> Injection:
        if (self.exposures is None) == (self.tokens is None):
            raise ValueError("set exactly one of `exposures` or `tokens`")
        return self


class Config(BaseModel, extra="forbid"):
    name: str
    gpu: Gpu = "L4"
    timeout_s: int = Field(default=3600, ge=60, le=4 * 3600)
    max_containers: int = Field(default=1, ge=1, le=4)
    seed: int = 0
    sources: list[str]
    injections: list[Injection] = []
    depth: int = 8
    width: int = 512
    heads: int = 8
    seq_len: int = 512
    vocab_size: int = 8192
    batch_size: int = 128
    token_budget: int
    warmup_tokens: int
    decay_tokens: int
    eval_interval_tokens: int
    lr: float = 6e-4
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    val_windows: int = 256  # per source
    sample_tokens: int = 64
    checkpoint_every_fraction: float | None = Field(default=None, gt=0.0, le=1.0)
    # GPU-only features: off in local CPU smoke, on in the Modal GPU smoke
    # Modded-nanogpt recipe: Muon on block matrices, ReLU^2 MLP, QK-norm, zero-init output projections
    speedrun: bool = False
    bf16: bool = False
    compile: bool = False

    @property
    def tokens_per_step(self) -> int:
        return self.batch_size * self.seq_len

    @property
    def steps(self) -> int:
        return self.token_budget // self.tokens_per_step

    @property
    def eval_interval_steps(self) -> int:
        return self.eval_interval_tokens // self.tokens_per_step

    def smoke(self, keep_gpu_features: bool = False) -> Config:
        seq_len, batch_size = 32, 4
        tokens_per_step = seq_len * batch_size
        return self.model_copy(
            update={
                "name": f"{self.name}-smoke-{time.strftime('%Y%m%d-%H%M%S')}",
                "depth": 1,
                "width": 32,
                "heads": 2,
                "seq_len": seq_len,
                "batch_size": batch_size,
                "token_budget": 4 * tokens_per_step,
                "warmup_tokens": tokens_per_step,
                "decay_tokens": 2 * tokens_per_step,
                "eval_interval_tokens": 2 * tokens_per_step,
                "val_windows": 2,
                "injections": [
                    injection.model_copy(
                        update={
                            "fact_ids": injection.fact_ids[:1],
                            **(
                                {"exposures": min(injection.exposures, 1)}
                                if injection.exposures is not None
                                else {"tokens": min(injection.tokens or 0, seq_len)}
                            ),
                        }
                    )
                    for injection in self.injections
                ],
                "checkpoint_every_fraction": None,
                "sample_tokens": 4,
                "bf16": self.bf16 and keep_gpu_features,
                "compile": self.compile and keep_gpu_features,
            }
        )

    def checkpoint_dir(self) -> str:
        """Where the checkpoints of the config called name live: on S3 if configured, else locally."""
        if "S3_BUCKET" in os.environ:
            return (
                f"s3://{os.environ['S3_BUCKET']}/features-depth-curriculum/checkpoints/{self.name}"
            )
        return str(DATA_ROOT / "checkpoints" / self.name)


def load(path: str | Path) -> Config:
    return Config.model_validate(yaml.safe_load(Path(path).read_text()))
