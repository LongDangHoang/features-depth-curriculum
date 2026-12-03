"""Injection schedules: how a fact's exposures are spread over training (design.md, Scenarios).

Each schedule is a density over the fraction of training, from 0 (first step) to 1 (last step).
`sequence_steps` turns a schedule into exact steps for a given number of sequences, so the dose
is not random. The shape is a bump (a Gaussian) plus, for the heavy schedules, a tail that decays
slowly from the peak to the end of the run.

The learning rate starts to decay at 80% of the run in the stories60m configs, so every peak
comes before that. Light schedules have no tail: they stop soon after the peak.
"""

import numpy as np
from jaxtyping import Float, Int

from features_depth_curriculum.config import ScheduleName

EARLY_PEAK = 0.10
MIDDLE_PEAK = 0.40
LATE_PEAK = 0.65
BUMP_WIDTH = 0.04  # standard deviation of the bump, as a fraction of training
TAIL_HEIGHT = 0.3  # the tail starts at this share of the peak height
TAIL_DECAY = 0.3  # the tail falls by a factor e every this fraction of training

Fractions = Float[np.ndarray, " points"]

SCHEDULES: dict[ScheduleName, tuple[float | None, bool]] = {  # peak (None: flat), heavy tail
    "uniform": (None, False),
    "early-heavy": (EARLY_PEAK, True),
    "early-light": (EARLY_PEAK, False),
    "mid-normal": (MIDDLE_PEAK, False),
    "late-heavy": (LATE_PEAK, True),
    "late-light": (LATE_PEAK, False),
}


def density(fraction: Fractions, peak: float | None, heavy_tail: bool) -> Fractions:
    """A bump at `peak`, with an optional tail after it; flat when there is no peak."""
    if peak is None:
        return np.ones_like(fraction)
    bump = np.exp(-0.5 * ((fraction - peak) / BUMP_WIDTH) ** 2)
    tail = TAIL_HEIGHT * np.exp(-(fraction - peak) / TAIL_DECAY) * (fraction > peak)
    return bump + tail if heavy_tail else bump


def sequence_steps(schedule: ScheduleName, n_sequences: int, n_steps: int) -> Int[np.ndarray, " n"]:
    """The step of each of n sequences, so that they follow the schedule exactly: the k-th
    sequence is at the step where the cumulative density reaches (k + 0.5) / n."""
    fractions = (np.arange(n_steps) + 0.5) / n_steps  # (n_steps,), the middle of each step
    cumulative = np.cumsum(density(fractions, *SCHEDULES[schedule]))
    quantiles = (np.arange(n_sequences) + 0.5) / n_sequences * cumulative[-1]
    return np.searchsorted(cumulative, quantiles)
