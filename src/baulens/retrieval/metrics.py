"""Retrieval and answer metrics with uncertainty over questions.

* ``recall@k``: share of answerable questions with at least one gold chunk among the top
  ``k`` (questions that list several gold passages count as found if any one is retrieved).
* ``MRR``: mean of ``1 / rank`` of the first gold chunk, ``0`` if none is in the top
  ``max_rank``.
* Intervals are 95 % percentile bootstrap intervals over questions (seeded); differences
  between methods are paired (the same resampled questions for both).
* Answer rates carry Wilson score intervals, which behave well for small counts.
"""

import math
from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict


class Estimate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    value: float
    low: float
    high: float

    def format(self, digits: int = 2, *, percent: bool = False) -> str:
        if percent:
            return f"{self.value:.0%} [{self.low:.0%}, {self.high:.0%}]"
        value, low, high = (round(x, digits) + 0.0 for x in (self.value, self.low, self.high))
        return f"{value:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"  # no "-0.00"


def reciprocal_ranks(ranks: Sequence[int | None]) -> np.ndarray:
    return np.array([0.0 if rank is None else 1.0 / rank for rank in ranks])


def hits(ranks: Sequence[int | None], k: int) -> np.ndarray:
    return np.array([1.0 if rank is not None and rank <= k else 0.0 for rank in ranks])


def bootstrap(values: np.ndarray, *, resamples: int, seed: int) -> Estimate:
    """Mean with a percentile bootstrap interval over the rows of ``values``."""
    if len(values) == 0:
        return Estimate(value=math.nan, low=math.nan, high=math.nan)
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(values), size=(resamples, len(values)))
    means = values[index].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return Estimate(value=float(values.mean()), low=float(low), high=float(high))


def paired_difference(
    first: np.ndarray, second: np.ndarray, *, resamples: int, seed: int
) -> Estimate:
    """``mean(first - second)`` with a paired bootstrap interval."""
    if first.shape != second.shape:
        raise ValueError("paired samples differ in shape")
    return bootstrap(first - second, resamples=resamples, seed=seed)


def wilson(successes: int, total: int, *, z: float = 1.959964) -> Estimate:
    if total == 0:
        return Estimate(value=math.nan, low=math.nan, high=math.nan)
    rate = successes / total
    denominator = 1 + z * z / total
    centre = (rate + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / denominator
    return Estimate(value=rate, low=max(0.0, centre - margin), high=min(1.0, centre + margin))
