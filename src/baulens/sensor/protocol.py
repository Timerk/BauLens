"""Time-ordered partitions, the causal decision statistic and detection metrics (ADR 0006)."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from typing import cast

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score  # type: ignore[import-untyped]

from baulens.config import SensorPeriods
from baulens.sensor.features import HEALTHY

PARTITIONS = ("selection_fit", "selection_validation", "final_fit", "threshold", "test")


def partition_masks(frame: pd.DataFrame, periods: SensorPeriods) -> dict[str, np.ndarray]:
    """Boolean block masks per partition; fit and threshold partitions hold healthy blocks only."""
    time = frame.index
    healthy = (frame["state"] == HEALTHY).to_numpy()

    def window(start: datetime, end: datetime) -> np.ndarray:
        return np.asarray((time >= pd.Timestamp(start)) & (time < pd.Timestamp(end)))

    return {
        "selection_fit": healthy & window(periods.start, periods.selection_fit_end),
        "selection_validation": window(periods.selection_fit_end, periods.test_start),
        "final_fit": healthy & window(periods.start, periods.threshold_start),
        "threshold": healthy & window(periods.threshold_start, periods.test_start),
        "test": window(periods.test_start, periods.end),
    }


def decision_statistic(scores: np.ndarray, window: int) -> np.ndarray:
    """Causal rolling median over the current and ``window - 1`` previous usable blocks.

    The window counts usable blocks, not time: across a data gap it reaches further back
    than ``window`` times 10 minutes (see :func:`window_spans`). The first ``window - 1`` blocks
    of the stream have no value (NaN).
    """
    rolled = pd.Series(scores).rolling(window, min_periods=window).median()
    return rolled.to_numpy(dtype=float)


def window_spans(index: pd.DatetimeIndex, window: int) -> np.ndarray:
    """Time from the oldest to the newest block end in each decision window (NaN at start)."""
    times = index.as_unit("ns").asi8.astype(float)
    spans = np.full(len(index), np.nan)
    if len(index) >= window:
        spans[window - 1 :] = (times[window - 1 :] - times[: len(index) - window + 1]) / 1e9
    return spans


def alarm_threshold(statistic: np.ndarray, false_alarm_target: float) -> float:
    """Upper ``1 - false_alarm_target`` quantile of healthy calibration values."""
    values = statistic[np.isfinite(statistic)]
    if not len(values):
        raise ValueError("No healthy calibration blocks with a decision statistic")
    return float(np.quantile(values, 1 - false_alarm_target))


@dataclass(frozen=True)
class EpisodeResult:
    name: str
    start: str
    end: str
    blocks: int
    alarms: int
    detection_rate: float
    auroc: float | None
    delay_hours: float | None
    alarm_at_onset: bool


@dataclass(frozen=True)
class DetectionSummary:
    threshold: float
    healthy_blocks: int
    false_alarms: int
    false_alarm_rate: float
    mean_detection_rate: float | None
    auroc: float | None
    episodes: list[EpisodeResult]


def summarize(frame: pd.DataFrame, statistic: np.ndarray, threshold: float) -> DetectionSummary:
    """Detection metrics for one partition at a fixed threshold.

    ``frame`` and ``statistic`` cover the same blocks; blocks without a statistic are excluded.
    """
    present = np.isfinite(statistic)
    frame, statistic = frame.loc[present], statistic[present]
    alarms = statistic > threshold
    healthy = (frame["state"] == HEALTHY).to_numpy()
    damaged = frame.loc[~healthy]
    damaged_statistic, damaged_alarms = statistic[~healthy], alarms[~healthy]
    episodes = []
    for name, positions in damaged.groupby("episode", sort=False).indices.items():
        index = damaged.index[positions]
        hits = damaged_alarms[positions]
        first_alarm = index[hits][0] if hits.any() else None
        episodes.append(
            EpisodeResult(
                name=str(name),
                start=index[0].isoformat(),
                end=index[-1].isoformat(),
                blocks=len(positions),
                alarms=int(hits.sum()),
                detection_rate=float(hits.mean()),
                auroc=_auroc(statistic[healthy], damaged_statistic[positions]),
                delay_hours=(
                    (first_alarm - index[0]).total_seconds() / 3600
                    if first_alarm is not None
                    else None
                ),
                alarm_at_onset=bool(hits[0]),
            )
        )
    return DetectionSummary(
        threshold=threshold,
        healthy_blocks=int(healthy.sum()),
        false_alarms=int(alarms[healthy].sum()),
        false_alarm_rate=float(alarms[healthy].mean()) if healthy.any() else float("nan"),
        mean_detection_rate=(
            float(np.mean([episode.detection_rate for episode in episodes])) if episodes else None
        ),
        auroc=_auroc(statistic[healthy], statistic[~healthy]),
        episodes=episodes,
    )


def _auroc(healthy: np.ndarray, damaged: np.ndarray) -> float | None:
    if not len(healthy) or not len(damaged):
        return None
    labels = np.r_[np.zeros(len(healthy)), np.ones(len(damaged))]
    return float(roc_auc_score(labels, np.r_[healthy, damaged]))


def bootstrap_detection(
    frame: pd.DataFrame,
    statistic: np.ndarray,
    threshold: float,
    resamples: int,
    seed: int,
) -> dict[str, tuple[float, float]]:
    """Percentile intervals from resampling (UTC day, state) units within each state.

    Keys are ``false_alarm_rate``, ``mean_detection_rate``, ``auroc`` and
    ``detection_rate:<episode>``. The threshold stays fixed.
    """
    present = np.isfinite(statistic)
    frame, statistic = frame.loc[present], statistic[present]
    alarms = statistic > threshold
    samples: dict[str, list[float]] = {}
    for drawn in _resampled_units(frame, resamples, seed):
        rates = []
        for state, rows in drawn.items():
            rate = float(alarms[rows].mean())
            if state == HEALTHY:
                samples.setdefault("false_alarm_rate", []).append(rate)
            else:
                samples.setdefault(f"detection_rate:{state}", []).append(rate)
                rates.append(rate)
        if rates:
            samples.setdefault("mean_detection_rate", []).append(float(np.mean(rates)))
        healthy_rows = drawn.get(HEALTHY)
        damaged = [rows for state, rows in drawn.items() if state != HEALTHY]
        if healthy_rows is not None and damaged:
            auroc = _auroc(statistic[healthy_rows], statistic[np.concatenate(damaged)])
            if auroc is not None:
                samples.setdefault("auroc", []).append(auroc)
    return {key: _interval(values) for key, values in samples.items()}


def bootstrap_auroc_difference(
    frame: pd.DataFrame,
    first: np.ndarray,
    second: np.ndarray,
    resamples: int,
    seed: int,
) -> tuple[float, tuple[float, float]] | None:
    """Paired AUROC difference ``first - second`` on the same blocks and the same resamples.

    Uses the (UTC day, state) units of :func:`bootstrap_detection`; with the same seed and
    blocks, both draw identical resamples. Returns None when the blocks that both statistics
    cover lack a healthy or a damaged class.
    """
    present = np.isfinite(first) & np.isfinite(second)
    frame, first, second = frame.loc[present], first[present], second[present]
    healthy = (frame["state"] == HEALTHY).to_numpy()
    point = _difference(first, second, np.flatnonzero(healthy), np.flatnonzero(~healthy))
    if point is None:
        return None
    samples = []
    for drawn in _resampled_units(frame, resamples, seed):
        damaged = [rows for state, rows in drawn.items() if state != HEALTHY]
        if HEALTHY in drawn and damaged:
            value = _difference(first, second, drawn[HEALTHY], np.concatenate(damaged))
            if value is not None:
                samples.append(value)
    return point, _interval(samples)


def _difference(
    first: np.ndarray, second: np.ndarray, healthy: np.ndarray, damaged: np.ndarray
) -> float | None:
    ours = _auroc(first[healthy], first[damaged])
    theirs = _auroc(second[healthy], second[damaged])
    return None if ours is None or theirs is None else ours - theirs


def _resampled_units(
    frame: pd.DataFrame, resamples: int, seed: int
) -> Iterator[dict[str, np.ndarray]]:
    """Row positions per state for each resample of (UTC day, state) units within states."""
    units = frame.groupby(["episode", "day"], sort=True).indices
    by_state: dict[str, list[np.ndarray]] = {}
    for key, rows in units.items():
        episode = cast(tuple[str, object], key)[0]
        by_state.setdefault(str(episode), []).append(np.asarray(rows))
    generator = np.random.default_rng(seed)
    for _ in range(resamples):
        yield {
            state: np.concatenate(
                [groups[i] for i in generator.integers(len(groups), size=len(groups))]
            )
            for state, groups in by_state.items()
        }


def _interval(values: list[float]) -> tuple[float, float]:
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))
