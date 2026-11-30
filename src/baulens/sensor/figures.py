"""Figures for the sensor results page."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from baulens.config import SensorPeriods
from baulens.sensor.features import HEALTHY, TEMPERATURE
from baulens.strength.artifacts import atomic_file

WINNER_COLOR = "#257de0"
REFERENCE_COLOR = "#f47230"
NEUTRAL = "#58677c"
DAMAGE_SHADE = "#ec4647"
TEXT = "#191919"


def _save(figure: Figure, path: Path) -> None:
    with atomic_file(path) as staged:
        figure.savefig(staged, dpi=118, format="png")
    plt.close(figure)


def _style(axis: Axes) -> None:
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#e3e6ea", linewidth=0.6)
    axis.set_axisbelow(True)


def plot_timeline(
    frame: pd.DataFrame,
    statistic: np.ndarray,
    threshold: float,
    periods: SensorPeriods,
    label: str,
    path: Path,
    gaps: list[tuple[pd.Timestamp, pd.Timestamp]] | None = None,
) -> None:
    """Decision statistic over the whole year with damage episodes, partition bounds and gaps.

    The line is broken at each gap, and gaps are ticked at the bottom of the upper panel.
    """
    figure, (top, bottom) = plt.subplots(
        2, 1, figsize=(11, 5.6), sharex=True, height_ratios=[3, 1.2], layout="constrained"
    )
    ratio = pd.Series(statistic / threshold, index=frame.index)
    gaps = gaps or []
    broken = pd.concat(
        [ratio, pd.Series(np.nan, index=[start + (end - start) / 2 for start, end in gaps])]
    ).sort_index()
    top.plot(broken.index, broken.to_numpy(), color=WINNER_COLOR, linewidth=0.6, label=label)
    if gaps:
        top.vlines(
            [start + (end - start) / 2 for start, end in gaps],
            0,
            0.04,
            transform=top.get_xaxis_transform(),
            color=NEUTRAL,
            linewidth=0.8,
            label="Data gap > 1 h",
        )
    top.axhline(1, color=NEUTRAL, linewidth=1, linestyle="--", label="Threshold (1% false alarms)")
    top.set_yscale("log")
    top.set_ylabel("Statistic / threshold")
    damaged = frame.loc[frame["state"] != HEALTHY]
    for number, (_, episode) in enumerate(damaged.groupby("episode", sort=False), start=1):
        for axis in (top, bottom):
            axis.axvspan(episode.index[0], episode.index[-1], color=DAMAGE_SHADE, alpha=0.14, lw=0)
        top.annotate(
            f"D{number}",
            (episode.index[0], 1),
            xycoords=("data", "axes fraction"),
            xytext=(2, -12),
            textcoords="offset points",
            fontsize=8,
            color=TEXT,
        )
    for boundary, name in (
        (periods.selection_fit_end, "validation"),
        (periods.threshold_start, "threshold"),
        (periods.test_start, "test"),
    ):
        for axis in (top, bottom):
            axis.axvline(pd.Timestamp(boundary), color=TEXT, linewidth=0.8)
        top.annotate(
            name,
            (pd.Timestamp(boundary), 1),
            xycoords=("data", "axes fraction"),
            xytext=(3, 3),
            textcoords="offset points",
            fontsize=8,
            color=TEXT,
        )
    top.legend(loc="upper left", frameon=False, fontsize=8, bbox_to_anchor=(0, 0.93))
    bottom.plot(frame.index, frame[TEMPERATURE], color=NEUTRAL, linewidth=0.6)
    bottom.set_ylabel("Base temp. (°C)")
    bottom.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))  # type: ignore[no-untyped-call]
    for axis in (top, bottom):
        _style(axis)
    top.set_title(
        "Damage index over the monitoring year (shaded: damage episodes D1-D6)", loc="left", pad=18
    )
    _save(figure, path)


def plot_test_states(
    frame: pd.DataFrame,
    statistics: dict[str, tuple[np.ndarray, float]],
    path: Path,
) -> None:
    """Statistic relative to each detector's threshold, per test state."""
    states = [HEALTHY, *frame.loc[frame["state"] != HEALTHY, "episode"].unique()]
    figure, axis = plt.subplots(figsize=(10, 4.4), layout="constrained")
    width = 0.36
    colors = (WINNER_COLOR, REFERENCE_COLOR)
    for offset, ((name, (statistic, threshold)), color) in enumerate(
        zip(statistics.items(), colors, strict=False)
    ):
        ratio = statistic / threshold
        data = [
            ratio[(frame["episode"] == state).to_numpy() & np.isfinite(ratio)] for state in states
        ]
        positions = np.arange(len(states)) + (offset - 0.5) * width
        parts = axis.boxplot(
            data,
            positions=positions,
            widths=width * 0.85,
            whis=(5, 95),
            showfliers=False,
            patch_artist=True,
            medianprops={"color": TEXT, "linewidth": 1},
            whiskerprops={"color": color},
            capprops={"color": color},
        )
        for box in parts["boxes"]:
            box.set(facecolor=color, alpha=0.55, edgecolor=color)
        axis.plot([], [], color=color, linewidth=6, alpha=0.55, label=name)
    axis.axhline(1, color=NEUTRAL, linewidth=1, linestyle="--", label="Threshold")
    axis.set_yscale("log")
    axis.set_xticks(np.arange(len(states)))
    axis.set_xticklabels([_wrap(state) for state in states], fontsize=8)
    axis.set_ylabel("Statistic / threshold")
    axis.legend(frameon=False, fontsize=8, loc="upper left")
    axis.set_title(
        "Test period by state (boxes: quartiles, whiskers: 5th-95th percentile)", loc="left"
    )
    _style(axis)
    _save(figure, path)


def plot_temperature_dependence(
    frame: pd.DataFrame,
    statistics: dict[str, tuple[np.ndarray, float]],
    path: Path,
) -> None:
    """Healthy-block statistic against base temperature, one panel per detector."""
    healthy = (frame["state"] == HEALTHY).to_numpy()
    figure, axes = plt.subplots(
        1, len(statistics), figsize=(10, 3.8), sharey=True, squeeze=False, layout="constrained"
    )
    colors = (WINNER_COLOR, REFERENCE_COLOR)
    for axis, (name, (statistic, threshold)), color in zip(
        axes[0], statistics.items(), colors, strict=False
    ):
        ratio = statistic / threshold
        keep = healthy & np.isfinite(ratio)
        axis.scatter(
            frame[TEMPERATURE].to_numpy()[keep], ratio[keep], s=2, alpha=0.15, color=color, lw=0
        )
        axis.axhline(1, color=NEUTRAL, linewidth=1, linestyle="--")
        axis.set_yscale("log")
        axis.set_xlabel("Base temperature (°C)")
        axis.set_title(name, loc="left", fontsize=9)
        _style(axis)
    axes[0][0].set_ylabel("Statistic / threshold, healthy blocks")
    _save(figure, path)


def _wrap(text: str) -> str:
    return text.replace(", from", "\nfrom").replace(" bracings", "\nbracings")
