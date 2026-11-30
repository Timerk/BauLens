"""Synthetic LUMO-like metafiles for offline tests. Not measurement data.

The generator follows the published damage schedule (August 2020 to July 2021) and writes
the same MATLAB 7.3 layout that :mod:`baulens.data.lumo` reads. Vibration statistics come
from a simple model: a seasonal and daily temperature, a random excitation level, a
temperature effect per channel and a fixed shift for removed bracings.
"""

from __future__ import annotations

from pathlib import Path

import h5py  # type: ignore[import-untyped]
import numpy as np
import pandas as pd

from baulens.data.lumo import (
    ACCEL_CHANNELS,
    BRACINGS_PER_LEVEL,
    CHANNELS,
    CODE_LENGTH,
    STATISTICS,
    STRAIN_CHANNELS,
    TEMPERATURE_CHANNEL,
)

HEALTHY_CODE = "2" + "0" * (CODE_LENGTH - 1)

# (start, damage level, bracings removed); healthy between episodes.
SCHEDULE = (
    ("2020-10-13", 6, 3, "2020-10-27"),
    ("2020-11-09", 4, 3, "2020-11-24"),
    ("2021-03-18", 3, 3, "2021-04-20"),
    ("2021-05-04", 6, 1, "2021-05-19"),
    ("2021-05-28", 4, 1, "2021-06-14"),
    ("2021-06-25", 3, 1, "2021-07-12"),
)


def damage_code(level: int, removed: int) -> str:
    flags = ["0"] * (CODE_LENGTH - 1)
    offset = (level - 1) * BRACINGS_PER_LEVEL
    for bracing in range(removed):
        flags[offset + (bracing + 1) % BRACINGS_PER_LEVEL] = "1"
    return "3" + "".join(flags)


def synthetic_blocks(
    *,
    start: str = "2020-08-01",
    end: str = "2021-08-01",
    step_minutes: int = 180,
    seed: int = 42,
) -> pd.DataFrame:
    """Return blocks in the layout of :func:`baulens.data.lumo.load_blocks`."""
    rng = np.random.default_rng(seed)
    index = pd.date_range(start, end, freq=f"{step_minutes}min", inclusive="left")
    codes = np.full(len(index), HEALTHY_CODE, dtype=object)
    shift = np.zeros((len(index), len(ACCEL_CHANNELS)))
    heights = np.repeat(np.arange(1, 10), 2)
    for began, damage_level, removed, finished in SCHEDULE:
        inside = (index >= pd.Timestamp(began)) & (index < pd.Timestamp(finished))
        codes[inside] = damage_code(damage_level, removed)
        # Removed bracings change how energy is distributed over height.
        pattern = np.where(heights >= 10 - 1.5 * damage_level, 1.0, -0.5) * 0.25 * removed
        shift[inside] = pattern
    corrupted = rng.choice(len(index), size=max(1, len(index) // 200), replace=False)
    codes[corrupted] = "1" + "0" * (CODE_LENGTH - 1)

    day = index.day_of_year.to_numpy()
    hour = index.hour.to_numpy()
    temperature: np.ndarray = (
        10
        + 12 * np.sin(2 * np.pi * (day - 110) / 365)
        + 4 * np.sin(2 * np.pi * (hour - 9) / 24)
        + rng.normal(0, 1.5, len(index))
    )
    level = rng.normal(-14, 1.5, len(index))
    base = np.linspace(-0.8, 0.8, len(ACCEL_CHANNELS))
    sensitivity = rng.normal(0, 0.01, len(ACCEL_CHANNELS))
    accel = (
        base
        + level[:, None]
        + temperature[:, None] * sensitivity
        + shift
        + rng.normal(0, 0.08, (len(index), len(ACCEL_CHANNELS)))
    )
    strain = -12 + level[:, None] + rng.normal(0, 0.1, (len(index), len(STRAIN_CHANNELS)))
    variances = {
        **dict(zip(ACCEL_CHANNELS, np.exp(accel.T), strict=True)),
        **dict(zip(STRAIN_CHANNELS, np.exp(strain.T), strict=True)),
        TEMPERATURE_CHANNEL: np.full(len(index), 0.01),
    }
    means = {channel: rng.normal(0, 1e-4, len(index)) for channel in CHANNELS}
    means[TEMPERATURE_CHANNEL] = temperature
    columns: dict[str, object] = {"code": codes}
    for statistic in STATISTICS:
        for channel in CHANNELS:
            columns[f"{statistic}-{channel}"] = (
                variances[channel] if statistic == "var" else means[channel]
            )
    frame = pd.DataFrame(columns, index=index)
    frame.index.name = "end_time"
    return frame


def write_metafile(path: Path, blocks: pd.DataFrame) -> Path:
    """Write ``blocks`` as one MATLAB 7.3 metafile with cell arrays stored as references."""
    names = [f"{statistic}-{channel}" for statistic in STATISTICS for channel in CHANNELS]
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as file:
        refs = file.create_group("#refs#")
        counter = iter(range(10**9))

        def store(values: np.ndarray) -> object:
            return refs.create_dataset(f"r{next(counter)}", data=values).ref

        def text(value: str) -> object:
            return store(np.array([ord(char) for char in value], dtype=np.uint16)[:, None])

        dat = file.create_group("Dat")
        dat.create_dataset(
            "ChannelNames", data=np.array([[text(name)] for name in names], dtype=h5py.ref_dtype)
        )
        dat.create_dataset("Data", data=blocks.loc[:, names].to_numpy(np.float32).T)
        info = np.empty((2, len(blocks)), dtype=h5py.ref_dtype)
        end_times = pd.DatetimeIndex(blocks.index)
        for column, (end_time, code) in enumerate(zip(end_times, blocks["code"], strict=True)):
            info[0, column] = text(f"SHMTS_{end_time:%Y%m%d%H%M}")
            info[1, column] = store(np.array([[float(digit)] for digit in code]))
        dat.create_dataset("Info", data=info)
    return path


def make_synthetic_lumo(root: Path, *, step_minutes: int = 180, seed: int = 42) -> Path:
    """Write one synthetic metafile per month below ``root`` and return ``root``."""
    blocks = synthetic_blocks(step_minutes=step_minutes, seed=seed)
    months = pd.DatetimeIndex(blocks.index).to_period("M")
    for month in months.unique():
        write_metafile(
            root / f"{month.year}" / f"SHMTS_{month:%Y%m}_meta_struct.mat",
            blocks.loc[months == month],
        )
    return root
