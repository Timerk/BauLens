"""Read the monthly LUMO structural metafiles into one table of 10-minute blocks.

Each ``SHMTS_<yyyymm>_meta_struct.mat`` (MATLAB 7.3, i.e. HDF5) holds, for every 10-minute
measurement block of that month, the mean, median and variance of 22 channels (18
accelerometers, 3 strain gauges and one Pt100 temperature sensor at the tower base) and a
19-digit state code. The block's end time (UTC) is encoded in its measurement file name,
``SHMTS_<yyyymmddHHMM>``. MATLAB ``datetime`` objects in the file are opaque to HDF5
readers and are not used.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ACCEL_CHANNELS = tuple(f"accel{level:02d}{axis}" for level in range(1, 10) for axis in "xy")
STRAIN_CHANNELS = ("strain01", "strain02", "strain03")
TEMPERATURE_CHANNEL = "temp01"
CHANNELS = (*ACCEL_CHANNELS, *STRAIN_CHANNELS, TEMPERATURE_CHANNEL)
STATISTICS = ("mean", "median", "var")
CODE_LENGTH = 19
DAMAGE_LEVELS = 6
BRACINGS_PER_LEVEL = 3
FILE_PATTERN = "SHMTS_*_meta_struct.mat"


class LumoFormatError(ValueError):
    """A metafile does not have the documented layout."""


def metafiles(data_dir: Path) -> list[Path]:
    """Return the monthly metafiles below ``data_dir`` in chronological order."""
    return sorted(data_dir.rglob(FILE_PATTERN), key=lambda path: path.name)


def file_month(path: Path) -> pd.Period:
    """Month of a metafile from its name, ``SHMTS_<yyyymm>_meta_struct.mat``."""
    try:
        return pd.Period(path.name.split("_")[1], freq="M")
    except (IndexError, ValueError) as error:
        raise LumoFormatError(f"{path.name}: no month in the file name") from error


def metafiles_before(data_dir: Path, cutoff: pd.Timestamp) -> list[Path]:
    """Metafiles whose month starts before ``cutoff``; later files are never opened."""
    return [path for path in metafiles(data_dir) if file_month(path).start_time < cutoff]


def load_blocks(data_dir: Path, *, before: pd.Timestamp | None = None) -> pd.DataFrame:
    """Read metafiles into one frame indexed by block end time (UTC), sorted.

    Columns are ``code`` (the 19-digit state string) and ``<statistic>-<channel>`` for the
    66 statistics. A block listed twice (same file name) is kept once. With ``before``, only
    files of months starting before it are read and later blocks are dropped.
    """
    files = metafiles(data_dir) if before is None else metafiles_before(data_dir, before)
    if not files:
        raise FileNotFoundError(f"No LUMO metafiles ({FILE_PATTERN}) below {data_dir}")
    frame = pd.concat([read_metafile(path) for path in files])
    if before is not None:
        frame = frame.loc[frame.index < before]
    frame = frame[~frame.index.duplicated(keep="first")].sort_index()
    frame.index.name = "end_time"
    return frame


def read_metafile(path: Path) -> pd.DataFrame:
    h5py = _h5py()
    with h5py.File(path, "r") as file:
        try:
            dat = file["Dat"]
            names = [_text(file, ref) for ref in dat["ChannelNames"][()].ravel()]
            data = np.asarray(dat["Data"][()], dtype=np.float64)
            info = dat["Info"][()]
        except KeyError as error:
            raise LumoFormatError(f"{path.name}: missing {error}") from error
        expected = [f"{stat}-{channel}" for stat in STATISTICS for channel in CHANNELS]
        if sorted(names) != sorted(expected):
            raise LumoFormatError(f"{path.name}: unexpected channel names")
        if data.shape[0] != len(names) or info.shape[0] != 2 or info.shape[1] != data.shape[1]:
            raise LumoFormatError(f"{path.name}: inconsistent array shapes")
        block_files = [_text(file, ref) for ref in info[0]]
        codes = [_code(file, ref) for ref in info[1]]
    try:
        end_times = pd.to_datetime(
            [name.removeprefix("SHMTS_") for name in block_files], format="%Y%m%d%H%M"
        )
    except ValueError as error:
        raise LumoFormatError(f"{path.name}: unexpected measurement file names") from error
    frame = pd.DataFrame(data.T, columns=names, index=end_times)
    frame.insert(0, "code", codes)
    return frame.loc[:, ["code", *expected]]


def _h5py() -> Any:
    try:
        import h5py  # type: ignore[import-untyped]
    except ImportError as error:  # pragma: no cover - depends on the installed groups
        raise ImportError(
            "Reading LUMO metafiles needs h5py from the sensor dependency group: "
            "uv sync --group sensor"
        ) from error
    return h5py


def _text(file: Any, ref: Any) -> str:
    return "".join(map(chr, np.asarray(file[ref][()]).ravel().astype(int)))


def _code(file: Any, ref: Any) -> str:
    values = np.asarray(file[ref][()], dtype=float).ravel()
    if values.size != CODE_LENGTH or not np.all(np.isin(values, np.arange(10))):
        raise LumoFormatError("state code is not a vector of 19 digits")
    return "".join(str(int(value)) for value in values)


def describe_code(code: str) -> str:
    """Name a state code, e.g. ``DAM6, 3/3 bracings removed`` or ``healthy``."""
    overall = code[0]
    if overall == "2":
        return "healthy"
    if overall in "34":
        parts = []
        for level in range(DAMAGE_LEVELS):
            flags = code[1 + level * BRACINGS_PER_LEVEL : 1 + (level + 1) * BRACINGS_PER_LEVEL]
            changed = sum(flag != "0" for flag in flags)
            if changed:
                parts.append(f"DAM{level + 1}, {changed}/{BRACINGS_PER_LEVEL} bracings")
        action = "removed" if overall == "3" else "loosened"
        return f"{'; '.join(parts) or 'unspecified'} {action}"
    return "corrupted" if overall == "1" else "unclassified"
