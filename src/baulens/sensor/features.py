"""Usable blocks, state episodes, damage-sensitive features and EOV covariates (ADR 0006)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from baulens.config import SensorFeatures
from baulens.data.lumo import ACCEL_CHANNELS, STRAIN_CHANNELS, TEMPERATURE_CHANNEL, describe_code

HEALTHY = "healthy"
ACCEL_VARIANCES = tuple(f"var-{channel}" for channel in ACCEL_CHANNELS)
STRAIN_VARIANCES = tuple(f"var-{channel}" for channel in STRAIN_CHANNELS)
TEMPERATURE = f"mean-{TEMPERATURE_CHANNEL}"
COVARIATE_NAMES = ("temperature_c", "excitation_log_var")


@dataclass(frozen=True)
class PreparedBlocks:
    """Usable blocks in time order with ``state``, ``episode`` and ``day`` columns."""

    frame: pd.DataFrame
    dropped: dict[str, int]


def prepare_blocks(raw: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> PreparedBlocks:
    """Keep blocks in ``[start, end)`` with a healthy or damaged label and valid statistics.

    An episode is a maximal run of consecutive usable blocks with the same damage code; all
    healthy blocks share the episode ``healthy``.
    """
    frame = raw.loc[(raw.index >= start) & (raw.index < end)].sort_index()
    overall = frame["code"].str[0]
    labelled = overall.isin(["2", "3", "4"])
    variances = frame.loc[:, [*ACCEL_VARIANCES, *STRAIN_VARIANCES]].to_numpy(dtype=float)
    valid = np.isfinite(variances).all(axis=1) & (variances > 0).all(axis=1)
    valid &= np.isfinite(frame[TEMPERATURE].to_numpy(dtype=float))
    dropped = {
        "corrupted": int((overall == "1").sum()),
        "unclassified": int((~labelled & (overall != "1")).sum()),
        "invalid_statistics": int((labelled & ~valid).sum()),
    }
    usable = frame.loc[labelled & valid].copy()
    damaged = usable["code"].str[0] != "2"
    usable["state"] = np.where(damaged, "damaged", HEALTHY)
    run = (usable["code"] != usable["code"].shift()).cumsum()
    first = usable.index.to_series().groupby(run).transform("min")
    names = [
        f"{describe_code(code)}, from {began:%Y-%m-%d}"
        for code, began in zip(usable["code"], first, strict=True)
    ]
    usable["episode"] = np.where(damaged, names, HEALTHY)
    usable["day"] = pd.DatetimeIndex(usable.index).floor("D")
    return PreparedBlocks(usable, dropped)


def excitation_level(frame: pd.DataFrame) -> np.ndarray:
    """Mean log variance over the 18 accelerometers, a proxy for the wind excitation."""
    return np.log(frame.loc[:, list(ACCEL_VARIANCES)].to_numpy(dtype=float)).mean(axis=1)


def feature_names(feature_set: SensorFeatures) -> list[str]:
    names = [f"shape_{channel}" for channel in ACCEL_CHANNELS]
    if feature_set == "accel_strain":
        names += [f"relative_{channel}" for channel in STRAIN_CHANNELS]
    return names


def feature_matrix(frame: pd.DataFrame, feature_set: SensorFeatures) -> np.ndarray:
    """Log variances relative to the block's mean accelerometer log variance."""
    level = excitation_level(frame)[:, None]
    columns = [np.log(frame.loc[:, list(ACCEL_VARIANCES)].to_numpy(dtype=float)) - level]
    if feature_set == "accel_strain":
        strain = np.log(frame.loc[:, list(STRAIN_VARIANCES)].to_numpy(dtype=float))
        columns.append(strain - level)
    return np.hstack(columns)


def covariates(frame: pd.DataFrame) -> np.ndarray:
    """Base temperature (°C) and excitation level, the environmental and operational inputs."""
    return np.column_stack([frame[TEMPERATURE].to_numpy(dtype=float), excitation_level(frame)])
