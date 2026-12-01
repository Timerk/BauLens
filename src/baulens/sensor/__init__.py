"""Damage detection on structural monitoring time series (LUMO lattice tower)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from baulens.config import SensorConfig

if TYPE_CHECKING:
    from baulens.sensor.evaluation import SensorEvaluation
    from baulens.sensor.training import TrainResult


def train(config: SensorConfig) -> TrainResult:
    from baulens.sensor.training import train as run

    return run(config)


def evaluate(config: SensorConfig) -> SensorEvaluation:
    from baulens.sensor.evaluation import evaluate as run

    return run(config)
