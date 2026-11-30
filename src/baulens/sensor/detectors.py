"""Novelty detectors fitted on healthy blocks only.

``mahalanobis`` scores the features directly. The EOV variants first predict each feature
from temperature and excitation level and score what the covariates do not explain.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Self

import numpy as np
from sklearn.compose import TransformedTargetRegressor  # type: ignore[import-untyped]
from sklearn.covariance import LedoitWolf  # type: ignore[import-untyped]
from sklearn.linear_model import LinearRegression  # type: ignore[import-untyped]
from sklearn.neural_network import MLPRegressor  # type: ignore[import-untyped]
from sklearn.pipeline import Pipeline, make_pipeline  # type: ignore[import-untyped]
from sklearn.preprocessing import PolynomialFeatures, StandardScaler  # type: ignore[import-untyped]

from baulens.config import SensorDetector, SensorFeatures

DETECTOR_LABELS: dict[str, str] = {
    "mahalanobis": "Mahalanobis",
    "linear_eov": "Linear EOV + Mahalanobis",
    "mlp_eov": "MLP EOV + Mahalanobis",
}
DETECTOR_ORDER: tuple[SensorDetector, ...] = ("mahalanobis", "linear_eov", "mlp_eov")


@dataclass(frozen=True)
class Candidate:
    detector: SensorDetector
    features: SensorFeatures
    window: int

    @property
    def label(self) -> str:
        return f"{DETECTOR_LABELS[self.detector]}, {self.features}, W={self.window}"


@dataclass
class MlpSettings:
    hidden: tuple[int, ...] = (32, 32)
    alpha: float = 1e-3
    max_iter: int = 300


@dataclass
class Detector:
    """Squared Mahalanobis distance of (EOV-compensated) features from the healthy fit."""

    kind: SensorDetector
    seed: int
    mlp: MlpSettings = field(default_factory=MlpSettings)
    regressor: Pipeline | TransformedTargetRegressor | None = None
    scaler: StandardScaler | None = None
    covariance: LedoitWolf | None = None
    fit_blocks: int = 0

    def fit(self, features: np.ndarray, covariates: np.ndarray) -> Self:
        if self.kind != "mahalanobis":
            self.regressor = self._regressor().fit(covariates, features)
        residuals = self._residuals(features, covariates)
        self.scaler = StandardScaler().fit(residuals)
        self.covariance = LedoitWolf().fit(self.scaler.transform(residuals))
        self.fit_blocks = len(features)
        return self

    def score(self, features: np.ndarray, covariates: np.ndarray) -> np.ndarray:
        if self.covariance is None:
            raise ValueError("Fit the detector before scoring")
        scaled = self.standardized_residuals(features, covariates)
        return np.asarray(self.covariance.mahalanobis(scaled), dtype=float)

    def standardized_residuals(self, features: np.ndarray, covariates: np.ndarray) -> np.ndarray:
        """Residuals in units of their healthy-fit standard deviation, one column per feature."""
        if self.scaler is None:
            raise ValueError("Fit the detector before scoring")
        return np.asarray(self.scaler.transform(self._residuals(features, covariates)))

    def _residuals(self, features: np.ndarray, covariates: np.ndarray) -> np.ndarray:
        if self.regressor is None:
            return features
        return features - np.asarray(self.regressor.predict(covariates), dtype=float)

    def _regressor(self) -> Pipeline | TransformedTargetRegressor:
        if self.kind == "linear_eov":
            return make_pipeline(
                StandardScaler(),
                PolynomialFeatures(degree=2, include_bias=False),
                LinearRegression(),
            )
        network = MLPRegressor(
            hidden_layer_sizes=self.mlp.hidden,
            alpha=self.mlp.alpha,
            max_iter=self.mlp.max_iter,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=self.seed,
        )
        return TransformedTargetRegressor(
            regressor=make_pipeline(StandardScaler(), network), transformer=StandardScaler()
        )
