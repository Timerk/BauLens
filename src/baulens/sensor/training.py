"""Select a detector on later validation blocks, refit it and freeze its threshold (ADR 0006).

Training opens only the monthly files before ``test_start``: it never reads, hashes or counts
a test-period file. ``baulens sensor evaluate`` is the only step that loads test data.
"""

from __future__ import annotations

import io
import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import version as package_version
from pathlib import Path
from time import perf_counter
from typing import Any, cast, get_args

import joblib  # type: ignore[import-untyped]
import numpy as np
import pandas as pd
from filelock import FileLock
from threadpoolctl import threadpool_limits  # type: ignore[import-untyped]

from baulens.artifacts import publish_generation, staging_directory, write_json_atomic
from baulens.config import SensorConfig, SensorFeatures
from baulens.data.lumo import file_month, load_blocks, metafiles, metafiles_before
from baulens.paths import portable_config, project_path
from baulens.seed import seed_everything
from baulens.sensor.detectors import DETECTOR_ORDER, Candidate, Detector, MlpSettings
from baulens.sensor.features import HEALTHY, PreparedBlocks, covariates, feature_matrix
from baulens.sensor.features import prepare_blocks as prepare
from baulens.sensor.protocol import (
    PARTITIONS,
    alarm_threshold,
    decision_statistic,
    partition_masks,
    summarize,
)

MODEL_FILE = "detector.joblib"
METADATA_FILE = "metadata.json"
SELECTION_FILE = "selection.json"
FIT_FILES = (MODEL_FILE, METADATA_FILE, SELECTION_FILE)
DEVELOPMENT_PARTITIONS = tuple(name for name in PARTITIONS if name != "test")


@dataclass
class FittedSensor:
    """Frozen winner and pre-registered reference with their calibrated thresholds."""

    version: str
    data_sha256: str
    winner: Candidate
    detector: Detector
    threshold: float
    reference: Candidate
    reference_detector: Detector
    reference_threshold: float
    operating_points: dict[float, float]

    @classmethod
    def from_bytes(cls, content: bytes) -> FittedSensor:
        artifact = joblib.load(io.BytesIO(content))
        if not isinstance(artifact, cls):
            raise ValueError("The sensor model file does not contain a fitted detector")
        return artifact


@dataclass(frozen=True)
class TrainResult:
    model_dir: Path
    model_version: str
    winner: Candidate
    validation_detection_rate: float


@dataclass(frozen=True)
class Stream:
    """Usable blocks with masks, features for every feature set and covariates.

    All feature sets are built, not only the selection grid, because the pre-registered
    reference may use a set that the grid leaves out.
    """

    blocks: PreparedBlocks
    masks: dict[str, np.ndarray]
    features: dict[SensorFeatures, np.ndarray]
    covariates: np.ndarray

    @property
    def frame(self) -> pd.DataFrame:
        return self.blocks.frame


def file_digests(data_dir: Path, files: list[Path]) -> dict[str, str]:
    """SHA-256 per metafile, keyed by its POSIX path relative to ``data_dir``."""
    return {
        path.relative_to(data_dir).as_posix(): sha256(path.read_bytes()).hexdigest()
        for path in files
    }


def development_files(config: SensorConfig) -> dict[str, str]:
    """Digests of the metafiles before ``test_start``, the only files training may read."""
    data_dir = project_path(config.data_dir)
    files = metafiles_before(data_dir, pd.Timestamp(config.periods.test_start))
    if not files:
        raise FileNotFoundError(
            f"No LUMO metafiles below {data_dir}. Run baulens data download lumo"
        )
    return file_digests(data_dir, files)


def test_period_files(config: SensorConfig) -> dict[str, str]:
    """Digests of the metafiles from ``test_start`` on; only evaluation calls this."""
    data_dir = project_path(config.data_dir)
    cutoff = pd.Timestamp(config.periods.test_start)
    later = [path for path in metafiles(data_dir) if file_month(path).start_time >= cutoff]
    return file_digests(data_dir, later)


def run_identity(config: SensorConfig) -> tuple[str, str, dict[str, str]]:
    """Model version from the configuration and the development files only."""
    files = development_files(config)
    listing = "".join(f"{name}:{digest}\n" for name, digest in files.items())
    data_sha256 = sha256(listing.encode()).hexdigest()
    settings = json.dumps(config.model_dump(mode="json"), sort_keys=True).replace("\\\\", "/")
    version = sha256(f"{settings}\n{data_sha256}".encode()).hexdigest()[:12]
    return version, data_sha256, files


def load_stream(config: SensorConfig, *, include_test: bool) -> Stream:
    """Usable blocks; without ``include_test`` only development files are opened."""
    periods = config.periods
    cutoff = pd.Timestamp(periods.test_start)
    raw = load_blocks(project_path(config.data_dir), before=None if include_test else cutoff)
    end = pd.Timestamp(periods.end) if include_test else cutoff
    blocks = prepare(raw, pd.Timestamp(periods.start), end)
    frame = blocks.frame
    masks = partition_masks(frame, periods)
    required = PARTITIONS if include_test else DEVELOPMENT_PARTITIONS
    empty = [name for name in required if not masks[name].any()]
    if empty:
        raise ValueError(f"No usable blocks in partition(s): {', '.join(empty)}")
    return Stream(
        blocks,
        masks,
        {name: feature_matrix(frame, name) for name in get_args(SensorFeatures)},
        covariates(frame),
    )


def train(config: SensorConfig) -> TrainResult:
    root = project_path(config.artifacts_dir)
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / ".sensor.lock")), threadpool_limits(limits=config.threads):
        return _train(config, root)


def _train(config: SensorConfig, root: Path) -> TrainResult:
    started = perf_counter()
    seed_everything(config.seed)
    version, data_sha256, files = run_identity(config)
    stream = load_stream(config, include_test=False)
    development = np.asarray(stream.frame.index < pd.Timestamp(config.periods.test_start))
    if not development.all():
        raise ValueError("Training loaded a block from the test period")

    rows = select_candidates(stream, development, config)
    winner = choose_winner(rows, config.selection_tie_tolerance)
    reference = (
        Candidate("mahalanobis", winner.features, winner.window)
        if winner.detector != "mahalanobis"
        else Candidate("mahalanobis", "accel", 1)
    )
    detector, statistic = fit_final(winner, stream, development, config)
    reference_detector, reference_statistic = fit_final(reference, stream, development, config)
    threshold = alarm_threshold(statistic, config.false_alarm_target)
    reference_threshold = alarm_threshold(reference_statistic, config.false_alarm_target)
    operating_points = {
        target: alarm_threshold(statistic, target)
        for target in config.descriptive_false_alarm_targets
    }
    artifact = FittedSensor(
        version,
        data_sha256,
        winner,
        detector,
        threshold,
        reference,
        reference_detector,
        reference_threshold,
        operating_points,
    )
    metadata = {
        "model_version": version,
        "data_sha256": data_sha256,
        "development_freeze": {
            "test_start": pd.Timestamp(config.periods.test_start).isoformat(),
            "files": files,
            "test_files_read": False,
        },
        "config": portable_config(config.model_dump(mode="json")),
        "dropped_blocks": stream.blocks.dropped,
        "partitions": partition_counts(stream),
        "winner": asdict(winner),
        "threshold": threshold,
        "reference": asdict(reference),
        "reference_threshold": reference_threshold,
        "operating_points": {str(target): value for target, value in operating_points.items()},
        "leakage_diagnostic": leakage_diagnostic(winner, stream, development, config, threshold),
        "package_versions": {
            name: package_version(name) for name in ("scikit-learn", "numpy", "pandas", "h5py")
        },
        "training_seconds": perf_counter() - started,
    }
    model_dir = root / "model"
    with staging_directory(model_dir) as staging:
        joblib.dump(artifact, staging / MODEL_FILE, compress=3)
        fitted_id = sha256((staging / MODEL_FILE).read_bytes()).hexdigest()
        write_json_atomic(
            staging / METADATA_FILE, {**metadata, "fitted_artifact_sha256": fitted_id}
        )
        write_json_atomic(
            staging / SELECTION_FILE,
            {"model_version": version, "fitted_artifact_sha256": fitted_id, "candidates": rows},
        )
        publish_generation(staging, model_dir)
    best = next(row for row in rows if _candidate(row) == winner)
    return TrainResult(model_dir, version, winner, cast(float, best["mean_detection_rate"]))


def _candidate(row: dict[str, object]) -> Candidate:
    return Candidate(**cast(dict[str, Any], row["candidate"]))


def _detector(candidate: Candidate, config: SensorConfig) -> Detector:
    settings = MlpSettings(tuple(config.mlp_hidden), config.mlp_alpha, config.mlp_max_iter)
    return Detector(candidate.detector, config.seed, settings)


def select_candidates(
    stream: Stream, development: np.ndarray, config: SensorConfig
) -> list[dict[str, object]]:
    """Fit on the selection fit and score every candidate on the selection validation."""
    fit = stream.masks["selection_fit"]
    validation = stream.masks["selection_validation"][development]
    healthy = (stream.frame["state"] == HEALTHY).to_numpy()[development]
    frame = stream.frame.loc[development]
    rows: list[dict[str, object]] = []
    for kind in config.detectors:
        for features in config.feature_sets:
            matrix = stream.features[features]
            detector = _detector(Candidate(kind, features, 1), config).fit(
                matrix[fit], stream.covariates[fit]
            )
            scores = detector.score(matrix[development], stream.covariates[development])
            for window in config.windows:
                statistic = decision_statistic(scores, window)
                threshold = alarm_threshold(
                    statistic[validation & healthy], config.false_alarm_target
                )
                summary = summarize(frame.loc[validation], statistic[validation], threshold)
                if summary.mean_detection_rate is None:
                    raise ValueError("The selection validation contains no damage episode")
                rows.append(
                    {
                        "candidate": asdict(Candidate(kind, features, window)),
                        **asdict(summary),
                    }
                )
    return rows


def choose_winner(rows: list[dict[str, object]], tolerance: float) -> Candidate:
    """Highest mean detection rate; near-ties by AUROC, simpler detector, smaller window."""
    scored = [
        (_candidate(row), cast(float, row["mean_detection_rate"]), row["auroc"]) for row in rows
    ]
    best = max(rate for _, rate, _ in scored)
    tied = [(c, auroc) for c, rate, auroc in scored if rate >= best - tolerance]

    def order(item: tuple[Candidate, object]) -> tuple[float, int, int]:
        candidate, auroc = item
        value = float(auroc) if isinstance(auroc, float) else float("-inf")
        return (-value, DETECTOR_ORDER.index(candidate.detector), candidate.window)

    return min(tied, key=order)[0]


def fit_final(
    candidate: Candidate, stream: Stream, development: np.ndarray, config: SensorConfig
) -> tuple[Detector, np.ndarray]:
    """Refit on the final fit; return it with its statistic on the healthy calibration blocks."""
    fit = stream.masks["final_fit"]
    matrix = stream.features[candidate.features]
    detector = _detector(candidate, config).fit(matrix[fit], stream.covariates[fit])
    statistic = decision_statistic(
        detector.score(matrix[development], stream.covariates[development]), candidate.window
    )
    return detector, statistic[stream.masks["threshold"][development]]


def leakage_diagnostic(
    candidate: Candidate,
    stream: Stream,
    development: np.ndarray,
    config: SensorConfig,
    chronological_threshold: float,
) -> dict[str, float | int]:
    """Threshold from a random, interleaved holdout of the final fit, checked on later blocks."""
    fit_rows = np.flatnonzero(stream.masks["final_fit"])
    generator = np.random.default_rng(config.seed)
    shuffled = generator.permutation(fit_rows)
    cut = round(config.leakage_fit_fraction * len(shuffled))
    fit, held = np.zeros(len(stream.frame), bool), np.zeros(len(stream.frame), bool)
    fit[shuffled[:cut]], held[shuffled[cut:]] = True, True
    matrix = stream.features[candidate.features]
    detector = _detector(candidate, config).fit(matrix[fit], stream.covariates[fit])
    statistic = decision_statistic(
        detector.score(matrix[development], stream.covariates[development]), candidate.window
    )
    random_threshold = alarm_threshold(statistic[held[development]], config.false_alarm_target)
    later = statistic[stream.masks["threshold"][development]]
    later = later[np.isfinite(later)]
    # How many fitted rows each held-out block's rolling window contains.
    fitted_in_window = (
        pd.Series(fit[development].astype(float))
        .rolling(candidate.window, min_periods=candidate.window)
        .sum()
        .to_numpy()[held[development]]
    )
    fitted_in_window = fitted_in_window[np.isfinite(fitted_in_window)]
    return {
        "random_fit_blocks": int(fit.sum()),
        "chronological_fit_blocks": int(stream.masks["final_fit"].sum()),
        "random_holdout_blocks": int(held.sum()),
        "random_threshold": random_threshold,
        "chronological_threshold": chronological_threshold,
        "later_false_alarm_rate_at_random_threshold": float((later > random_threshold).mean()),
        "later_blocks": len(later),
        "window": candidate.window,
        "holdout_windows_with_fitted_rows": float((fitted_in_window > 0).mean()),
        "holdout_window_fitted_rows_median": float(np.median(fitted_in_window)),
    }


def partition_counts(
    stream: Stream, names: tuple[str, ...] = DEVELOPMENT_PARTITIONS
) -> dict[str, dict[str, object]]:
    counts: dict[str, dict[str, object]] = {}
    for name in names:
        part = stream.frame.loc[stream.masks[name]]
        healthy = part["state"] == HEALTHY
        counts[name] = {
            "blocks": len(part),
            "healthy_blocks": int(healthy.sum()),
            "damaged_blocks": int((~healthy).sum()),
            "days": int(part["day"].nunique()),
            "first": part.index.min().isoformat(),
            "last": part.index.max().isoformat(),
            "episodes": [str(name) for name in part.loc[~healthy, "episode"].unique()],
        }
    return counts
