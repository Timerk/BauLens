"""Score the frozen detector and its reference once on the test period (ADR 0006)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from filelock import FileLock
from threadpoolctl import threadpool_limits  # type: ignore[import-untyped]

from baulens.artifacts import read_generation, write_json_atomic
from baulens.config import SensorConfig
from baulens.paths import project_path
from baulens.sensor.detectors import Candidate
from baulens.sensor.features import HEALTHY, feature_names
from baulens.sensor.figures import plot_temperature_dependence, plot_test_states, plot_timeline
from baulens.sensor.protocol import (
    DetectionSummary,
    bootstrap_detection,
    decision_statistic,
    summarize,
)
from baulens.sensor.reporting import ExtremeBlocks, TestOutcome, render_results
from baulens.sensor.training import (
    FIT_FILES,
    METADATA_FILE,
    MODEL_FILE,
    SELECTION_FILE,
    FittedSensor,
    Stream,
    load_stream,
    run_identity,
)
from baulens.strength.artifacts import atomic_file

THRESHOLD_TOLERANCE = 1e-9
EXTREME_FACTOR = 10.0


@dataclass(frozen=True)
class SensorEvaluation:
    model_version: str
    winner: Candidate
    test: DetectionSummary
    results_path: Path


def evaluate(config: SensorConfig) -> SensorEvaluation:
    root = project_path(config.artifacts_dir)
    if not (root / "model").is_dir():
        raise FileNotFoundError(f"Run sensor train before evaluation. Expected {root / 'model'}")
    with FileLock(str(root / ".sensor.lock")), threadpool_limits(limits=config.threads):
        return _evaluate(config, root)


def _evaluate(config: SensorConfig, root: Path) -> SensorEvaluation:
    _, files = read_generation(root / "model", FIT_FILES)
    artifact = FittedSensor.from_bytes(files[MODEL_FILE])
    metadata = json.loads(files[METADATA_FILE])
    selection = json.loads(files[SELECTION_FILE])
    version, data_sha256 = run_identity(config, project_path(config.data_dir))
    if version != artifact.version or data_sha256 != artifact.data_sha256:
        raise ValueError("This configuration or data differs from the fitted artifact")
    fitted_id = sha256(files[MODEL_FILE]).hexdigest()
    if any(
        record.get("model_version") != version or record.get("fitted_artifact_sha256") != fitted_id
        for record in (metadata, selection)
    ):
        raise ValueError("The model and training records differ. Run sensor train again")

    stream = load_stream(config)
    scores = _stream_scores(stream, artifact, root / "holdout" / f"{fitted_id}.csv")
    frame = stream.frame
    test_mask = stream.masks["test"]
    test = frame.loc[test_mask]
    outcomes: list[TestOutcome] = []
    statistics: dict[str, tuple[np.ndarray, float]] = {}
    for role, candidate, threshold, column in (
        ("winner", artifact.winner, artifact.threshold, "winner_score"),
        ("reference", artifact.reference, artifact.reference_threshold, "reference_score"),
    ):
        statistic = decision_statistic(scores[column].to_numpy(), candidate.window)
        _check_threshold(statistic[stream.masks["threshold"]], threshold, config)
        statistics[candidate.label] = (statistic, threshold)
        summary = summarize(test, statistic[test_mask], threshold)
        intervals = bootstrap_detection(
            test, statistic[test_mask], threshold, config.bootstrap_resamples, config.seed
        )
        outcomes.append(TestOutcome(role, candidate, summary, intervals))

    extremes = extreme_blocks(
        test,
        scores["winner_score"].to_numpy()[test_mask],
        artifact.threshold,
        artifact.detector.standardized_residuals(
            stream.features[artifact.winner.features][test_mask], stream.covariates[test_mask]
        ),
        feature_names(artifact.winner.features),
    )
    winner_test = statistics[artifact.winner.label][0][test_mask]
    operating = [
        (target, summarize(test, winner_test, limit))
        for target, limit in sorted(artifact.operating_points.items())
    ]

    figure_dir = project_path(config.figures_dir)
    winner_statistic, winner_threshold = statistics[artifact.winner.label]
    plot_timeline(
        frame,
        winner_statistic,
        winner_threshold,
        config.periods,
        artifact.winner.label,
        figure_dir / "timeline.png",
    )
    test_statistics = {
        label: (values[test_mask], limit) for label, (values, limit) in statistics.items()
    }
    plot_test_states(test, test_statistics, figure_dir / "test_states.png")
    plot_temperature_dependence(frame, statistics, figure_dir / "temperature.png")

    winner = outcomes[0]
    write_json_atomic(
        root / "test_metrics.json",
        {
            "model_version": version,
            "fitted_artifact_sha256": fitted_id,
            "outcomes": [
                {
                    "role": outcome.role,
                    "candidate": asdict(outcome.candidate),
                    "summary": asdict(outcome.summary),
                    "intervals": {key: list(value) for key, value in outcome.intervals.items()},
                }
                for outcome in outcomes
            ],
            "descriptive_operating_points": [
                {"false_alarm_target": target, "summary": asdict(summary)}
                for target, summary in operating
            ],
            "extreme_blocks": asdict(extremes) if extremes is not None else None,
        },
    )
    with atomic_file(root / "test_predictions.csv") as staged:
        test.loc[:, ["state", "episode"]].assign(
            statistic=winner_statistic[test_mask],
            alarm=winner_statistic[test_mask] > winner_threshold,
            fitted_artifact_sha256=fitted_id,
        ).to_csv(staged)
    results_path = project_path(config.results_path)
    with atomic_file(results_path) as staged:
        staged.write_text(
            render_results(
                outcomes,
                operating,
                extremes,
                metadata,
                selection,
                config,
                results_path,
                figure_dir,
            ),
            encoding="utf-8",
        )
    return SensorEvaluation(version, artifact.winner, winner.summary, results_path)


def _stream_scores(stream: Stream, artifact: FittedSensor, cache: Path) -> pd.DataFrame:
    """Score every usable block once per fitted artifact; later rebuilds reuse the cache."""
    index = stream.frame.index
    if cache.is_file():
        cached = pd.read_csv(cache, index_col=0, parse_dates=True)
        if len(cached) == len(index) and (cached.index == index).all():
            return cached
        raise ValueError(f"Cached scores in {cache} do not match the data. Remove the file")
    columns = {}
    for column, candidate, detector in (
        ("winner_score", artifact.winner, artifact.detector),
        ("reference_score", artifact.reference, artifact.reference_detector),
    ):
        matrix = stream.features[candidate.features]
        columns[column] = detector.score(matrix, stream.covariates)
    scores = pd.DataFrame(columns, index=index)
    with atomic_file(cache) as staged:
        scores.to_csv(staged)
    return scores


def extreme_blocks(
    test: pd.DataFrame,
    block_scores: np.ndarray,
    threshold: float,
    residuals: np.ndarray,
    names: list[str],
) -> ExtremeBlocks | None:
    """Describe test blocks whose own score exceeds ``EXTREME_FACTOR`` times the threshold."""
    extreme = block_scores > EXTREME_FACTOR * threshold
    if not extreme.any():
        return None
    part = test.loc[extreme]
    healthy = int((part["state"] == HEALTHY).sum())
    spread = pd.Series(np.median(np.abs(residuals[extreme]), axis=0), index=names)
    top = spread.sort_values(ascending=False).head(2)
    months = pd.DatetimeIndex(part.index).to_period("M").value_counts()
    return ExtremeBlocks(
        factor=EXTREME_FACTOR,
        blocks=int(extreme.sum()),
        healthy=healthy,
        damaged=int(extreme.sum()) - healthy,
        months=[f"{month:%B %Y}: {count}" for month, count in months.sort_index().items()],
        channels=[(str(name), float(value)) for name, value in top.items()],
    )


def _check_threshold(calibration: np.ndarray, threshold: float, config: SensorConfig) -> None:
    """The stored threshold must follow from the same calibration blocks and scores."""
    values = calibration[np.isfinite(calibration)]
    expected = float(np.quantile(values, 1 - config.false_alarm_target))
    if not np.isclose(expected, threshold, rtol=THRESHOLD_TOLERANCE, atol=0):
        raise ValueError("Calibration scores differ from training. Run sensor train again")
