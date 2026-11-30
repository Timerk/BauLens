"""Score the frozen detector and its reference on the test period (ADR 0006).

This is the only step that opens test-period files. Scores are cached per fitted artifact,
so rebuilding the report never rescores.
"""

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
    bootstrap_auroc_difference,
    bootstrap_detection,
    decision_statistic,
    summarize,
    window_spans,
)
from baulens.sensor.reporting import (
    ExtremeBlocks,
    Onset,
    PairedDifference,
    TestOutcome,
    WindowCoverage,
    render_results,
)
from baulens.sensor.training import (
    FIT_FILES,
    METADATA_FILE,
    MODEL_FILE,
    SELECTION_FILE,
    FittedSensor,
    Stream,
    load_stream,
    partition_counts,
    run_identity,
    test_period_files,
)
from baulens.strength.artifacts import atomic_file

THRESHOLD_TOLERANCE = 1e-9
EXTREME_FACTOR = 10.0
BLOCK_SECONDS = 600
GAP_SECONDS = 3600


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
    version, data_sha256, development = run_identity(config)
    if version != artifact.version or data_sha256 != artifact.data_sha256:
        raise ValueError("This configuration or data differs from the fitted artifact")
    if metadata.get("development_freeze", {}).get("files") != development:
        raise ValueError("The development files differ from the training freeze")
    fitted_id = sha256(files[MODEL_FILE]).hexdigest()
    if any(
        record.get("model_version") != version or record.get("fitted_artifact_sha256") != fitted_id
        for record in (metadata, selection)
    ):
        raise ValueError("The model and training records differ. Run sensor train again")

    stream = load_stream(config, include_test=True)
    test_files = test_period_files(config)
    test_counts = partition_counts(stream, ("test",))["test"]
    scores = _stream_scores(stream, artifact, score_cache(root, fitted_id, test_files))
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
        onset = episode_onsets(frame, statistic, threshold, candidate.window, summary)
        outcomes.append(TestOutcome(role, candidate, summary, intervals, onset))

    winner_rolled = statistics[artifact.winner.label][0][test_mask]
    reference_rolled = statistics[artifact.reference.label][0][test_mask]
    paired = None
    if artifact.reference != artifact.winner:
        difference = bootstrap_auroc_difference(
            test, winner_rolled, reference_rolled, config.bootstrap_resamples, config.seed
        )
        if difference is not None:
            paired = PairedDifference(*difference)
    coverage = window_coverage(frame, test_mask, artifact.winner.window, outcomes[0].summary)
    extremes = extreme_blocks(
        test,
        scores["winner_score"].to_numpy()[test_mask],
        winner_rolled,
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
        data_gaps(pd.DatetimeIndex(frame.index)),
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
            "test_files": test_files,
            "test_partition": test_counts,
            "outcomes": [
                {
                    "role": outcome.role,
                    "candidate": asdict(outcome.candidate),
                    "summary": asdict(outcome.summary),
                    "intervals": {key: list(value) for key, value in outcome.intervals.items()},
                    "onsets": {name: asdict(value) for name, value in outcome.onsets.items()},
                }
                for outcome in outcomes
            ],
            "descriptive_operating_points": [
                {"false_alarm_target": target, "summary": asdict(summary)}
                for target, summary in operating
            ],
            "extreme_blocks": asdict(extremes) if extremes is not None else None,
            "exploratory_paired_auroc_difference": asdict(paired) if paired else None,
            "window_coverage": asdict(coverage),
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
                paired,
                coverage,
                {**metadata["partitions"], "test": test_counts},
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
    statistic: np.ndarray,
    threshold: float,
    residuals: np.ndarray,
    names: list[str],
) -> ExtremeBlocks | None:
    """Describe test blocks whose own (unrolled) score exceeds ``EXTREME_FACTOR`` thresholds.

    The alarm uses the rolling median, so the overlap with healthy alarm blocks is reported
    separately. This is a descriptive lead, not an attribution of alarms.
    """
    extreme = block_scores > EXTREME_FACTOR * threshold
    if not extreme.any():
        return None
    part = test.loc[extreme]
    healthy = (test["state"] == HEALTHY).to_numpy()
    largest = pd.Series(np.abs(residuals[extreme]).argmax(axis=1)).value_counts()
    top = int(largest.index[0])
    spread = pd.Series(np.median(np.abs(residuals[extreme]), axis=0), index=names)
    others = spread.drop(names[top])
    months = pd.DatetimeIndex(part.index).to_period("M").value_counts().sort_index()
    healthy_alarms = healthy & (statistic > threshold)
    return ExtremeBlocks(
        factor=EXTREME_FACTOR,
        blocks=int(extreme.sum()),
        healthy=int((healthy & extreme).sum()),
        damaged=int((~healthy & extreme).sum()),
        months=[f"{month:%B %Y}: {count}" for month, count in months.items()],
        channel=names[top],
        channel_largest_count=int(largest.iloc[0]),
        channel_median_abs_z=float(spread.iloc[top]),
        next_channel=str(others.idxmax()),
        next_median_abs_z=float(others.max()),
        healthy_alarm_blocks=int(healthy_alarms.sum()),
        healthy_alarms_also_extreme=int((healthy_alarms & extreme).sum()),
    )


def window_coverage(
    frame: pd.DataFrame, test_mask: np.ndarray, window: int, summary: DetectionSummary
) -> WindowCoverage:
    """How far the block-count window reaches in time on test, and what it held at onsets."""
    index = pd.DatetimeIndex(frame.index)
    spans = window_spans(index, window)[test_mask]
    nominal = window * BLOCK_SECONDS
    return WindowCoverage(
        window=window,
        nominal_hours=nominal / 3600,
        test_windows=int(np.isfinite(spans).sum()),
        longer_than_nominal=int((spans > nominal).sum()),
        max_span_hours=float(np.nanmax(spans)) / 3600,
    )


def episode_onsets(
    frame: pd.DataFrame,
    statistic: np.ndarray,
    threshold: float,
    window: int,
    summary: DetectionSummary,
) -> dict[str, Onset]:
    """Per episode: was the alarm already on before it began, and what did the window hold.

    ``already_active`` holds exactly when the first damaged block is alarmed and the
    preceding usable block's statistic also exceeded the threshold.
    """
    position = pd.Series(np.arange(len(frame)), index=frame.index)
    onsets = {}
    for episode in summary.episodes:
        first = int(position[pd.Timestamp(episode.start)])
        previous = statistic[first - 1] if first > 0 else np.nan
        rows = frame["episode"].iloc[max(0, first - window + 1) : first + 1]
        onsets[episode.name] = Onset(
            already_active=bool(
                episode.alarm_at_onset and np.isfinite(previous) and previous > threshold
            ),
            earlier_blocks=int((rows != episode.name).sum()),
            window=window,
        )
    return onsets


def score_cache(root: Path, fitted_id: str, test_files: dict[str, str]) -> Path:
    """Cache path bound to the fitted artifact and the digest of every test-period file."""
    listing = "".join(f"{name}:{digest}\n" for name, digest in sorted(test_files.items()))
    return root / "holdout" / f"{fitted_id}-{sha256(listing.encode()).hexdigest()[:16]}.csv"


def data_gaps(index: pd.DatetimeIndex) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Intervals between consecutive usable blocks longer than ``GAP_SECONDS``."""
    seconds = np.diff(index.as_unit("ns").asi8) / 1e9
    starts = [int(number) for number in np.flatnonzero(seconds > GAP_SECONDS)]
    return [(index[number], index[number + 1]) for number in starts]


def _check_threshold(calibration: np.ndarray, threshold: float, config: SensorConfig) -> None:
    """The stored threshold must follow from the same calibration blocks and scores."""
    values = calibration[np.isfinite(calibration)]
    expected = float(np.quantile(values, 1 - config.false_alarm_target))
    if not np.isclose(expected, threshold, rtol=THRESHOLD_TOLERANCE, atol=0):
        raise ValueError("Calibration scores differ from training. Run sensor train again")
