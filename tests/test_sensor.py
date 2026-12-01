import json
import sys
from pathlib import Path

import h5py  # type: ignore[import-untyped]
import numpy as np
import pandas as pd
import pytest
import yaml
from pydantic import ValidationError
from typer.testing import CliRunner

from baulens.artifacts import read_generation
from baulens.cli import app
from baulens.config import SensorConfig, SensorPeriods, load_config
from baulens.data.lumo import LumoFormatError, describe_code, load_blocks, read_metafile
from baulens.data.synthetic_lumo import (
    HEALTHY_CODE,
    damage_code,
    make_synthetic_lumo,
    synthetic_blocks,
    write_metafile,
)
from baulens.sensor import evaluate, train
from baulens.sensor.detectors import Candidate, Detector
from baulens.sensor.features import (
    HEALTHY,
    covariates,
    feature_matrix,
    feature_names,
    prepare_blocks,
)
from baulens.sensor.protocol import (
    alarm_threshold,
    bootstrap_auroc_difference,
    bootstrap_detection,
    decision_statistic,
    partition_masks,
    summarize,
    window_spans,
)
from baulens.sensor.reporting import _ranking
from baulens.sensor.training import FIT_FILES, METADATA_FILE, choose_winner

SMOKE_CONFIG = Path("configs/smoke/sensor.yaml")
START, END = pd.Timestamp("2020-08-01"), pd.Timestamp("2021-08-01")


@pytest.fixture(scope="module")
def blocks() -> pd.DataFrame:
    return synthetic_blocks(step_minutes=360, seed=7)


@pytest.fixture
def settings(tmp_path: Path) -> SensorConfig:
    config = load_config(SMOKE_CONFIG, SensorConfig)
    return config.model_copy(
        update={
            "data_dir": make_synthetic_lumo(tmp_path / "data"),
            "artifacts_dir": tmp_path / "artifacts",
            "results_path": tmp_path / "results.md",
            "figures_dir": tmp_path / "figures",
        }
    )


def test_metafile_round_trip_keeps_codes_times_and_statistics(
    tmp_path: Path, blocks: pd.DataFrame
) -> None:
    sample = blocks.iloc[:40]
    path = write_metafile(tmp_path / "SHMTS_202008_meta_struct.mat", sample)
    loaded = read_metafile(path)
    assert loaded.index.equals(sample.index)
    assert loaded["code"].tolist() == sample["code"].tolist()
    np.testing.assert_allclose(
        loaded.drop(columns="code").to_numpy(),
        sample.drop(columns="code").to_numpy(np.float32),
    )


def test_load_blocks_sorts_months_and_drops_repeated_blocks(
    tmp_path: Path, blocks: pd.DataFrame
) -> None:
    write_metafile(tmp_path / "2020" / "SHMTS_202009_meta_struct.mat", blocks.iloc[30:60])
    write_metafile(tmp_path / "2020" / "SHMTS_202008_meta_struct.mat", blocks.iloc[:31])
    loaded = load_blocks(tmp_path)
    assert loaded.index.is_monotonic_increasing
    assert loaded.index.equals(blocks.index[:60])
    with pytest.raises(FileNotFoundError):
        load_blocks(tmp_path / "missing")


def test_metafile_without_state_labels_is_rejected(tmp_path: Path, blocks: pd.DataFrame) -> None:
    path = write_metafile(tmp_path / "SHMTS_202008_meta_struct.mat", blocks.iloc[:5])
    with h5py.File(path, "r+") as file:
        del file["Dat/Info"]
    with pytest.raises(LumoFormatError, match="missing"):
        read_metafile(path)


def test_state_codes_are_named_by_level_and_bracings() -> None:
    assert describe_code(HEALTHY_CODE) == "healthy"
    assert describe_code(damage_code(6, 3)) == "DAM6, 3/3 bracings removed"
    assert describe_code(damage_code(3, 1)) == "DAM3, 1/3 bracings removed"
    assert describe_code("1" + "0" * 18) == "corrupted"
    assert describe_code("4" + "0" * 15 + "010") == "DAM6, 1/3 bracings loosened"


def test_prepare_drops_unusable_blocks_and_names_contiguous_episodes(
    blocks: pd.DataFrame,
) -> None:
    raw = blocks.copy()
    raw.iloc[0, raw.columns.get_loc("var-accel01x")] = 0.0
    raw.iloc[1, raw.columns.get_loc("code")] = "0" + "0" * 18
    prepared = prepare_blocks(raw, START, END)
    frame = prepared.frame
    assert prepared.dropped["invalid_statistics"] == 1
    assert prepared.dropped["unclassified"] == 1
    assert prepared.dropped["corrupted"] == int((blocks["code"].str[0] == "1").sum())
    assert set(frame["state"]) == {HEALTHY, "damaged"}
    damaged = frame.loc[frame["state"] == "damaged", "episode"]
    assert damaged.nunique() == 6
    assert "DAM6, 3/3 bracings removed, from 2020-10-13" in set(damaged)
    for _, episode in frame.loc[frame["state"] == "damaged"].groupby("episode"):
        assert episode["code"].nunique() == 1


def test_features_cancel_the_excitation_level(blocks: pd.DataFrame) -> None:
    frame = prepare_blocks(blocks, START, END).frame.iloc[:20]
    louder = frame.copy()
    variance_columns = [c for c in frame.columns if c.startswith("var-") and "temp" not in c]
    louder[variance_columns] *= 10.0
    for name in ("accel", "accel_strain"):
        matrix = feature_matrix(frame, name)
        assert matrix.shape == (20, len(feature_names(name)))
        np.testing.assert_allclose(matrix, feature_matrix(louder, name), atol=1e-9)
    np.testing.assert_allclose(covariates(louder)[:, 1], covariates(frame)[:, 1] + np.log(10))


def test_partitions_are_time_ordered_and_fit_on_healthy_blocks(blocks: pd.DataFrame) -> None:
    config = load_config(SMOKE_CONFIG, SensorConfig)
    frame = prepare_blocks(blocks, START, END).frame
    masks = partition_masks(frame, config.periods)
    time = frame.index
    healthy = (frame["state"] == HEALTHY).to_numpy()
    for name in ("selection_fit", "final_fit", "threshold"):
        assert masks[name].any() and healthy[masks[name]].all()
    assert time[masks["selection_fit"]].max() < time[masks["selection_validation"]].min()
    assert time[masks["final_fit"]].max() < time[masks["threshold"]].min()
    assert time[masks["threshold"]].max() < time[masks["test"]].min()
    assert not (masks["selection_validation"] & masks["test"]).any()
    assert (~healthy[masks["selection_validation"]]).any()


def test_periods_must_be_ordered_and_test_must_start_a_month() -> None:
    with pytest.raises(ValidationError, match="periods must satisfy"):
        SensorPeriods(
            start="2021-01-01",
            selection_fit_end="2020-10-13",
            threshold_start="2021-02-01",
            test_start="2021-03-01",
            end="2021-08-01",
        )
    with pytest.raises(ValidationError, match="first day of a month"):
        SensorPeriods(
            start="2020-08-01",
            selection_fit_end="2020-10-13",
            threshold_start="2021-01-01",
            test_start="2021-03-02",
            end="2021-08-01",
        )


def test_decision_statistic_is_causal() -> None:
    scores = np.arange(10, dtype=float)
    statistic = decision_statistic(scores, 3)
    assert np.isnan(statistic[:2]).all()
    np.testing.assert_allclose(statistic[2:], np.arange(1, 9))
    changed = scores.copy()
    changed[7:] = 1e6
    np.testing.assert_array_equal(decision_statistic(changed, 3)[:7], statistic[:7])


def _toy_frame() -> pd.DataFrame:
    index = pd.date_range("2021-03-01", periods=8, freq="12h")
    state = [HEALTHY] * 4 + ["damaged"] * 4
    episode = [HEALTHY] * 4 + ["DAM1"] * 4
    return pd.DataFrame({"state": state, "episode": episode, "day": index.floor("D")}, index=index)


def test_summary_counts_alarms_and_delay() -> None:
    frame = _toy_frame()
    statistic = np.array([1, 5, 1, 1, 1, 1, 6, 7], dtype=float)
    summary = summarize(frame, statistic, threshold=4.0)
    assert summary.healthy_blocks == 4
    assert summary.false_alarms == 1
    assert summary.false_alarm_rate == pytest.approx(0.25)
    (episode,) = summary.episodes
    assert episode.alarms == 2
    assert episode.detection_rate == pytest.approx(0.5)
    assert episode.delay_hours == pytest.approx(24.0)
    assert not episode.alarm_at_onset
    onset = summarize(frame, np.array([1, 1, 1, 9, 9, 1, 1, 1], dtype=float), 4.0)
    assert onset.episodes[0].alarm_at_onset and onset.episodes[0].delay_hours == 0
    assert summary.mean_detection_rate == pytest.approx(0.5)
    assert alarm_threshold(np.array([np.nan, 1, 2, 3, 4]), 0.25) == pytest.approx(3.25)


def test_bootstrap_resamples_day_units_within_states() -> None:
    frame = _toy_frame()
    statistic = np.array([1, 1, 1, 1, 6, 6, 6, 6], dtype=float)
    intervals = bootstrap_detection(frame, statistic, 4.0, resamples=50, seed=1)
    assert intervals["false_alarm_rate"] == (0.0, 0.0)
    assert intervals["detection_rate:DAM1"] == (1.0, 1.0)
    assert intervals["auroc"] == (1.0, 1.0)
    mixed = np.array([1, 5, 1, 1, 1, 1, 6, 7], dtype=float)
    low, high = bootstrap_detection(frame, mixed, 4.0, resamples=200, seed=1)["false_alarm_rate"]
    assert low == 0.0 and high == 0.5
    assert bootstrap_detection(frame, mixed, 4.0, 200, 1) == bootstrap_detection(
        frame, mixed, 4.0, 200, 1
    )


def test_paired_auroc_difference_uses_the_same_resamples() -> None:
    frame = _toy_frame()
    better = np.array([1, 2, 1, 2, 5, 6, 5, 6], dtype=float)
    worse = np.array([1, 5, 1, 2, 2, 6, 1, 6], dtype=float)
    point, (low, high) = bootstrap_auroc_difference(frame, better, better, 100, seed=3)
    assert point == 0 and low == 0 and high == 0
    point, (low, high) = bootstrap_auroc_difference(frame, better, worse, 100, seed=3)
    assert point > 0 and low <= point <= high


def test_window_spans_count_blocks_not_time() -> None:
    index = pd.DatetimeIndex(
        ["2021-03-01 00:10", "2021-03-01 00:20", "2021-03-01 03:20", "2021-03-01 03:30"]
    )
    spans = window_spans(index, 2)
    assert np.isnan(spans[0])
    np.testing.assert_allclose(spans[1:], [600, 3 * 3600, 600])


def test_eov_compensation_removes_a_temperature_trend() -> None:
    rng = np.random.default_rng(0)
    temperature = rng.uniform(-10, 40, 2000)
    level = rng.normal(-14, 1, 2000)
    cov = np.column_stack([temperature, level])
    features = np.column_stack([0.05 * temperature, -0.03 * temperature]) + rng.normal(
        0, 0.05, (2000, 2)
    )
    cold = np.array([[-20.0, -14.0]])
    cold_features = np.array([[-1.0, 0.6]])
    plain = Detector("mahalanobis", seed=0).fit(features, cov)
    linear = Detector("linear_eov", seed=0).fit(features, cov)
    assert linear.score(cold_features, cold)[0] < 0.1 * plain.score(cold_features, cold)[0]
    with pytest.raises(ValueError, match="Fit the detector"):
        Detector("mahalanobis", seed=0).score(features, cov)


def test_winner_breaks_near_ties_by_auroc_then_simplicity() -> None:
    def row(detector: str, window: int, rate: float, auroc: float) -> dict[str, object]:
        return {
            "candidate": {"detector": detector, "features": "accel", "window": window},
            "mean_detection_rate": rate,
            "auroc": auroc,
        }

    rows = [
        row("mlp_eov", 1, 0.500, 0.80),
        row("linear_eov", 6, 0.497, 0.90),
        row("mahalanobis", 36, 0.496, 0.90),
        row("mahalanobis", 1, 0.40, 0.99),
    ]
    assert choose_winner(rows, 0.005) == Candidate("mahalanobis", "accel", 36)
    assert choose_winner(rows, 0.0) == Candidate("mlp_eov", "accel", 1)


@pytest.mark.smoke
def test_sensor_cli_smoke_scores_test_once(
    tmp_path: Path, settings: SensorConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / "sensor.yaml"
    config.write_text(yaml.safe_dump(settings.model_dump(mode="json")), encoding="utf-8")
    runner = CliRunner()
    for command in ("train", "evaluate"):
        result = runner.invoke(app, ["sensor", command, "--config", str(config)])
        assert result.exit_code == 0, result.exception or result.output

    model_dir = settings.artifacts_dir / "model"
    _, files = read_generation(model_dir, FIT_FILES)
    metadata = json.loads(files[METADATA_FILE])
    assert metadata["partitions"]["final_fit"]["damaged_blocks"] == 0
    assert set(metadata["operating_points"]) == {"0.05", "0.1"}
    selection = json.loads(files["selection.json"])["candidates"]
    assert len(selection) == 3 * 2 * 2
    metrics = json.loads((settings.artifacts_dir / "test_metrics.json").read_bytes())
    winner = metrics["outcomes"][0]["summary"]
    assert len(winner["episodes"]) == 4
    assert winner["auroc"] > 0.8
    assert metadata["development_freeze"]["test_files_read"] is False
    assert all(name < "2021/SHMTS_202103" for name in metadata["development_freeze"]["files"])
    assert "test" not in metadata["partitions"]
    assert set(metrics["test_files"]) == {
        f"2021/SHMTS_2021{month:02d}_meta_struct.mat" for month in range(3, 8)
    }
    assert metrics["exploratory_paired_auroc_difference"] is not None
    report = settings.results_path.read_text(encoding="utf-8")
    assert report.index("## Limitations") < report.index("## Test results (reported frozen run")
    assert "Paired comparison with the reference (exploratory)" in report
    assert "Other false-alarm budgets (descriptive)" in report
    assert sorted(path.name for path in settings.figures_dir.glob("*.png")) == [
        "temperature.png",
        "test_states.png",
        "timeline.png",
    ]
    predictions = pd.read_csv(settings.artifacts_dir / "test_predictions.csv")
    assert len(predictions) == metrics["test_partition"]["blocks"]
    assert metrics["test_partition"]["first"] >= "2021-03-01"

    def unexpected_rescore(*args: object) -> None:
        pytest.fail("Repeated evaluation should reuse the cached test scores")

    monkeypatch.setattr(Detector, "score", unexpected_rescore)
    assert evaluate(settings).model_version == metadata["model_version"]
    with pytest.raises(ValueError, match="differs from the fitted artifact"):
        evaluate(settings.model_copy(update={"seed": 43}))


def test_training_never_opens_test_period_files(
    settings: SensorConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    import baulens.data.lumo as lumo

    opened: list[str] = []
    original = lumo.read_metafile

    def spy(path: Path) -> pd.DataFrame:
        opened.append(path.name)
        return original(path)

    monkeypatch.setattr(lumo, "read_metafile", spy)
    narrow = settings.model_copy(
        update={"detectors": ["mahalanobis"], "feature_sets": ["accel_strain"], "windows": [1]}
    )
    train(narrow)
    assert opened and all(name < "SHMTS_202103" for name in opened)
    assert len(opened) == 7
    # The reference falls back to `accel`, which this grid never builds for selection.
    opened.clear()
    result = evaluate(narrow)
    assert any(name >= "SHMTS_202103" for name in opened)
    assert result.winner == Candidate("mahalanobis", "accel_strain", 1)

    # The report describes the fitted candidates and the observed onset windows.
    report = narrow.results_path.read_text(encoding="utf-8")
    assert "EOV-compensated" not in report
    assert "with the winner's features and window" not in report
    assert (
        "The winner is itself a plain Mahalanobis detector, so the pre-registered reference "
        "is Mahalanobis on `accel` with W=1" in report
    )
    assert "mostly blocks from before" not in report
    metrics = json.loads((narrow.artifacts_dir / "test_metrics.json").read_bytes())
    predictions = pd.read_csv(
        narrow.artifacts_dir / "test_predictions.csv", index_col=0, parse_dates=True
    )
    winner = metrics["outcomes"][0]
    for episode in winner["summary"]["episodes"]:
        onset = winner["onsets"][episode["name"]]
        assert onset["window"] == 1 and onset["earlier_blocks"] == 0
        position = predictions.index.get_loc(pd.Timestamp(episode["start"]))
        if position > 0:
            previous_alarm = bool(predictions["alarm"].iloc[position - 1])
            assert onset["already_active"] == (episode["alarm_at_onset"] and previous_alarm)


def _narrow(settings: SensorConfig, **update: object) -> SensorConfig:
    return settings.model_copy(
        update={"detectors": ["linear_eov"], "feature_sets": ["accel"], "windows": [1], **update}
    )


def test_changed_test_values_with_the_same_timestamps_are_rescored(
    settings: SensorConfig,
) -> None:
    config = _narrow(settings)
    train(config)
    evaluate(config)
    before = pd.read_csv(
        config.artifacts_dir / "test_predictions.csv", index_col=0, parse_dates=True
    )

    march = synthetic_blocks(step_minutes=180, seed=42)
    march = march.loc[(march.index >= "2021-03-01") & (march.index < "2021-04-01")].copy()
    march["var-accel03y"] *= 1e3
    write_metafile(config.data_dir / "2021" / "SHMTS_202103_meta_struct.mat", march)
    evaluate(config)
    after = pd.read_csv(
        config.artifacts_dir / "test_predictions.csv", index_col=0, parse_dates=True
    )

    assert after.index.equals(before.index)
    assert len(list((config.artifacts_dir / "holdout").glob("*.csv"))) == 2
    in_march = after.index < pd.Timestamp("2021-04-01")
    assert (after.loc[in_march, "statistic"] > before.loc[in_march, "statistic"]).all()
    assert after.loc[in_march, "alarm"].sum() > before.loc[in_march, "alarm"].sum()


def test_single_class_test_period_still_reports_false_alarms(settings: SensorConfig) -> None:
    periods = settings.periods.model_copy(
        update={"end": pd.Timestamp("2021-03-15").to_pydatetime()}
    )
    config = _narrow(settings, periods=periods)
    train(config)
    result = evaluate(config)
    assert result.test.episodes == [] and result.test.healthy_blocks > 0
    metrics = json.loads((config.artifacts_dir / "test_metrics.json").read_bytes())
    assert metrics["exploratory_paired_auroc_difference"] is None
    assert "false_alarm_rate" in metrics["outcomes"][0]["intervals"]
    report = config.results_path.read_text(encoding="utf-8")
    assert "contained no damage episode" in report
    assert "Omitted: the test blocks scored by both detectors" in report


def test_damage_only_test_period_writes_metrics_and_report(settings: SensorConfig) -> None:
    periods = settings.periods.model_copy(
        update={"end": pd.Timestamp("2021-04-01").to_pydatetime()}
    )
    config = _narrow(settings, periods=periods)
    train(config)
    march = synthetic_blocks(step_minutes=180, seed=42)
    march = march.loc[(march.index >= "2021-03-01") & (march.index < "2021-04-01")].copy()
    march["code"] = damage_code(3, 3)
    write_metafile(config.data_dir / "2021" / "SHMTS_202103_meta_struct.mat", march)
    result = evaluate(config)
    assert result.test.healthy_blocks == 0 and result.test.episodes
    assert result.test.false_alarm_rate is None and result.test.auroc is None
    metrics = json.loads((config.artifacts_dir / "test_metrics.json").read_bytes())
    assert metrics["exploratory_paired_auroc_difference"] is None
    assert metrics["outcomes"][0]["summary"]["false_alarm_rate"] is None
    assert (config.artifacts_dir / "test_predictions.csv").exists()
    report = config.results_path.read_text(encoding="utf-8")
    assert "contained no healthy block" in report
    assert "better than chance" not in report


@pytest.mark.parametrize(
    ("auroc", "interval", "claim"),
    [
        (0.72, (0.68, 0.77), "better than chance"),
        (0.0, (0.0, 0.0), "worse than chance"),
        (0.55, (0.45, 0.66), "not distinguishable from chance"),
        (0.3, None, "worse than chance"),
    ],
)
def test_ranking_sentence_follows_the_auroc(
    auroc: float, interval: tuple[float, float] | None, claim: str
) -> None:
    sentence = _ranking(auroc, {} if interval is None else {"auroc": interval})
    assert claim in sentence
    assert ("better" in sentence) == (claim == "better than chance")


def test_missing_h5py_gives_one_clean_cli_error(
    tmp_path: Path, settings: SensorConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / "sensor.yaml"
    config.write_text(yaml.safe_dump(settings.model_dump(mode="json")), encoding="utf-8")
    monkeypatch.setitem(sys.modules, "h5py", None)
    result = CliRunner().invoke(app, ["sensor", "train", "--config", str(config)])
    assert result.exit_code == 1
    assert "uv sync --group sensor" in result.stderr
    assert "Traceback" not in result.output
    assert result.stderr.count("\n") == 1


def test_sensor_train_reports_malformed_generation_pointer(
    tmp_path: Path, settings: SensorConfig
) -> None:
    settings = _narrow(settings)
    config = tmp_path / "sensor.yaml"
    config.write_text(yaml.safe_dump(settings.model_dump(mode="json")), encoding="utf-8")
    pointer = settings.artifacts_dir / "model" / "current.json"
    pointer.parent.mkdir(parents=True)
    pointer.write_bytes(b"{")

    result = CliRunner().invoke(app, ["sensor", "train", "--config", str(config)])

    assert result.exit_code == 1
    assert result.stderr.splitlines() == [
        f"Sensor training error: unreadable generation pointer in {pointer.resolve()}"
    ]
    assert "Traceback" not in result.output
    assert pointer.read_bytes() == b"{"


@pytest.mark.smoke
def test_sensor_train_refuses_missing_data(tmp_path: Path) -> None:
    config = load_config(SMOKE_CONFIG, SensorConfig).model_copy(
        update={"data_dir": tmp_path / "empty", "artifacts_dir": tmp_path / "artifacts"}
    )
    with pytest.raises(FileNotFoundError, match="data download lumo"):
        train(config)
