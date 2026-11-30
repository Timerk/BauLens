"""Render docs/results/sensor.md from the frozen run (protocol and limitations first)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from baulens.config import SensorConfig
from baulens.paths import project_path
from baulens.sensor.detectors import DETECTOR_LABELS, Candidate
from baulens.sensor.protocol import DetectionSummary

PARTITION_LABELS = {
    "selection_fit": "Selection fit (healthy)",
    "selection_validation": "Selection validation",
    "final_fit": "Final fit (healthy)",
    "threshold": "Threshold calibration (healthy)",
    "test": "Test",
}


@dataclass(frozen=True)
class TestOutcome:
    role: str
    candidate: Candidate
    summary: DetectionSummary
    intervals: dict[str, tuple[float, float]]


@dataclass(frozen=True)
class ExtremeBlocks:
    """Test blocks scoring far above the threshold and the features that drive them."""

    factor: float
    blocks: int
    healthy: int
    damaged: int
    months: list[str]
    channels: list[tuple[str, float]]


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value:.1%}"


def _ci(intervals: dict[str, tuple[float, float]], key: str, percent: bool = True) -> str:
    if key not in intervals:
        return ""
    low, high = intervals[key]
    return f" [{low:.1%}, {high:.1%}]" if percent else f" [{low:.3f}, {high:.3f}]"


def _num(value: float | None, digits: int = 3) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def _delay(hours: float | None) -> str:
    if hours is None:
        return "no alarm"
    return f"{hours:.1f} h" if hours < 48 else f"{hours / 24:.1f} d"


def _reading(
    winner: TestOutcome, reference: TestOutcome, rows: list[dict[str, object]], target: float
) -> list[str]:
    """Plain-language reading of the frozen numbers; every clause is conditional on them."""
    test = winner.summary
    sentences = []
    if test.false_alarm_rate > 1.5 * target:
        sentences.append(
            f"Healthy test blocks crossed the threshold {test.false_alarm_rate / target:.1f} "
            "times as often as calibrated, so the January-February calibration did not cover "
            "healthy behaviour in spring and summer."
        )
    else:
        sentences.append("The false-alarm rate stayed close to its budget.")
    detection = test.mean_detection_rate or 0.0
    if detection < 0.5:
        sentences.append(
            "Most damaged blocks raised no alarm, so at this operating point the detector is not "
            "usable as a damage alarm."
        )
        if test.auroc is not None and test.auroc > 0.6:
            sentences.append(
                f"An AUROC of {test.auroc:.2f} shows that damage does shift the index, but by "
                "less than ordinary healthy variation."
            )
    else:
        sentences.append("The detector flagged most damaged blocks.")
    if winner.candidate != reference.candidate and test.auroc is not None:
        ours, theirs = winner.intervals.get("auroc"), reference.intervals.get("auroc")
        if ours and theirs and ours[0] <= theirs[1]:
            sentences.append(
                f"The plain Mahalanobis reference reached an AUROC of "
                f"{_num(reference.summary.auroc)}. The intervals overlap, so the test does not "
                "show that the EOV compensation helps."
            )
    best: dict[str, float] = {}
    for row in rows:
        detector = str(row["candidate"]["detector"])  # type: ignore[index]
        auroc = row["auroc"]
        if isinstance(auroc, float):
            best[detector] = max(best.get(detector, float("-inf")), auroc)
    if "mlp_eov" in best and len(best) > 1:
        others = {key: value for key, value in best.items() if key != "mlp_eov"}
        if best["mlp_eov"] < min(others.values()):
            sentences.append(
                f"The learned MLP EOV detector did worst in selection (best validation AUROC "
                f"{best['mlp_eov']:.2f}, against {max(others.values()):.2f}). It was fitted on "
                "blocks from August to mid-October only and likely extrapolated poorly to colder "
                "validation weather."
            )
    return sentences


def _extreme_bullet(extremes: ExtremeBlocks | None) -> list[str]:
    if extremes is None:
        return []
    (first, first_value), *rest = extremes.channels
    runner_up = f", next `{rest[0][0]}` {rest[0][1]:.1f}" if rest else ""
    single = not rest or first_value > 2 * rest[0][1]
    return [
        f"- **Extreme scores.** {extremes.blocks} test blocks scored above "
        f"{extremes.factor:.0f} times the threshold ({extremes.healthy} healthy, "
        f"{extremes.damaged} damaged; {', '.join(extremes.months)}). Their largest "
        f"standardised deviation is in `{first}` (median |z| {first_value:.1f}{runner_up})."
        + (
            " One sensor dominating, rather than a pattern over height, suggests a sensor or "
            "mounting fault, so alarms in those weeks are not evidence of bracing damage."
            if single
            else ""
        )
    ]


def _link(target: Path, results_path: Path) -> str:
    return Path(os.path.relpath(target, results_path.parent)).as_posix()


def render_results(
    outcomes: list[TestOutcome],
    operating: list[tuple[float, DetectionSummary]],
    extremes: ExtremeBlocks | None,
    metadata: dict[str, object],
    selection: dict[str, object],
    config: SensorConfig,
    results_path: Path,
    figure_dir: Path,
) -> str:
    winner, reference = outcomes
    same = winner.candidate == reference.candidate
    test = winner.summary
    partitions: dict[str, dict[str, object]] = metadata["partitions"]  # type: ignore[assignment]
    dropped: dict[str, int] = metadata["dropped_blocks"]  # type: ignore[assignment]
    leakage: dict[str, float] = metadata["leakage_diagnostic"]  # type: ignore[assignment]
    rows: list[dict[str, object]] = selection["candidates"]  # type: ignore[assignment]
    target = config.false_alarm_target
    adr = _link(project_path(Path("docs/adr/0006-sensor-evaluation-protocol.md")), results_path)
    figures = {
        name: _link(figure_dir / name, results_path)
        for name in ("timeline.png", "test_states.png", "temperature.png")
    }
    test_start = pd.Timestamp(config.periods.test_start)
    test_last = pd.Timestamp(config.periods.end) - pd.Timedelta(days=1)
    per_episode = "; ".join(f"{e.name}: {_pct(e.detection_rate)}" for e in test.episodes)

    lines = [
        "# Sensor time series: damage detection on the LUMO lattice tower",
        "",
        f"**{winner.candidate.label}** (`{metadata['model_version']}`) was selected on "
        f"validation data and scored once on the test period ({test_start:%B %Y} to "
        f"{test_last:%B %Y}). At a threshold set for {target:.0%} false alarms on earlier "
        f"healthy blocks, it alarmed on "
        f"**{_pct(test.false_alarm_rate)}**{_ci(winner.intervals, 'false_alarm_rate')} of "
        f"healthy test blocks and detected on average "
        f"**{_pct(test.mean_detection_rate)}**{_ci(winner.intervals, 'mean_detection_rate')} "
        f"of the blocks in the {len(test.episodes)} test damage episodes ({per_episode}). "
        f"Test AUROC (healthy against damaged blocks) was "
        f"**{_num(test.auroc)}**{_ci(winner.intervals, 'auroc', percent=False)}.",
        "",
        " ".join(_reading(winner, reference, rows, target)),
        "",
        "## Data and protocol",
        "",
        "The [LUMO](https://doi.org/10.25835/0027803) tower (Leibniz University Hannover, "
        "CC BY 3.0) is a 9 m steel lattice mast with reversible damage mechanisms that remove "
        "bracings at six levels. BauLens uses the monthly metafiles only: per 10-minute block, the "
        "mean, median and variance of 18 accelerometers, 3 base strain gauges and a base "
        "temperature sensor, plus a state code. The raw signals (about 265 GB per month) and the "
        "meteorological data (password on request) are not used, so modal frequencies cannot be "
        "identified here.",
        "",
        f"Blocks marked corrupted ({dropped['corrupted']}) or unclassified "
        f"({dropped['unclassified']}) and blocks with invalid statistics "
        f"({dropped['invalid_statistics']}) were dropped. All partitions are contiguous in time "
        f"and every validation or test block is later than the blocks its model was fitted on "
        f"([ADR 0006]({adr})).",
        "",
        "| Partition | From | To | Blocks | Healthy | Damaged | Days |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for name, label in PARTITION_LABELS.items():
        part = partitions[name]
        lines.append(
            f"| {label} | {str(part['first'])[:10]} | {str(part['last'])[:10]} | "
            f"{part['blocks']} | {part['healthy_blocks']} | {part['damaged_blocks']} | "
            f"{part['days']} |"
        )
    validation_episodes = partitions["selection_validation"]["episodes"]
    lines += [
        "",
        f"Validation damage: {'; '.join(map(str, validation_episodes))}. "  # type: ignore[call-overload]
        f"Test damage: {'; '.join(e.name for e in test.episodes)}.",
        "",
        "- **Features.** Per block, the log variance of each accelerometer minus the mean log "
        "variance of all 18 (`accel`), optionally with the three strain gauges relative to the "
        "same level (`accel_strain`). Removing the mean level cancels the wind excitation and "
        "keeps how vibration energy is distributed over height and direction.",
        "- **Detectors**, fitted on healthy blocks only: `Mahalanobis` (Ledoit-Wolf covariance, "
        "baseline); `Linear EOV` and `MLP EOV` first predict each feature from base temperature "
        "and excitation level (degree-2 least squares or a small MLP) and score the residuals.",
        f"- **Decision.** The causal rolling median of the block score over the last W blocks "
        f"(W ∈ {{{', '.join(map(str, config.windows))}}}) is compared with the "
        f"{1 - target:.0%} quantile of the same statistic on healthy calibration blocks. Damage "
        "labels never set a threshold.",
        "- **Selection.** Highest mean detection rate over the validation damage episodes at "
        "the validation-healthy threshold. The winner was refitted on the final fit and its "
        "threshold set on January and February 2021.",
        f"- **Uncertainty.** 95% percentile intervals from {config.bootstrap_resamples} "
        "bootstrap resamples of (UTC day, state) units within each state, threshold fixed.",
        "",
        "## Limitations",
        "",
        "- **One structure, one year.** Results describe this tower and these damage scenarios "
        "(bracing removal). They do not transfer to bridges, buildings or concrete members.",
        "- **Few damage episodes.** The test has "
        f"{len(test.episodes)} episodes and validation two; each is one contiguous period, so "
        "detection rates are dominated by the weather in those weeks.",
        "- **Statistics, not signals.** Ten-minute variances lose frequency content. Methods "
        "based on natural frequencies or mode shapes from the raw data are likely more "
        "sensitive, especially to single-bracing damage.",
        "- **Optimistic intervals.** Neighbouring days share weather, so day units are not "
        "independent; selection used only all-bracing damage (DAM6, DAM4).",
        "- **Labels are taken as given.** State codes come from the dataset's metafiles; "
        "blocks around interventions may be mislabelled by minutes.",
        "- **Wind and air temperature are unmeasured covariates here** (the meteorological "
        "data require a password); only base temperature and the vibration level itself are "
        "used.",
        *_extreme_bullet(extremes),
        "",
        "## Selection on validation",
        "",
        f"Threshold per candidate: {1 - target:.0%} quantile on validation-healthy blocks, so the "
        f"validation false-alarm rate is {target:.0%} by construction. Detection rate per "
        "episode and AUROC on validation blocks; the selected row is in bold.",
        "",
    ]
    episode_names = [str(name) for name in validation_episodes]  # type: ignore[attr-defined]
    header = (
        "| Detector | Features | W | "
        + " | ".join(f"Detected: {name}" for name in episode_names)
        + " | Mean | AUROC |"
    )
    lines += [header, "| --- | --- | ---: | " + "---: | " * len(episode_names) + "---: | ---: |"]
    for row in rows:
        candidate = Candidate(**row["candidate"])  # type: ignore[arg-type]
        rates = {e["name"]: e["detection_rate"] for e in row["episodes"]}  # type: ignore[attr-defined]
        cells = [
            DETECTOR_LABELS[candidate.detector],
            f"`{candidate.features}`",
            str(candidate.window),
            *(_pct(rates.get(name)) for name in episode_names),
            _pct(row["mean_detection_rate"]),  # type: ignore[arg-type]
            _num(row["auroc"]),  # type: ignore[arg-type]
        ]
        if candidate == winner.candidate:
            cells = [f"**{cell}**" for cell in cells]
        lines.append("| " + " | ".join(cells) + " |")

    lines += [
        "",
        "## Test results (scored once)",
        "",
        (
            "The reference is the pre-registered plain Mahalanobis detector with the winner's "
            "features and window, fitted and calibrated the same way. It changes no choice."
            if not same
            else "The winner is itself the pre-registered reference."
        ),
        "",
        "| Metric | "
        + " | ".join(f"{o.role.capitalize()}: {o.candidate.label}" for o in outcomes)
        + " |",
        "| --- | ---: | ---: |",
        "| Threshold (squared distance, rolled) | "
        + " | ".join(_num(o.summary.threshold, 2) for o in outcomes)
        + " |",
        f"| False alarms on {test.healthy_blocks} healthy blocks (nominal {target:.0%}) | "
        + " | ".join(
            f"{_pct(o.summary.false_alarm_rate)}{_ci(o.intervals, 'false_alarm_rate')}"
            for o in outcomes
        )
        + " |",
        "| Mean detection rate over episodes | "
        + " | ".join(
            f"{_pct(o.summary.mean_detection_rate)}{_ci(o.intervals, 'mean_detection_rate')}"
            for o in outcomes
        )
        + " |",
        "| AUROC, healthy vs. damaged blocks | "
        + " | ".join(
            f"{_num(o.summary.auroc)}{_ci(o.intervals, 'auroc', percent=False)}" for o in outcomes
        )
        + " |",
        "",
        "| Episode | Blocks | Detected (winner) | Detected (reference) | "
        "AUROC (winner / reference) | First alarm after onset (winner / reference) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for ours, theirs in zip(winner.summary.episodes, reference.summary.episodes, strict=True):
        key = f"detection_rate:{ours.name}"
        lines.append(
            f"| {ours.name} | {ours.blocks} | "
            f"{_pct(ours.detection_rate)}{_ci(winner.intervals, key)} | "
            f"{_pct(theirs.detection_rate)}{_ci(reference.intervals, key)} | "
            f"{_num(ours.auroc)} / {_num(theirs.auroc)} | {_delay(ours.delay_hours)} / "
            f"{_delay(theirs.delay_hours)} |"
        )
    lines += [
        "",
        "A first alarm can be a false alarm that happens to fall inside the episode; read it "
        "together with the detection rate and the false-alarm rate.",
        "",
        "### Other false-alarm budgets (descriptive)",
        "",
        "Added after selection and before test scoring ([ADR 0006 addendum]("
        f"{adr}#addendum-2026-11-30-after-selection-and-before-any-test-scoring)). "
        "Thresholds are quantiles of the same January-February calibration blocks. These rows "
        "change neither the winner nor the decision rule.",
        "",
        "| Budget | Threshold | Test false alarms | Mean detection | "
        + " | ".join(f"Detected: {e.name}" for e in test.episodes)
        + " |",
        ("| ---: | ---: | ---: | ---: | " + "---: | " * len(test.episodes)).rstrip(),
        *(
            f"| {budget:.0%} | {summary.threshold:.2f} | {_pct(summary.false_alarm_rate)} | "
            f"{_pct(summary.mean_detection_rate)} | "
            + " | ".join(_pct(e.detection_rate) for e in summary.episodes)
            + " |"
            for budget, summary in [(target, test), *operating]
        ),
        "",
        "## Why the threshold comes from later data",
        "",
        f"On development data only, the winner was refitted on a random "
        f"{config.leakage_fit_fraction:.0%} of the final-fit healthy blocks and its threshold "
        f"set on the other, interleaved {1 - config.leakage_fit_fraction:.0%} "
        f"({leakage['random_holdout_blocks']} blocks). That threshold "
        f"({leakage['random_threshold']:.2f}) would have raised alarms on "
        f"**{leakage['later_false_alarm_rate_at_random_threshold']:.1%}** of the "
        f"{leakage['later_blocks']} healthy January-February blocks, against the nominal "
        f"{target:.0%}. The chronological threshold is {leakage['chronological_threshold']:.2f}. "
        + (
            "Interleaved blocks share weather with their fitted neighbours, so a random split "
            "underestimates how far healthy behaviour drifts."
            if leakage["later_false_alarm_rate_at_random_threshold"] > 1.5 * target
            else "Here the random split did not change the threshold much; the chronological "
            "threshold is kept because it is the deployment-like choice."
        ),
        "",
        "## Figures",
        "",
        f"![Damage index over the year]({figures['timeline.png']})",
        "",
        "Shaded episodes: "
        + "; ".join(
            f"D{number} {name}"
            for number, name in enumerate(
                [*map(str, validation_episodes), *(e.name for e in test.episodes)],  # type: ignore[call-overload]
                start=1,
            )
        )
        + ".",
        "",
        f"![Test statistic by state]({figures['test_states.png']})",
        "",
        f"![Healthy statistic against temperature]({figures['temperature.png']})",
        "",
        "## Not in the API or dashboard",
        "",
        "The detector needs a stream of preceding 10-minute statistics from the same tower, and "
        "its threshold is specific to LUMO. A single-request endpoint (ADR 0005) would not be "
        "a meaningful use, so the module is run from the CLI only: `baulens data download lumo`, "
        "`baulens sensor train`, `baulens sensor evaluate`. No model is published as a release.",
        "",
    ]
    return "\n".join(lines)
