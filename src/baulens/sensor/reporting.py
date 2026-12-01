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
ADR_PATH = Path("docs/adr/0006-sensor-evaluation-protocol.md")


@dataclass(frozen=True)
class Onset:
    """How the decision window looked at an episode's first damaged block."""

    already_active: bool
    earlier_blocks: int
    window: int


@dataclass(frozen=True)
class TestOutcome:
    role: str
    candidate: Candidate
    summary: DetectionSummary
    intervals: dict[str, tuple[float, float]]
    onsets: dict[str, Onset]


@dataclass(frozen=True)
class ExtremeBlocks:
    """Test blocks whose unrolled score is far above the threshold (descriptive lead)."""

    factor: float
    blocks: int
    healthy: int
    damaged: int
    months: list[str]
    channel: str
    channel_largest_count: int
    channel_median_abs_z: float
    next_channel: str
    next_median_abs_z: float
    healthy_alarm_blocks: int
    healthy_alarms_also_extreme: int


@dataclass(frozen=True)
class PairedDifference:
    """Exploratory paired AUROC difference, winner minus reference, on the same resamples."""

    point: float
    interval: tuple[float, float]


@dataclass(frozen=True)
class WindowCoverage:
    """Time reached by the block-count window on test."""

    window: int
    nominal_hours: float
    test_windows: int
    longer_than_nominal: int
    max_span_hours: float


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value:.1%}"


def _ci(intervals: dict[str, tuple[float, float]], key: str, percent: bool = True) -> str:
    if key not in intervals:
        return ""
    low, high = intervals[key]
    return f" [{low:.1%}, {high:.1%}]" if percent else f" [{low:.3f}, {high:.3f}]"


def _num(value: float | None, digits: int = 3) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def _signed(value: float) -> str:
    return f"{value:+.3f}"


def _hours(hours: float) -> str:
    whole, minutes = divmod(round(hours * 60), 60)
    return f"{whole} h {minutes:02d} min"


def _duration(hours: float) -> str:
    minutes = round(hours * 60)
    return f"{minutes // 60} h" if minutes % 60 == 0 else f"{minutes} min"


WORDS = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")


def _count(number: int) -> str:
    return WORDS[number] if 0 <= number < len(WORDS) else str(number)


def _months(start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Period]:
    """Calendar months touched by ``[start, end)``."""
    last = end - pd.Timedelta(microseconds=1)
    return list(pd.period_range(start.to_period("M"), last.to_period("M"), freq="M"))


def _month_span(start: pd.Timestamp, end: pd.Timestamp, joiner: str = " and ") -> str:
    """E.g. ``January and February 2021`` or, with ``joiner="-"``, ``January-February``."""
    months = _months(start, end)
    names = [f"{months[0]:%B}", f"{months[-1]:%B}"] if len(months) > 1 else [f"{months[0]:%B}"]
    text = joiner.join(names)
    return text if joiner == "-" else f"{text} {months[-1]:%Y}"


def _date_phrase(time: pd.Timestamp) -> str:
    """A month, with early/mid/late for a cut that falls inside it."""
    if time.day == 1:
        return f"{time:%B}"
    part = "early " if time.day <= 10 else "mid-" if time.day <= 20 else "late "
    return f"{part}{time:%B}"


def _delay(hours: float | None, onset: Onset | None) -> str:
    if hours is None:
        return "no alarm"
    if onset is not None and onset.already_active:
        return "already active¹"
    return f"{hours:.1f} h" if hours < 48 else f"{hours / 24:.1f} d"


def _reference_text(winner: Candidate, reference: Candidate) -> str:
    if winner == reference:
        return "The winner is itself the pre-registered reference."
    if reference == Candidate("mahalanobis", winner.features, winner.window):
        return (
            "The reference is the pre-registered plain Mahalanobis detector with the winner's "
            "features and window, fitted and calibrated the same way. It changes no choice."
        )
    return (
        f"The winner is itself a plain Mahalanobis detector, so the pre-registered reference "
        f"is Mahalanobis on `{reference.features}` with W={reference.window}, fitted and "
        "calibrated the same way. It changes no choice."
    )


def _onset_note(winner: TestOutcome, reference: TestOutcome) -> str:
    """Footnote for "already active", generated from the observed onset windows."""
    for outcome in (winner, reference):
        active = [(name, onset) for name, onset in outcome.onsets.items() if onset.already_active]
        if not active:
            continue
        notes = "; ".join(
            f"{name}: {onset.earlier_blocks} of {onset.window}" for name, onset in active
        )
        if all(2 * onset.earlier_blocks > onset.window for _, onset in active):
            return (
                "¹ Alarm already active at the first damaged block: the window ending there held "
                f"mostly blocks from before the episode ({notes} for the {outcome.role}), so this "
                "is not a detection delay."
            )
        return (
            "¹ Alarm already active at the first damaged block: the statistic already exceeded "
            "the threshold at the last usable block before the episode, so this is not a "
            f"detection delay (blocks from before the episode in the onset window: {notes}, for "
            f"the {outcome.role})."
        )
    return "No episode had an alarm already active at its first block."


def _link(target: Path, results_path: Path) -> str:
    return Path(os.path.relpath(target, results_path.parent)).as_posix()


def _headline(winner: TestOutcome, target: float) -> str:
    test = winner.summary
    if not test.healthy_blocks:
        return (
            f"The test period contained no healthy block, so the {target:.0%} false-alarm "
            f"budget is not scored. On average {_pct(test.mean_detection_rate)}"
            f"{_ci(winner.intervals, 'mean_detection_rate')} of the damaged blocks in an "
            "episode raised an alarm."
        )
    if not test.episodes:
        return (
            f"A threshold calibrated for {target:.0%} false alarms flagged "
            f"**{test.false_alarms:,} of {test.healthy_blocks:,} healthy test blocks** "
            f"({_pct(test.false_alarm_rate)}{_ci(winner.intervals, 'false_alarm_rate')}). The "
            "test period contained no damage episode, so detection is not scored."
        )
    silent = [e for e in test.episodes if e.alarms == 0]
    silent_text = (
        f"{len(silent)} of the {len(test.episodes)} damage episodes never raised an alarm "
        f"({'; '.join(e.name for e in silent)})"
        if silent
        else f"every one of the {len(test.episodes)} damage episodes raised at least one alarm"
    )
    return (
        f"A threshold calibrated for {target:.0%} false alarms flagged "
        f"**{test.false_alarms:,} of {test.healthy_blocks:,} healthy test blocks** "
        f"({_pct(test.false_alarm_rate)}{_ci(winner.intervals, 'false_alarm_rate')}), and "
        f"{silent_text}. On average {_pct(test.mean_detection_rate)}"
        f"{_ci(winner.intervals, 'mean_detection_rate')} of the damaged blocks in an episode "
        "raised an alarm."
    )


def _ranking(auroc: float, intervals: dict[str, tuple[float, float]]) -> str:
    """AUROC sentence whose claim follows the interval, or the point value without one."""
    low, high = intervals.get("auroc", (auroc, auroc))
    value = f"{_num(auroc)}{_ci(intervals, 'auroc', percent=False)}"
    if low > 0.5:
        return (
            f"As a ranking it does better than chance: its test AUROC was {value}, so damage "
            "shifts the index, but by less than ordinary healthy variation."
        )
    if high < 0.5:
        return (
            f"As a ranking it does worse than chance: its test AUROC was {value}, so damaged "
            "blocks tend to score lower than healthy ones."
        )
    return f"As a ranking it is not distinguishable from chance: its test AUROC was {value}."


def _reading(
    winner: TestOutcome,
    reference: TestOutcome,
    paired: PairedDifference | None,
    rows: list[dict[str, object]],
    config: SensorConfig,
) -> list[str]:
    """Plain-language reading of the frozen numbers; every clause is conditional on them."""
    test = winner.summary
    target = config.false_alarm_target
    periods = config.periods
    calibration = _month_span(
        pd.Timestamp(periods.threshold_start), pd.Timestamp(periods.test_start)
    ).rsplit(" ", 1)[0]
    sentences = []
    if test.episodes and (test.mean_detection_rate or 0.0) < 0.5:
        sentences.append("At this operating point the detector is not usable as a damage alarm.")
    if test.auroc is not None:
        sentences.append(_ranking(test.auroc, winner.intervals))
    if test.false_alarm_rate is not None and test.false_alarm_rate > 1.5 * target:
        sentences.append(
            f"Healthy test blocks crossed the threshold {test.false_alarm_rate / target:.1f} "
            f"times as often as calibrated on {calibration}."
        )
    if paired is not None and test.episodes:
        low, high = paired.interval
        verdict = (
            "ranked damaged blocks slightly better"
            if low > 0
            else "ranked damaged blocks slightly worse"
            if high < 0
            else "did not rank damaged blocks differently"
        )
        detection_gap = (test.mean_detection_rate or 0.0) - (
            reference.summary.mean_detection_rate or 0.0
        )
        subject = (
            "EOV-compensated winner" if winner.candidate.detector != "mahalanobis" else "winner"
        )
        sentences.append(
            f"In an exploratory paired comparison on the same blocks, the {subject} "
            f"{verdict} than the plain Mahalanobis reference (AUROC difference "
            f"{_signed(paired.point)} [{_signed(low)}, {_signed(high)}], conditional on these "
            f"{len(test.episodes)} episodes), while its episode-averaged detection rate was "
            f"{abs(detection_gap) * 100:.1f} percentage points "
            f"{'lower' if detection_gap < 0 else 'higher'}."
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
                f"blocks from {_date_phrase(pd.Timestamp(periods.start))} to "
                f"{_date_phrase(pd.Timestamp(periods.selection_fit_end))} only and likely "
                "extrapolated poorly to colder validation weather."
            )
    return sentences


def _extreme_bullet(extremes: ExtremeBlocks | None) -> list[str]:
    if extremes is None:
        return []
    return [
        f"- **Extreme scores concentrate in one channel (exploratory).** "
        f"{extremes.blocks} test blocks had an unrolled block score above "
        f"{extremes.factor:.0f} times the threshold ({extremes.healthy} healthy, "
        f"{extremes.damaged} damaged; {', '.join(extremes.months)}). In "
        f"{extremes.channel_largest_count} of them the largest absolute standardised residual "
        f"was `{extremes.channel}` (median |z| {extremes.channel_median_abs_z:.1f}, next "
        f"`{extremes.next_channel}` {extremes.next_median_abs_z:.1f}). The alarm uses the rolling "
        f"median, and only {extremes.healthy_alarms_also_extreme} of the "
        f"{extremes.healthy_alarm_blocks} healthy alarm blocks were extreme on the same row, so "
        "this does not explain the false alarms. It is a lead for checking that sensor or its "
        "mounting, not a demonstrated fault."
    ]


def _window_bullet(coverage: WindowCoverage) -> str:
    return (
        f"- **Block-count window.** The decision window holds the last {coverage.window} usable "
        f"blocks, nominally {_duration(coverage.nominal_hours)}. Dropped blocks and data gaps "
        f"stretch it: {coverage.longer_than_nominal} of {coverage.test_windows} test windows "
        f"spanned more than {_duration(coverage.nominal_hours)}, at most "
        f"{_hours(coverage.max_span_hours)}. Gaps "
        "longer than 1 h are marked in the timeline."
    )


def render_results(
    outcomes: list[TestOutcome],
    operating: list[tuple[float, DetectionSummary]],
    extremes: ExtremeBlocks | None,
    paired: PairedDifference | None,
    coverage: WindowCoverage,
    partitions: dict[str, dict[str, object]],
    metadata: dict[str, object],
    selection: dict[str, object],
    config: SensorConfig,
    results_path: Path,
    figure_dir: Path,
) -> str:
    winner, reference = outcomes
    same = winner.candidate == reference.candidate
    test = winner.summary
    dropped: dict[str, int] = metadata["dropped_blocks"]  # type: ignore[assignment]
    leakage: dict[str, float] = metadata["leakage_diagnostic"]  # type: ignore[assignment]
    rows: list[dict[str, object]] = selection["candidates"]  # type: ignore[assignment]
    target = config.false_alarm_target
    adr = _link(project_path(ADR_PATH), results_path)
    figures = {
        name: _link(figure_dir / name, results_path)
        for name in ("timeline.png", "test_states.png", "temperature.png")
    }
    test_start = pd.Timestamp(config.periods.test_start)
    test_last = pd.Timestamp(config.periods.end) - pd.Timedelta(days=1)
    validation_episodes = [str(name) for name in partitions["selection_validation"]["episodes"]]  # type: ignore[attr-defined]
    calibration_months = _month_span(
        pd.Timestamp(config.periods.threshold_start), pd.Timestamp(config.periods.test_start)
    )
    calibration_range = _month_span(
        pd.Timestamp(config.periods.threshold_start), pd.Timestamp(config.periods.test_start), "-"
    )
    levels = [name.split(",")[0] for name in validation_episodes]
    selection_damage = (
        f"selection used only all-bracing damage ({', '.join(levels)})"
        if validation_episodes and all("3/3 bracings" in name for name in validation_episodes)
        else f"selection used {'; '.join(validation_episodes) or 'no damage episode'}"
    )

    lines = [
        "# Sensor time series: damage detection on the LUMO lattice tower",
        "",
        _headline(winner, target),
        "",
        " ".join(_reading(winner, reference, paired, rows, config)),
        "",
        f"The detector is **{winner.candidate.label}** (`{metadata['model_version']}`), selected "
        f"on validation data from one tower and frozen before the test period ({test_start:%B %Y} "
        f"to {test_last:%B %Y}). The [candidate table](#selection-on-validation) and the "
        "[extreme-score diagnostic](#limitations) give the details.",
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
        f"({dropped['invalid_statistics']}) in the development files were dropped. All partitions "
        "are contiguous in time and every validation or test block is later than the blocks its "
        f"model was fitted on ([ADR 0006]({adr})). Training opens only the monthly files before "
        f"{test_start:%Y-%m-%d} and records their SHA-256 digests; evaluation checks them and is "
        "the only step that reads test files.",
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
    lines += [
        "",
        f"Validation damage: {'; '.join(validation_episodes)}. "
        f"Test damage: {'; '.join(e.name for e in test.episodes)}.",
        "",
        "- **Features.** Per block, the log variance of each accelerometer minus the mean log "
        "variance of all 18 (`accel`), optionally with the three strain gauges relative to the "
        "same level (`accel_strain`). Removing the mean level cancels the wind excitation and "
        "keeps how vibration energy is distributed over height and direction.",
        "- **Detectors**, fitted on healthy blocks only: `Mahalanobis` (Ledoit-Wolf covariance, "
        "baseline); `Linear EOV` and `MLP EOV` first predict each feature from base temperature "
        "and excitation level (degree-2 least squares or a small MLP) and score the residuals.",
        f"- **Decision.** The causal rolling median of the block score over the last W usable "
        f"blocks (W ∈ {{{', '.join(map(str, config.windows))}}}) is compared with the "
        f"{1 - target:.0%} quantile of the same statistic on healthy calibration blocks. Damage "
        "labels never set a threshold.",
        "- **Selection.** Highest mean detection rate over the validation damage episodes at "
        "the validation-healthy threshold. The winner was refitted on the final fit and its "
        f"threshold set on {calibration_months}.",
        f"- **Uncertainty.** 95% percentile intervals from {config.bootstrap_resamples} "
        "bootstrap resamples of (UTC day, state) units within each state, threshold fixed.",
        f"- **Protocol history.** The [ADR history]({adr}#history) states what Git records: the "
        "protocol was committed before the formal candidate search, together with a feasibility "
        "score on development data, and the descriptive addendum followed selection. Git does "
        'not record when the test period was first scored offline. "Scored once" below refers '
        "to the reported frozen run.",
        "",
        "## Limitations",
        "",
        "- **One structure, one year.** Results describe this tower and these damage scenarios "
        "(bracing removal). They do not transfer to bridges, buildings or concrete members.",
        "- **Few damage episodes.** The test has "
        f"{len(test.episodes)} episodes and validation {_count(len(validation_episodes))}; each "
        "is one contiguous period, so "
        "detection rates are dominated by the weather in those weeks.",
        "- **Statistics, not signals.** Ten-minute variances lose frequency content. Methods "
        "based on natural frequencies or mode shapes from the raw data are likely more "
        "sensitive, especially to single-bracing damage.",
        "- **Optimistic intervals.** Neighbouring days share weather, so day units are not "
        f"independent; {selection_damage}.",
        "- **Labels are taken as given.** State codes come from the dataset's metafiles; "
        "blocks around interventions may be mislabelled by minutes.",
        "- **Wind and air temperature are unmeasured covariates here** (the meteorological "
        "data require a password); only base temperature and the vibration level itself are "
        "used.",
        _window_bullet(coverage),
        *_extreme_bullet(extremes),
        "",
        "## Selection on validation",
        "",
        f"Threshold per candidate: {1 - target:.0%} quantile on validation-healthy blocks, so the "
        f"validation false-alarm rate is {target:.0%} by construction. Detection rate per "
        "episode and AUROC on validation blocks; the selected row is in bold.",
        "",
    ]
    header = (
        "| Detector | Features | W | "
        + " | ".join(f"Detected: {name}" for name in validation_episodes)
        + " | Mean | AUROC |"
    )
    lines += [
        header,
        "| --- | --- | ---: | " + "---: | " * len(validation_episodes) + "---: | ---: |",
    ]
    for row in rows:
        candidate = Candidate(**row["candidate"])  # type: ignore[arg-type]
        rates = {e["name"]: e["detection_rate"] for e in row["episodes"]}  # type: ignore[attr-defined]
        cells = [
            DETECTOR_LABELS[candidate.detector],
            f"`{candidate.features}`",
            str(candidate.window),
            *(_pct(rates.get(name)) for name in validation_episodes),
            _pct(row["mean_detection_rate"]),  # type: ignore[arg-type]
            _num(row["auroc"]),  # type: ignore[arg-type]
        ]
        if candidate == winner.candidate:
            cells = [f"**{cell}**" for cell in cells]
        lines.append("| " + " | ".join(cells) + " |")

    lines += [
        "",
        "## Test results (reported frozen run, scored once)",
        "",
        _reference_text(winner.candidate, reference.candidate),
        "",
        "| Metric | "
        + " | ".join(f"{o.role.capitalize()}: {o.candidate.label}" for o in outcomes)
        + " |",
        "| --- | ---: | ---: |",
        "| Threshold (squared distance, rolled) | "
        + " | ".join(_num(o.summary.threshold, 2) for o in outcomes)
        + " |",
        f"| False alarms on {test.healthy_blocks:,} healthy blocks (nominal {target:.0%}) | "
        + " | ".join(
            f"{o.summary.false_alarms:,}, {_pct(o.summary.false_alarm_rate)}"
            f"{_ci(o.intervals, 'false_alarm_rate')}"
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
            f"{_num(ours.auroc)} / {_num(theirs.auroc)} | "
            f"{_delay(ours.delay_hours, winner.onsets.get(ours.name))} / "
            f"{_delay(theirs.delay_hours, reference.onsets.get(theirs.name))} |"
        )
    lines += ["", _onset_note(winner, reference)]
    lines += [
        "A first alarm can also be a false alarm that happens to fall inside the episode; read "
        "it together with the detection rate and the false-alarm rate.",
        "",
    ]
    if paired is None and not same:
        lines += [
            "### Paired comparison with the reference (exploratory)",
            "",
            "Omitted: the test blocks scored by both detectors do not contain both healthy and "
            "damaged blocks, so no AUROC difference is defined.",
            "",
        ]
    if paired is not None:
        low, high = paired.interval
        lines += [
            "### Paired comparison with the reference (exploratory)",
            "",
            "Added after review, after the frozen run. Both detectors score the same blocks, so "
            "overlapping standalone intervals say little about their difference. The paired "
            "bootstrap reuses the (UTC day, state) resamples above and recomputes both AUROCs on "
            f"each. Winner minus reference: **{_signed(paired.point)}** [{_signed(low)}, "
            f"{_signed(high)}]. This is conditional on the {len(test.episodes)} test episodes and "
            "says nothing about alarm performance, which is poor for both.",
            "",
        ]
    lines += [
        "### Other false-alarm budgets (descriptive)",
        "",
        "Added after selection, before the reported test run ([ADR 0006 addendum]("
        f"{adr}#addendum-2026-11-30-after-selection-and-before-any-test-scoring)). "
        f"Thresholds are quantiles of the same {calibration_range} calibration blocks. These rows "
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
        "## An interleaved threshold, for comparison",
        "",
        f"On development data only, the winner was refitted on a random "
        f"{config.leakage_fit_fraction:.0%} of the final-fit healthy blocks "
        f"({leakage['random_fit_blocks']} blocks) and its threshold set on the other, interleaved "
        f"{1 - config.leakage_fit_fraction:.0%} ({leakage['random_holdout_blocks']} blocks). That "
        f"threshold ({leakage['random_threshold']:.2f}) would have raised alarms on "
        f"**{leakage['later_false_alarm_rate_at_random_threshold']:.1%}** of the "
        f"{leakage['later_blocks']} healthy {calibration_range} blocks. The chronological "
        f"threshold is {leakage['chronological_threshold']:.2f}.",
        "",
        "This is the outcome of an intentionally interleaved procedure, not a clean isolation of "
        "split design. "
        f"{leakage['holdout_windows_with_fitted_rows']:.0%} of the held-out decision windows "
        f"included fitted rows (median {leakage['holdout_window_fitted_rows_median']:.0f} of "
        f"{leakage['window']}). The chronological {target:.0%} is measured on the same rows that "
        f"set its threshold, and the two fits differ in size ({leakage['random_fit_blocks']} "
        f"against {leakage['chronological_fit_blocks']} blocks).",
        "",
        "## Figures",
        "",
        f"![Damage index over the year]({figures['timeline.png']})",
        "",
        "Shaded episodes: "
        + "; ".join(
            f"D{number} {name}"
            for number, name in enumerate(
                [*validation_episodes, *(e.name for e in test.episodes)], start=1
            )
        )
        + ". Grey ticks at the bottom of the upper panel mark gaps of more than 1 h between "
        "usable blocks.",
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
