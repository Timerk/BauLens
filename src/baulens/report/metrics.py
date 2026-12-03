"""Per-run metrics of a comparison, the Markdown tables and the summary figure.

Rates count checker *detections* on the fixed synthetic suite: a draft is "faithful" when
the checker found no violation in it, not when it is proven correct.
"""

import statistics
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict

from baulens.report.monitor import LoadSummary
from baulens.report.schemas import VIOLATION_KINDS, Mode, ReportResult, ViolationKind

TEMPLATE_ROW = "template (no LLM)"


class PublishedTableMetrics(BaseModel):
    """Historical measurements available only at their published precision."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: Literal["published table"] = "published table"
    load_time_s: float | None = None
    model_size_gib: float | None = None
    runner_rss_gib: float | None = None
    cpu_mean_percent: float | None = None
    cpu_max_percent: float | None = None
    latency_median_s: float | None = None
    latency_p95_s: float | None = None


class ModelMetrics(BaseModel):
    """Metric definitions are documented in ``docs/results/report.md``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str
    mode: Mode | None
    cases: int
    schema_valid_first: float
    schema_valid: float
    faithful_initial: float
    faithful_final: float
    rejected: int
    invalid: int
    errors: int
    replay_misses: int
    violations_per_report: dict[ViolationKind, float]
    completeness_mean: float | None
    completeness_accepted_mean: float | None
    latency_median_s: float | None
    latency_p95_s: float | None
    failed_call_s: float
    calls_per_case: float
    output_tokens_mean: float | None
    tokens_per_s: float | None
    load_time_s: float | None = None
    loaded_size_bytes: int | None = None
    loaded_vram_bytes: int | None = None  # Maximum Ollama-reported allocation after a case.
    load: LoadSummary | None = None
    backfilled: PublishedTableMetrics | None = None

    @property
    def label(self) -> str:
        return self.model if self.mode is None else f"{self.model} / {self.mode}"


def _rate(values: Sequence[bool]) -> float:
    return sum(values) / len(values) if values else 0.0


def compute_metrics(
    model: str,
    results: Sequence[ReportResult],
    *,
    mode: Mode | None = None,
    baseline: bool = False,
    load: LoadSummary | None = None,
    load_time_s: float | None = None,
    loaded_size_bytes: int | None = None,
    loaded_vram_bytes: int | None = None,
) -> ModelMetrics:
    """Aggregate per-case results. Only ``baseline=True`` credits template reports.

    Replay misses, whether before the first call or after some recorded calls ("partial"),
    are counted in ``replay_misses`` and excluded from every rate, mean and latency: a
    replay that does not cover a case says nothing about the model on that case.
    """
    all_results = results
    misses = sum(result.status == "replay_miss" for result in results)
    results = [result for result in results if result.status != "replay_miss"]
    if baseline:
        first_valid = [result.status == "template" for result in results]
        delivered_ok = first_valid
    else:
        first_valid = [
            bool(result.attempts) and result.attempts[0].schema_error is None for result in results
        ]
        delivered_ok = [result.status == "accepted" for result in results]
    initial = [result.initial_faithfulness for result in results]
    drafted = [faith for faith in initial if faith is not None]
    violations = {
        kind: (
            statistics.fmean(faith.violation_counts()[kind] for faith in drafted)
            if drafted
            else 0.0
        )
        for kind in VIOLATION_KINDS
    }
    credited = {"template"} if baseline else {"accepted", "rejected"}
    scores = [
        result.completeness.score
        for result in results
        if result.completeness is not None and result.status in credited
    ]
    accepted_scores = [
        result.completeness.score
        for result in results
        if result.completeness is not None
        and result.status in ({"template"} if baseline else {"accepted"})
    ]
    answered = [result for result in results if result.attempts or baseline]
    latencies = [result.latency_s for result in answered]
    responses = [attempt.response for result in results for attempt in result.attempts]
    eval_counts = [response.eval_count for response in responses if response.eval_count]
    durations = [
        (response.eval_count, response.eval_duration_ns)
        for response in responses
        if response.eval_count and response.eval_duration_ns
    ]
    total_seconds = sum(duration for _, duration in durations) / 1e9
    return ModelMetrics(
        model=model,
        mode=mode,
        cases=len(all_results),
        schema_valid_first=_rate(first_valid),
        schema_valid=_rate([result.candidate is not None for result in results]),
        faithful_initial=_rate(
            [baseline or (faith is not None and faith.faithful) for faith in initial]
        ),
        faithful_final=_rate(delivered_ok),
        rejected=sum(result.status == "rejected" for result in results),
        invalid=sum(result.status == "invalid" for result in results),
        errors=sum(result.status == "error" for result in results),
        replay_misses=misses,
        violations_per_report=violations,
        completeness_mean=statistics.fmean(scores) if scores else None,
        completeness_accepted_mean=statistics.fmean(accepted_scores) if accepted_scores else None,
        latency_median_s=float(np.median(latencies)) if latencies else None,
        latency_p95_s=float(np.percentile(latencies, 95)) if latencies else None,
        failed_call_s=sum(result.failed_call_s for result in results),
        calls_per_case=len(responses) / len(results) if results else 0.0,
        output_tokens_mean=statistics.fmean(eval_counts) if eval_counts else None,
        tokens_per_s=sum(count for count, _ in durations) / total_seconds
        if total_seconds
        else None,
        load_time_s=load_time_s,
        loaded_size_bytes=loaded_size_bytes,
        loaded_vram_bytes=loaded_vram_bytes,
        load=load,
    )


def _percent(value: float) -> str:
    return f"{100 * value:.0f} %"


def _number(value: float | None, digits: int = 1, suffix: str = "") -> str:
    return "-" if value is None else f"{value:.{digits}f}{suffix}"


def _gib(value: int | None) -> str:
    return "-" if value is None else f"{value / 2**30:.2f}"


def quality_table(rows: Sequence[ModelMetrics], *, with_latency: bool = False) -> str:
    """Format checker metrics, including latency in the historical free-text table."""
    quality = [
        "| Model / mode | Cases | Schema-valid (1st try / final) | No detected violation, "
        "first draft | Accepted after retry | Rejected / invalid / error / replay miss "
        "| Violations per first draft (invented / misattributed / inexact / unbound / restated) "
        "| Completeness (drafts / accepted) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    if with_latency:
        quality[0] += " Latency median / p95 (s) |"
        quality[1] += " ---: |"
    for row in rows:
        v = row.violations_per_report
        quality.append(
            f"| {row.label} | {row.cases} | {_percent(row.schema_valid_first)} / "
            f"{_percent(row.schema_valid)} | {_percent(row.faithful_initial)} | "
            f"{_percent(row.faithful_final)} | {row.rejected} / {row.invalid} / {row.errors} / "
            f"{row.replay_misses} | {v['invented']:.2f} / {v['misattributed']:.2f} / "
            f"{v['inexact']:.2f} / {v['unbound']:.2f} / {v['restated']:.2f} | "
            f"{_number(row.completeness_mean, 2)} / "
            f"{_number(row.completeness_accepted_mean, 2)} |"
        )
        if with_latency:
            median = _number(row.latency_median_s)
            p95 = _number(row.latency_p95_s)
            quality[-1] += f" {median} / {p95} |"
    return "\n".join(quality) + "\n"


def metrics_table(rows: Sequence[ModelMetrics], *, with_vram: bool = True) -> str:
    """Two Markdown tables: quality and resources."""
    vram_header = "| Ollama-reported model VRAM (GiB) " if with_vram else ""
    vram_divider = "---: | " if with_vram else ""
    resources = [
        "| Model / mode | Latency per case, median / p95 (s) | Calls per case | Output tokens "
        f"per call | Tokens/s | Load time (s) | Ollama model size (GiB) {vram_header}"
        "| Peak runner RSS (GiB) "
        "| System CPU mean / max |",
        f"| --- | ---: | ---: | ---: | ---: | ---: | ---: | {vram_divider}---: | ---: |",
    ]
    for row in rows:
        backfilled = row.backfilled
        load: LoadSummary | PublishedTableMetrics | None = row.load
        if backfilled is not None and (
            backfilled.cpu_mean_percent is not None or backfilled.cpu_max_percent is not None
        ):
            load = backfilled
        cpu = (
            f"{_number(load.cpu_mean_percent, 0, ' %')} / {_number(load.cpu_max_percent, 0, ' %')}"
            if load is not None
            else "-"
        )
        rss = _gib(row.load.ollama_rss_peak_bytes) if row.load is not None else "-"
        size = _gib(row.loaded_size_bytes)
        load_time = row.load_time_s
        median = row.latency_median_s
        p95 = row.latency_p95_s
        if backfilled is not None:
            rss = _number(backfilled.runner_rss_gib, 2)
            size = _number(backfilled.model_size_gib, 2)
            load_time = backfilled.load_time_s
            if row.mode is None:
                median, p95 = backfilled.latency_median_s, backfilled.latency_p95_s
        vram = f"{_gib(row.loaded_vram_bytes)} | " if with_vram else ""
        digits = 3 if row.model == TEMPLATE_ROW else 1
        resources.append(
            f"| {row.label} | {_number(median, digits)} / "
            f"{_number(p95, digits)} | {row.calls_per_case:.2f} | "
            f"{_number(row.output_tokens_mean, 0)} | {_number(row.tokens_per_s, 1)} | "
            f"{_number(load_time, 1)} | {size} | "
            f"{vram}{rss} | {cpu} |"
        )
    return quality_table(rows) + "\n" + "\n".join(resources) + "\n"


# Reference categorical palette (dataviz skill), fixed order per model; neutral baseline.
_SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")
_BASELINE = "#8c8c8c"
_TEXT = "#191919"
_MUTED = "#666666"
_GRID = "#e6e6e6"


def save_figure(
    rows: Sequence[ModelMetrics], path: Path, *, subtitle: str, cpu_only: bool = False
) -> Path:
    """Rates per model and mode (left) and latency (right); two panels, no dual axis.

    Colour identifies the model; the free-text mode is hatched, the narrative mode solid.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    llm_rows = [row for row in rows if row.model != TEMPLATE_ROW]
    models = list(dict.fromkeys(row.model for row in llm_rows))
    colour = {model: _SERIES[index % len(_SERIES)] for index, model in enumerate(models)}
    metrics: list[tuple[str, Callable[[ModelMetrics], float]]] = [
        ("Schema-valid", lambda row: row.schema_valid),
        ("No detected\nviolation (1st)", lambda row: row.faithful_initial),
        ("Accepted\nafter retry", lambda row: row.faithful_final),
        ("Completeness\n(mean)", lambda row: row.completeness_mean or 0.0),
    ]
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [2.4, 1]}
    )
    width = 0.84 / max(len(llm_rows), 1)
    positions = np.arange(len(metrics))
    for index, row in enumerate(llm_rows):
        values = [100 * getter(row) for _, getter in metrics]
        offsets = positions - 0.42 + width * (index + 0.5)
        left.bar(
            offsets,
            values,
            width * 0.88,
            color=colour[row.model] if row.mode != "free" else "white",
            edgecolor=colour[row.model],
            hatch="////" if row.mode == "free" else None,
            linewidth=1,
            label=row.label,
            zorder=2,
        )
        if len(llm_rows) <= 6:
            for x, value in zip(offsets, values, strict=True):
                left.text(x, value + 1.5, f"{value:.0f}", ha="center", fontsize=6.5, color=_TEXT)
    left.axhline(100, color=_BASELINE, linewidth=1, linestyle="--", zorder=1, label=TEMPLATE_ROW)
    left.set_xticks(positions, [label for label, _ in metrics], fontsize=9, color=_TEXT)
    left.set_ylim(0, 112)
    left.set_ylabel("% of cases (completeness: mean score x 100)", fontsize=9, color=_MUTED)
    left.set_title("Checker results per model and mode", fontsize=11, color=_TEXT, loc="left")
    left.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.13), ncol=4)

    medians = [row.latency_median_s or 0.0 for row in llm_rows]
    p95 = [row.latency_p95_s or 0.0 for row in llm_rows]
    ys = np.arange(len(llm_rows))
    for y, row, median, high in zip(ys, llm_rows, medians, p95, strict=True):
        tone = colour[row.model]
        right.plot([median, high], [y, y], color=tone, linewidth=2, zorder=2)
        face = "white" if row.mode == "free" else tone
        right.plot(median, y, "o", color=tone, markerfacecolor=face, markersize=8, zorder=3)
        right.plot(high, y, "|", color=tone, markersize=12, markeredgewidth=2, zorder=3)
        right.text(
            high * 1.03, y, f"{median:.0f} s / {high:.0f} s", fontsize=8, color=_TEXT, va="center"
        )
    right.set_yticks(ys, [row.label for row in llm_rows], fontsize=8, color=_TEXT)
    right.set_ylim(-0.6, len(llm_rows) - 0.4)
    right.set_xlim(0, max(p95, default=1) * 1.6)
    right.invert_yaxis()
    right.set_xlabel("seconds per case, median / p95 (all calls)", fontsize=9, color=_MUTED)
    title = "Latency per case (CPU)" if cpu_only else "Latency per case"
    right.set_title(title, fontsize=11, color=_TEXT, loc="left")

    for axis in (left, right):
        axis.grid(axis="y" if axis is left else "x", color=_GRID, linewidth=0.8, zorder=0)
        axis.set_axisbelow(True)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            axis.spines[side].set_color(_GRID)
        axis.tick_params(colors=_MUTED, labelsize=8)
    figure.text(0.01, 0.015, subtitle, fontsize=8, color=_MUTED, ha="left")
    figure.tight_layout(rect=(0, 0.05, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, facecolor="white")
    plt.close(figure)
    return path
