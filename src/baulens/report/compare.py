"""Run every evaluation case through every model and generation mode and summarise the results.

``baulens report compare --source replay`` re-scores recorded replies and restores the
measurements needed to reproduce a complete published comparison. A live run evaluates each
configured mode and unloads each model before loading the next. Raw results go under the
configured artifacts directory. Only a complete recording can update the page and figure.

Each (model, mode) run writes its results, metrics and a manifest as soon as it finishes.
``--resume <run dir>`` reuses a run only if its manifest matches the current model, mode,
prompt version, checker version, decoding options and the exact input digests of all cases;
anything else is re-run.
"""

import platform
import re
import time
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory, gettempdir
from typing import Any

import psutil  # type: ignore[import-untyped]  # no stubs in the locked dev group
from filelock import FileLock
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from baulens.config import ReportConfig
from baulens.paths import project_path
from baulens.report.clients import GenerationOptions, LLMClient, LLMError, OllamaClient
from baulens.report.completeness import check_completeness
from baulens.report.facts import build_facts
from baulens.report.faithfulness import CHECKER_VERSION
from baulens.report.generate import (
    facts_check,
    generate_report,
    generate_template,
    generation_options,
    input_sha256,
    prompt_for,
)
from baulens.report.labelled import evaluate_labelled, labelled_summary
from baulens.report.metrics import (
    TEMPLATE_ROW,
    ModelMetrics,
    compute_metrics,
    metrics_table,
    quality_table,
    save_figure,
)
from baulens.report.monitor import LoadMonitor
from baulens.report.narrative import COMPARISON_NARRATIVE_CHECKER
from baulens.report.prompting import ChatMessage
from baulens.report.publication import commit_publication
from baulens.report.replay import (
    RecordingClient,
    ReplayRecord,
    merge_records,
    replay_path,
)
from baulens.report.schemas import LLMResponse, Mode, ReportResult, Source
from baulens.schemas import InspectionInput

DOC_BEGIN = "<!-- compare:begin -->"
DOC_END = "<!-- compare:end -->"
FIGURE_NAME = "model_comparison.png"
RECORDING_MANIFEST = "comparison.json"
SHARED_LOAD_PERCENT = 25.0
MAX_CONSECUTIVE_ERRORS = 3
Progress = Callable[[str], None]


class RunManifest(BaseModel):
    """What a (model, mode) result file was produced from; checked before any reuse."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str
    mode: Mode
    source: Source
    prompt_version: str
    checker_version: str
    options: dict[str, float | int | str]
    inputs: dict[str, str]


class RunInfo(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    started_at: str
    finished_at: str
    prompt_versions: dict[Mode, str]
    checker_version: str
    cases: int
    source: Source
    ollama_version: str | None
    machine: str
    logical_cpus: int | None
    memory_gib: float
    cpu_before_percent: float
    reused: list[str] = Field(default_factory=list)
    options: dict[str, float | int | str]


class ComparisonRun(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    info: RunInfo
    metrics: list[ModelMetrics]
    run_dir: str
    recording_info: RunInfo | None = None


class RecordedComparison(BaseModel):
    """Live measurements and provenance tied to a complete set of recorded replies."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    info: RunInfo
    metrics: list[ModelMetrics]
    inputs: dict[str, str]
    reply_digests: dict[str, str]
    legacy_laptop: bool = False

    def restore(
        self, run: ComparisonRun, config: ReportConfig, cases: Sequence[InspectionInput]
    ) -> ComparisonRun | None:
        """Restore measurements only after the protocol, inputs and replay results match."""
        if (
            self.info.checker_version != run.info.checker_version
            or self.info.prompt_versions != run.info.prompt_versions
            or self.info.options != run.info.options
            or self.inputs != _input_digests(cases)
            or self.reply_digests != _reply_digests(config)
            or len(self.metrics) != len(run.metrics)
        ):
            return None
        rows = []
        for row, recorded in zip(run.metrics, self.metrics, strict=True):
            resources: dict[str, object] = {
                "load_time_s": recorded.load_time_s,
                "loaded_size_bytes": recorded.loaded_size_bytes,
                "loaded_vram_bytes": recorded.loaded_vram_bytes,
                "load": recorded.load,
                "backfilled": recorded.backfilled,
            }
            if row.mode is None:
                resources.update(
                    latency_median_s=recorded.latency_median_s,
                    latency_p95_s=recorded.latency_p95_s,
                )
            restored = row.model_copy(update=resources)
            if restored != recorded:
                return None
            rows.append(restored)
        return run.model_copy(update={"recording_info": self.info, "metrics": rows})


def _input_digests(cases: Sequence[InspectionInput]) -> dict[str, str]:
    return {case.case_id: input_sha256(case) for case in cases}


def _reply_digests(config: ReportConfig) -> dict[str, str]:
    directory = project_path(config.replay_dir)
    return {
        model: sha256(path.read_bytes()).hexdigest()
        for model in config.models
        if (path := replay_path(directory, model)).is_file()
    }


def _record_comparison(
    run: ComparisonRun,
    config: ReportConfig,
    cases: Sequence[InspectionInput],
    records: dict[str, list[ReplayRecord]],
    *,
    staging: Path,
    files: dict[Path, Path],
    prior: RecordedComparison | None,
    complete: bool,
    progress: Progress,
) -> RecordedComparison | None:
    directory = project_path(config.replay_dir)
    legacy = prior is not None and prior.legacy_laptop
    prompt_modes: dict[str, set[Mode]] = {}
    versions = [run.info.prompt_versions]
    if prior is not None:
        versions.append(prior.info.prompt_versions)
    for by_mode in versions:
        for mode, version in by_mode.items():
            prompt_modes.setdefault(version, set()).add(mode)
    destination = directory
    if prior is not None and not complete:
        destination = Path(run.run_dir) / "replays"
        progress(f"Staging updated replay copies for {destination}")
    staged_replies = {}
    for model, replies in records.items():
        staged = replay_path(staging / "replays", model)
        merge_records(
            staged, replies, previous=replay_path(directory, model), prompt_modes=prompt_modes
        )
        files[replay_path(destination, model)] = staged
        staged_replies[model] = sha256(staged.read_bytes()).hexdigest()
    if not complete:
        return None
    manifest = RecordedComparison(
        info=run.info,
        metrics=run.metrics,
        inputs=_input_digests(cases),
        reply_digests=staged_replies,
        legacy_laptop=legacy,
    )
    staged = staging / RECORDING_MANIFEST
    _write_json(staged, manifest)
    files[directory / RECORDING_MANIFEST] = staged
    return manifest


def _write_json(path: Path, model: BaseModel) -> None:
    path.write_text(model.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n")


class _UnavailableClient:
    """Stands in for a model whose service failed repeatedly; every call raises."""

    def __init__(self, model: str, reason: str) -> None:
        self._model = model
        self._reason = reason

    @property
    def model(self) -> str:
        return self._model

    @property
    def source(self) -> Source:
        return "live"

    def generate(
        self,
        messages: Sequence[ChatMessage],
        schema: dict[str, Any],
        options: GenerationOptions,
    ) -> LLMResponse:
        raise LLMError(self._reason)


def _stem(model: str, mode: Mode) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", f"{model}__{mode}")


def results_path(run_dir: Path, model: str, mode: Mode) -> Path:
    return run_dir / f"results_{_stem(model, mode)}.jsonl"


def metrics_path(run_dir: Path, model: str, mode: Mode) -> Path:
    return run_dir / f"metrics_{_stem(model, mode)}.json"


def manifest_path(run_dir: Path, model: str, mode: Mode) -> Path:
    return run_dir / f"manifest_{_stem(model, mode)}.json"


def _options(config: ReportConfig) -> dict[str, float | int | str]:
    return {
        **generation_options(config).model_dump(),
        "crack_near_threshold_logit_delta": config.crack_near_threshold_logit_delta,
        "max_schema_retries": config.max_schema_retries,
        "max_correction_retries": config.max_correction_retries,
    }


def manifest_for(
    model: str,
    mode: Mode,
    cases: Sequence[InspectionInput],
    config: ReportConfig,
    source: Source = "live",
) -> RunManifest:
    return RunManifest(
        model=model,
        mode=mode,
        source=source,
        prompt_version=prompt_for(config, mode).prompt_version,
        checker_version=CHECKER_VERSION,
        options=_options(config),
        inputs=_input_digests(cases),
    )


def _write_results(path: Path, results: Sequence[ReportResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for result in results:
            handle.write(result.model_dump_json() + "\n")


def load_results(path: Path) -> list[ReportResult]:
    with path.open(encoding="utf-8") as handle:
        return [ReportResult.model_validate_json(line) for line in handle if line.strip()]


def run_mode(
    model: str,
    mode: Mode,
    cases: Sequence[InspectionInput],
    client: LLMClient,
    config: ReportConfig,
    *,
    run_dir: Path,
    load_time_s: float | None,
    progress: Progress,
) -> tuple[ModelMetrics, list[ReplayRecord], bool]:
    """Run all cases with one model in one mode; return metrics, replay records, clean flag."""
    active: LLMClient = client
    recorder = RecordingClient(active, mode=mode)
    results: list[ReportResult] = []
    sizes: list[int] = []
    reported_vram_sizes: list[int] = []
    consecutive_errors = 0
    out_path = results_path(run_dir, model, mode)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with LoadMonitor() as monitor, out_path.open("w", encoding="utf-8", newline="\n") as out:
        for index, case in enumerate(cases, start=1):
            # The published comparison is scored with narrative checker v4 (ADR 0008).
            result = generate_report(
                case,
                recorder,
                config,
                narrative_source="llm",
                mode=mode,
                narrative_checker=COMPARISON_NARRATIVE_CHECKER,
            )
            results.append(result)
            out.write(result.model_dump_json() + "\n")
            out.flush()
            consecutive_errors = consecutive_errors + 1 if result.status == "error" else 0
            if consecutive_errors == MAX_CONSECUTIVE_ERRORS:
                progress(f"{model}/{mode}: {consecutive_errors} consecutive errors, skipping")
                active = _UnavailableClient(model, "skipped after repeated service errors")
                recorder = RecordingClient(active, mode=mode)
            if isinstance(client, OllamaClient):
                size, vram = client.loaded_memory_bytes()
                if size is not None:
                    sizes.append(size)
                if vram is not None:
                    reported_vram_sizes.append(vram)
            first = result.initial_faithfulness
            progress(
                f"{model}/{mode} {index}/{len(cases)} {case.case_id}: {result.status} "
                f"(first-draft violations {len(first.violations) if first else '-'}, "
                f"{result.latency_s:.0f} s)"
            )
    metrics = compute_metrics(
        model,
        results,
        mode=mode,
        load=monitor.summary(),
        load_time_s=load_time_s,
        loaded_size_bytes=max(sizes) if sizes else None,
        loaded_vram_bytes=max(reported_vram_sizes) if reported_vram_sizes else None,
    )
    clean = not any(result.status in {"error", "replay_miss"} for result in results)
    metrics_path(run_dir, model, mode).write_text(
        metrics.model_dump_json(indent=2), encoding="utf-8"
    )
    if clean:
        manifest = manifest_for(model, mode, cases, config, client.source)
        manifest_path(run_dir, model, mode).write_text(
            manifest.model_dump_json(indent=2), encoding="utf-8"
        )
    return metrics, recorder.records, clean


def rescore(
    results: Sequence[ReportResult], cases: Sequence[InspectionInput]
) -> list[ReportResult]:
    """Recompute completeness of stored drafts with the current rules (no model calls)."""
    by_id = {case.case_id: case for case in cases}
    rescored = []
    for result in results:
        case = by_id[result.case_id]
        if result.candidate is not None and result.faithfulness is not None:
            sheet = build_facts(case)
            stated = facts_check(
                result.candidate.draft, result.faithfulness, sheet, result.mode or "free"
            )
            completeness = check_completeness(result.candidate, stated, sheet)
            result = result.model_copy(update={"completeness": completeness})
        rescored.append(result)
    return rescored


def reusable(
    run_dir: Path,
    model: str,
    mode: Mode,
    cases: Sequence[InspectionInput],
    config: ReportConfig,
    source: Source = "live",
) -> tuple[ModelMetrics | None, str]:
    """Metrics of an earlier (model, mode) run if it is provably the same run, else a reason."""
    path, saved = results_path(run_dir, model, mode), manifest_path(run_dir, model, mode)
    if not path.exists() or not saved.exists():
        return None, "no complete earlier run"
    try:
        manifest = RunManifest.model_validate_json(saved.read_text(encoding="utf-8"))
        results = load_results(path)
    except (ValidationError, ValueError) as error:
        return None, f"unreadable earlier run ({error.__class__.__name__})"
    expected = manifest_for(model, mode, cases, config, source)
    fields = ("model", "mode", "source", "prompt_version", "checker_version", "options", "inputs")
    for field in fields:
        if getattr(manifest, field) != getattr(expected, field):
            return None, f"{field} differs from the earlier run"
    if {result.case_id: result.input_sha256 for result in results} != expected.inputs:
        return None, "stored results do not match the current inputs"
    if any(result.source != source or result.model != model for result in results):
        return None, "stored results come from another source or model"
    if any(result.status in {"error", "replay_miss"} for result in results):
        return None, "stored results contain errors or replay misses"
    results = rescore(results, cases)
    _write_results(path, results)
    previous = metrics_path(run_dir, model, mode)
    saved_metrics = (
        ModelMetrics.model_validate_json(previous.read_text(encoding="utf-8"))
        if previous.exists()
        else None
    )
    metrics = compute_metrics(
        model,
        results,
        mode=mode,
        load=saved_metrics.load if saved_metrics else None,
        load_time_s=saved_metrics.load_time_s if saved_metrics else None,
        loaded_size_bytes=saved_metrics.loaded_size_bytes if saved_metrics else None,
        loaded_vram_bytes=saved_metrics.loaded_vram_bytes if saved_metrics else None,
    )
    previous.write_text(metrics.model_dump_json(indent=2), encoding="utf-8")
    return metrics, "reused"


def run_template(
    cases: Sequence[InspectionInput], config: ReportConfig, *, run_dir: Path, measure: bool
) -> ModelMetrics:
    results = []
    for case in cases:
        started = time.perf_counter() if measure else 0
        result = generate_template(case, config=config)
        elapsed = time.perf_counter() - started if measure else 0
        results.append(result.model_copy(update={"latency_s": elapsed}))
    _write_results(run_dir / "results_template.jsonl", results)
    metrics = compute_metrics(TEMPLATE_ROW, results, baseline=True)
    if not measure:
        return metrics.model_copy(update={"latency_median_s": None, "latency_p95_s": None})
    return metrics


def _destination_lock(path: Path) -> FileLock:
    key = sha256(str(path.resolve()).encode("utf-8")).hexdigest()
    return FileLock(Path(gettempdir()) / f"baulens-report-{key}.lock")


def _render_results_doc(path: Path, blocks: dict[str | None, str]) -> str | None:
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8")
    for section, block in blocks.items():
        begin = DOC_BEGIN if section is None else f"<!-- compare:{section}:begin -->"
        end = DOC_END if section is None else f"<!-- compare:{section}:end -->"
        pattern = re.compile(re.escape(begin) + r".*?" + re.escape(end), re.DOTALL)
        matches = list(pattern.finditer(text))
        if len(matches) != 1:
            return None
        start, stop = matches[0].span()
        text = f"{text[:start]}{begin}\n{block.strip()}\n{end}{text[stop:]}"
    return text


def summary_block(run: ComparisonRun, *, with_vram: bool = True) -> str:
    info = run.info
    prompts = ", ".join(f"{mode} `{version}`" for mode, version in info.prompt_versions.items())
    notes = [
        f"_Generated by `baulens report compare` on {info.finished_at[:10]}: {info.cases} cases, "
        f"prompts {prompts}, checker v{info.checker_version}, Ollama "
        f"{info.ollama_version or 'n/a'}, {info.machine}, {info.logical_cpus} logical CPUs, "
        f"{info.memory_gib:.0f} GiB RAM, system CPU load {info.cpu_before_percent:.0f} % "
        "before this invocation"
    ]
    if info.cpu_before_percent >= SHARED_LOAD_PERCENT:
        notes.append("measured under shared load, so latencies are pessimistic")
    if info.source == "replay":
        if run.recording_info is not None:
            notes.append(f"using measurements from {run.recording_info.finished_at[:10]}")
        else:
            notes.append("re-scored from recorded replies without a matching measurement archive")
    if info.reused:
        notes.append(
            "results of "
            + ", ".join(info.reused)
            + " come from earlier invocations into the same run directory and were reused "
            "after manifest validation (inputs, prompts, checker, options); resource columns "
            "were measured during those invocations"
        )
    return "; ".join(notes) + "._\n\n" + metrics_table(run.metrics, with_vram=with_vram)


def _stage_publication(
    run: ComparisonRun,
    config: ReportConfig,
    *,
    labels: str,
    legacy_laptop: bool,
    staging: Path,
    files: dict[Path, Path],
    progress: Progress,
) -> bool:
    plotted = run.metrics
    blocks = {config.results_section: summary_block(run) + labels}
    info = run.info
    subtitle = (
        f"{info.cases} synthetic cases · checker v{info.checker_version} · temperature "
        f"{config.temperature}, seed {config.seed}"
    )
    if legacy_laptop:
        plotted = [row for row in run.metrics if row.mode != "free"]
        narrative_info = info.model_copy(
            update={"prompt_versions": {"narrative": info.prompt_versions["narrative"]}}
        )
        narrative = run.model_copy(update={"info": narrative_info, "metrics": plotted})
        blocks[config.results_section] = summary_block(narrative, with_vram=False) + labels
        blocks["laptop-free"] = quality_table(
            [row for row in run.metrics if row.mode == "free"], with_latency=True
        )
        subtitle = (
            f"{info.cases} synthetic cases · checker detections, not proofs · "
            f"temperature {config.temperature}, seed {config.seed} · CPU only"
        )
    if info.cpu_before_percent >= SHARED_LOAD_PERCENT:
        subtitle += ", measured under shared load"
    if config.results_doc is not None:
        path = project_path(config.results_doc)
        text = _render_results_doc(path, blocks)
        if text is None:
            progress(f"markers not found in {config.results_doc}; table only in {run.run_dir}")
            return False
        staged_page = staging / "results.md"
        staged_page.write_text(text, encoding="utf-8", newline="\n")
        files[path] = staged_page
    if config.figures_dir is not None:
        staged_figure = staging / FIGURE_NAME
        save_figure(plotted, staged_figure, subtitle=subtitle, cpu_only=legacy_laptop)
        files[project_path(config.figures_dir) / FIGURE_NAME] = staged_figure
    return True


def run_comparison(
    config: ReportConfig,
    cases: Sequence[InspectionInput],
    *,
    models: Sequence[str] | None = None,
    partial: bool = False,
    client_factory: Callable[[str], LLMClient],
    ollama_version: str | None = None,
    record_replays: bool = True,
    source: Source = "live",
    resume_dir: Path | None = None,
    progress: Progress = lambda _: None,
) -> ComparisonRun:
    started = datetime.now(UTC)
    run_dir = resume_dir or (
        project_path(config.artifacts_dir) / "runs" / started.strftime("%Y%m%dT%H%M%SZ")
    )
    with TemporaryDirectory(prefix="baulens-comparison-") as directory:
        staging = Path(directory)
        staged_run = staging / "run"
        staged_run.mkdir()
        cpu_before = float(psutil.cpu_percent(interval=2))
        rows: list[ModelMetrics] = []
        reused: list[str] = []
        pending_records: dict[str, list[ReplayRecord]] = {}
        failed = False
        partial = partial or set(models or config.models) != set(config.models)
        for model in models or config.models:
            client: LLMClient | None = None
            load_time_s: float | None = None
            records: list[ReplayRecord] = []
            for mode in config.compare_modes:
                if resume_dir is not None:
                    for path_for in (results_path, metrics_path, manifest_path):
                        saved = path_for(run_dir, model, mode)
                        if saved.is_file():
                            copy2(saved, staged_run / saved.name)
                    previous, reason = reusable(staged_run, model, mode, cases, config, source)
                    if previous is not None:
                        progress(f"{model}/{mode}: reusing results from {run_dir}")
                        rows.append(previous)
                        reused.append(f"{model} / {mode}")
                        continue
                    progress(f"{model}/{mode}: not reusable ({reason}), running")
                if client is None:
                    client = client_factory(model)
                    if isinstance(client, OllamaClient):
                        try:
                            load_time_s = client.load()
                        except LLMError as error:
                            progress(f"{model}: could not load the model: {error}")
                            client.close()
                            client = _UnavailableClient(
                                model, f"model could not be loaded: {error}"
                            )
                progress(f"running {model}/{mode} on {len(cases)} cases")
                metrics, mode_records, clean = run_mode(
                    model,
                    mode,
                    cases,
                    client,
                    config,
                    run_dir=staged_run,
                    load_time_s=load_time_s,
                    progress=progress,
                )
                rows.append(metrics)
                records += mode_records
                failed = failed or not clean
            if isinstance(client, OllamaClient):
                try:
                    client.unload()
                except LLMError as error:
                    progress(f"{model}: unload failed: {error}")
                    failed = True
                client.close()
            if records:
                pending_records[model] = records
        rows.append(run_template(cases, config, run_dir=staged_run, measure=source != "replay"))
        info = RunInfo(
            started_at=started.isoformat(timespec="seconds"),
            finished_at=datetime.now(UTC).isoformat(timespec="seconds"),
            prompt_versions={
                mode: prompt_for(config, mode).prompt_version for mode in config.compare_modes
            },
            checker_version=CHECKER_VERSION,
            cases=len(cases),
            source=source,
            ollama_version=ollama_version,
            machine=(
                f"{platform.system()} {platform.release()}, {platform.processor() or 'CPU n/a'}"
            ),
            logical_cpus=psutil.cpu_count(),
            memory_gib=psutil.virtual_memory().total / 2**30,
            cpu_before_percent=cpu_before,
            reused=reused,
            options=_options(config),
        )
        run = ComparisonRun(info=info, metrics=rows, run_dir=str(run_dir))
        complete = not partial and not failed and not reused
        return _finish_comparison(
            run,
            config,
            cases,
            staging,
            staged_run,
            pending_records,
            record_replays=record_replays and not failed,
            complete=complete,
            failed=failed,
            partial=partial,
            progress=progress,
        )


def _finish_comparison(
    run: ComparisonRun,
    config: ReportConfig,
    cases: Sequence[InspectionInput],
    staging: Path,
    staged_run: Path,
    records: dict[str, list[ReplayRecord]],
    *,
    record_replays: bool,
    complete: bool,
    failed: bool,
    partial: bool,
    progress: Progress,
) -> ComparisonRun:
    directory = project_path(config.replay_dir)
    recorded_path = directory / RECORDING_MANIFEST
    files: dict[Path, Path] = {}
    with ExitStack() as locks:
        locks.enter_context(_destination_lock(directory))
        prior = (
            RecordedComparison.model_validate_json(recorded_path.read_bytes())
            if recorded_path.is_file()
            else None
        )
        publication = None
        if run.info.source == "live" and record_replays and records:
            publication = _record_comparison(
                run,
                config,
                cases,
                records,
                staging=staging,
                files=files,
                prior=prior,
                complete=complete and set(records) == set(config.models),
                progress=progress,
            )
        elif (
            run.info.source == "replay"
            and complete
            and prior is not None
            and (restored := prior.restore(run, config, cases)) is not None
        ):
            run = restored
            publication = prior
        labelled = project_path(config.labelled_path) if config.labelled_path is not None else None
        labelled_rows = evaluate_labelled(labelled, cases) if labelled and labelled.exists() else []
        labels = ""
        if labelled_rows:
            labels = (
                "\nChecker on the hand-labelled sentences of "
                "[`labelled_sentences.yaml`](../../data/report_cases/labelled_sentences.yaml):\n\n"
                + labelled_summary(labelled_rows)
            )
        _write_json(staged_run / "summary.json", run)
        (staged_run / "summary.md").write_text(
            summary_block(run) + labels, encoding="utf-8", newline="\n"
        )
        files.update(
            (Path(run.run_dir) / path.name, path) for path in staged_run.iterdir() if path.is_file()
        )
        published = False
        if config.results_doc is not None or config.figures_dir is not None:
            if publication is not None:
                if config.results_doc is not None:
                    locks.enter_context(_destination_lock(project_path(config.results_doc)))
                published = _stage_publication(
                    run.model_copy(update={"info": publication.info}),
                    config,
                    labels=labels,
                    legacy_laptop=publication.legacy_laptop,
                    staging=staging,
                    files=files,
                    progress=progress,
                )
            elif not (failed or partial):
                progress(
                    "No matching complete recording. Published outputs left unchanged: "
                    f"{run.run_dir}"
                )
        commit_publication(files)
    if failed or partial:
        reason = "failed run" if failed else "partial selection"
        progress(f"Published outputs left unchanged ({reason}). Run artifacts: {run.run_dir}")
    if published:
        progress("Published the complete comparison.")
    return run
