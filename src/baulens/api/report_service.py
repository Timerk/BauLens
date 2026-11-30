"""Adapter between the API and the report generator (:mod:`baulens.report`).

The routes only know :class:`ReportService` and the API-owned envelopes in
:mod:`baulens.api.models`, so the dashboard does not depend on the report module's internal
result types.

Delivery policy (see ``docs/results/report.md`` and ADR 0004):

- Every report's findings are rendered by code from the input.
- ``source="template"`` (default) delivers the template narrative; no model is called.
- ``source="live"`` and ``source="replay"`` opt into the **experimental** LLM narrative
  (``narrative_source="llm"``). The report module checks it for numbers and findings and
  delivers the template narrative instead if the check fails, the model errs or no
  recording exists. The free-text mode is evaluation-only and never used here.

Isolation and limits:

- Replay: each request gets its own :class:`~baulens.report.replay.ReplayClient` built from
  records loaded once at startup, so concurrent requests cannot interleave case contexts.
- Live: at most ``live_max_concurrent`` generations run at once (others get 429, so they do
  not queue in the inference threadpool), and a :class:`DeadlineClient` caps the total time of
  one report's model calls, including retries, at ``live_deadline_s``.
"""

import logging
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from baulens.api.models import (
    ComponentStatus,
    NarrativeCheck,
    NumberVerdict,
    RecordedCase,
    ReportRequest,
    ReportResponse,
    ReportSection,
    SectionOrigin,
)
from baulens.config import ApiConfig, ReportConfig, Settings, load_config
from baulens.paths import project_path
from baulens.report.cases import load_cases
from baulens.report.clients import GenerationOptions, LLMClient, LLMError, OllamaClient
from baulens.report.facts import build_facts
from baulens.report.faithfulness import check_sections
from baulens.report.generate import generate_report, input_sha256
from baulens.report.narrative import check_narrative
from baulens.report.prompting import ChatMessage, load_prompt
from baulens.report.replay import ReplayClient, ReplayRecord, load_records, replay_path
from baulens.report.schemas import (
    FACT_SECTIONS,
    NARRATIVE_SECTIONS,
    SECTION_TITLES,
    FaithfulnessResult,
    LLMResponse,
    ReportResult,
    Source,
)
from baulens.schemas import InspectionInput

logger = logging.getLogger(__name__)


class ReportUnavailableError(RuntimeError):
    """The report generator (or the requested source) cannot serve this request."""


class ReportBusyError(RuntimeError):
    """All live-generation slots are taken; the client should retry later (HTTP 429)."""


class ReportRequestError(ValueError):
    """The request names something the service does not offer (HTTP 422)."""


class ReportService(Protocol):
    def status(self) -> ComponentStatus: ...

    def recorded_cases(self) -> list[RecordedCase]:
        """Cases with a recorded experimental narrative, the inputs ``replay`` can serve."""
        ...

    def generate(self, request: ReportRequest) -> ReportResponse:
        """Blocking; a live narrative takes tens of seconds on a CPU."""
        ...


class UnavailableReportService:
    def __init__(self, detail: str) -> None:
        self._detail = detail

    def status(self) -> ComponentStatus:
        return ComponentStatus(ready=False, detail=self._detail)

    def recorded_cases(self) -> list[RecordedCase]:
        raise ReportUnavailableError(self._detail)

    def generate(self, request: ReportRequest) -> ReportResponse:
        raise ReportUnavailableError(self._detail)


class DeadlineClient:
    """Wraps a client so that one report's calls, retries included, end by a deadline.

    A call that would start after the deadline raises :class:`LLMError`, which the report
    module turns into the template narrative with status ``error``. The wrapped client's own
    timeout should not exceed the deadline, so the worst case is one call past it.
    """

    def __init__(self, inner: LLMClient, deadline_s: float) -> None:
        self._inner = inner
        self._deadline = time.monotonic() + deadline_s

    @property
    def model(self) -> str:
        return self._inner.model

    @property
    def source(self) -> Source:
        return self._inner.source

    def generate(
        self,
        messages: Sequence[ChatMessage],
        schema: dict[str, Any],
        options: GenerationOptions,
    ) -> LLMResponse:
        if time.monotonic() >= self._deadline:
            raise LLMError("report deadline reached before the next model call")
        return self._inner.generate(messages, schema, options)


LiveClientFactory = Callable[[str, float], LLMClient]
"""(model, per-call timeout in s) -> client."""


def _verdicts(result: FaithfulnessResult | None, *, violations_only: bool) -> list[NumberVerdict]:
    if result is None:
        return []
    checks = result.violations if violations_only else result.checks
    return [
        NumberVerdict(
            section=check.section,
            start=check.start,
            end=check.end,
            text=check.text,
            status=check.status,
            reason=check.reason,
            matched_fields=list(check.matched_fields),
        )
        for check in checks
    ]


_NARRATIVE_CHECK: dict[str, NarrativeCheck] = {
    "accepted": "passed",
    "rejected": "failed",
    "invalid": "no_output",
    "error": "no_output",
    "replay_miss": "no_output",
}


def to_response(
    request: ReportRequest, case: InspectionInput, result: ReportResult
) -> ReportResponse:
    """Map a report result to the API envelope; every check is recomputed on delivered text."""
    delivered = result.delivered
    sections = delivered.draft.sections()
    experimental = result.narrative_source == "llm_experimental"
    narrative_origin: SectionOrigin = "llm_experimental" if experimental else "template"
    sheet = build_facts(case)
    if experimental:
        facts = {name: text for name, text in sections.items() if name in FACT_SECTIONS}
        narrative = {name: text for name, text in sections.items() if name in NARRATIVE_SECTIONS}
        checks = _verdicts(check_sections(facts, sheet), violations_only=False)
        checks += _verdicts(check_narrative(narrative), violations_only=False)
    else:
        checks = _verdicts(check_sections(sections, sheet), violations_only=False)
    rejected = (
        _verdicts(result.faithfulness, violations_only=True)
        if result.fallback_used and result.candidate is not None
        else []
    )
    return ReportResponse(
        case_id=result.case_id,
        requested_source=request.source,
        narrative_source=result.narrative_source,
        experimental=experimental,
        replayed=experimental and result.source == "replay",
        narrative_check=(
            "not_run"
            if request.source == "template"
            else _NARRATIVE_CHECK.get(result.status, "no_output")
        ),
        status=result.status,
        model=result.model,
        prompt_version=result.prompt_version,
        sections=[
            ReportSection(
                name=name,
                title=SECTION_TITLES[name],
                text=text,
                origin="code" if name in FACT_SECTIONS else narrative_origin,
            )
            for name, text in sections.items()
        ],
        markdown=delivered.to_markdown(),
        disclaimer=delivered.disclaimer,
        provenance=delivered.provenance,
        checks=checks,
        rejected_violations=rejected,
        latency_s=result.latency_s,
        fallback_used=result.fallback_used,
        note=result.note,
    )


@dataclass(frozen=True)
class _Recordings:
    records: dict[str, list[ReplayRecord]]
    cases: list[RecordedCase]


def _load_recordings(config: ReportConfig) -> _Recordings:
    """Narrative-mode replay records per model and the recorded cases they cover."""
    version = load_prompt(config.narrative_prompt_template).prompt_version
    directory = project_path(config.replay_dir)
    records: dict[str, list[ReplayRecord]] = {}
    digests: dict[str, set[str]] = {}
    # The configured default model first, so clients can offer it as the preselection.
    ordered = sorted(config.models, key=lambda model: model != config.default_model)
    for model in ordered:
        path = replay_path(directory, model)
        if not path.exists():
            continue
        narrative = [r for r in load_records(path) if r.prompt_version == version]
        if narrative:
            records[model] = narrative
            digests[model] = {record.input_sha256 for record in narrative}
    cases_path = project_path(config.cases_path)
    cases = load_cases(cases_path) if cases_path.exists() else []
    recorded = []
    for case in cases:
        digest = input_sha256(case)
        models = [model for model, seen in digests.items() if digest in seen]
        if models:
            recorded.append(RecordedCase(case=case, models=models))
    return _Recordings(records, recorded)


class GeneratorReportService:
    """Serves reports through :func:`baulens.report.generate_report`."""

    def __init__(
        self,
        config: ReportConfig,
        *,
        live_factory: LiveClientFactory,
        live_max_concurrent: int,
        live_deadline_s: float,
    ) -> None:
        self._config = config
        self._recordings = _load_recordings(config)
        self._live_factory = live_factory
        self._live_slots = threading.BoundedSemaphore(live_max_concurrent)
        self._live_deadline_s = live_deadline_s

    def status(self) -> ComponentStatus:
        replays = sum(len(records) for records in self._recordings.records.values())
        return ComponentStatus(
            ready=True,
            detail=(
                f"template narrative by default; {len(self._recordings.cases)} recorded "
                f"cases ({replays} replay records) for the experimental LLM narrative"
            ),
            model_name="template",
            model_version=load_prompt(self._config.prompt_template).prompt_version,
        )

    def recorded_cases(self) -> list[RecordedCase]:
        return list(self._recordings.cases)

    def _model(self, request: ReportRequest) -> str:
        model = request.model or self._config.default_model
        if model not in self._config.models:
            raise ReportRequestError(
                f"unknown model {model!r}; available: {', '.join(self._config.models)}"
            )
        return model

    def generate(self, request: ReportRequest) -> ReportResponse:
        case = request.case
        if request.source == "template":
            result = generate_report(case, _NO_MODEL, self._config, narrative_source="template")
            return to_response(request, case, result)
        model = self._model(request)
        if request.source == "replay":
            # A fresh client per request: replay clients keep per-case state.
            client: LLMClient = ReplayClient(model, self._recordings.records.get(model, []))
            result = generate_report(
                case, client, self._config, narrative_source="llm", mode="narrative"
            )
            return to_response(request, case, result)
        if not self._live_slots.acquire(blocking=False):
            raise ReportBusyError("a live narrative is already being generated; retry later")
        try:
            deadline = self._live_deadline_s
            client = DeadlineClient(self._live_factory(model, deadline), deadline)
            result = generate_report(
                case, client, self._config, narrative_source="llm", mode="narrative"
            )
        finally:
            self._live_slots.release()
        return to_response(request, case, result)


class _NoModel:
    """Placeholder client for the template path, which never calls a model."""

    model = "template"
    source: Source = "template"

    def generate(
        self,
        messages: Sequence[ChatMessage],
        schema: dict[str, Any],
        options: GenerationOptions,
    ) -> LLMResponse:
        raise LLMError("the template path does not call a model")


_NO_MODEL = _NoModel()


def ollama_factory(settings: Settings, config: ReportConfig) -> LiveClientFactory:
    host = str(settings.ollama_host)

    def create(model: str, timeout_s: float) -> LLMClient:
        return OllamaClient(
            host,
            model,
            timeout_s=min(timeout_s, config.request_timeout_s),
            keep_alive=config.keep_alive,
        )

    return create


def build_report_service(
    config: ApiConfig, settings: Settings, live_factory: LiveClientFactory | None = None
) -> ReportService:
    """The report adapter for this process; unavailable (503) if its config cannot load."""
    path: Path = config.report_config
    try:
        report_config = load_config(path, ReportConfig)
        return GeneratorReportService(
            report_config,
            live_factory=live_factory or ollama_factory(settings, report_config),
            live_max_concurrent=config.live_max_concurrent,
            live_deadline_s=config.live_deadline_s,
        )
    except Exception:
        logger.exception("report service not available (config %s)", path)
        return UnavailableReportService("report module could not be loaded (see server log)")
