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
- Narrative check version (ADR 0008): live narratives use the config's ``narrative_checker``
  (v5 by default: numbers, findings and claims), replays the v4 check they were recorded
  with. ``checks`` in the response are recomputed with the same version.

Public text: every field of the response is either report text the delivery policy allows or
text owned by this module. Upstream diagnostics (Ollama error bodies, exception messages in
the report module's ``note``) are logged server-side only; ``note`` is a fixed message per
outcome.

Isolation and limits:

- Replay: each request gets its own :class:`~baulens.report.replay.ReplayClient` built from
  records loaded once at startup, so concurrent requests cannot interleave case contexts.
- Live: at most ``live_max_concurrent`` generations run at once (others get 429, so they do
  not queue in the inference threadpool). :class:`DeadlineClient` gives every call, retries
  included, only the remaining budget of ``live_deadline_s`` as its client timeout, enforces
  that budget as a wall-clock limit around the call and discards late replies, so a report
  never takes much longer than the deadline.
- Live model: one validated default (``BAULENS_LLM_MODEL``, else the report config's
  ``default_model``). Before each live report the service asks Ollama whether that model is
  present and answers 503 "model not ready" otherwise, so the template path stays usable
  while the model is still being pulled.
"""

import concurrent.futures
import logging
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import httpx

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
from baulens.config import (
    DEFAULT_CRACK_NEAR_THRESHOLD_LOGIT_DELTA,
    ApiConfig,
    NarrativeCheckerVersion,
    ReportConfig,
    Settings,
    load_config,
)
from baulens.paths import project_path
from baulens.report.cases import load_cases
from baulens.report.clients import GenerationOptions, LLMClient, LLMError, OllamaClient
from baulens.report.facts import build_facts
from baulens.report.faithfulness import check_sections
from baulens.report.generate import generate_report, input_sha256
from baulens.report.narrative import COMPARISON_NARRATIVE_CHECKER, check_narrative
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
    """The report generator (or the requested source) cannot serve this request (503)."""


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


LiveClientFactory = Callable[[str, float], LLMClient]
"""(model, timeout in s for this call) -> client; called once per model call."""

DEADLINE_MESSAGE = "report deadline reached"


class DeadlineClient:
    """One report's model calls, retries included, under a shared wall-clock budget.

    Each call gets a client whose own timeout is the *remaining* budget and runs in a
    worker thread that is awaited for at most that budget. A call that cannot start, does
    not finish in time or returns after the deadline raises :class:`LLMError`; the report
    module then delivers the template narrative (status ``error``). A late reply is
    discarded and never reaches the narrative check. An abandoned call ends on its own
    client timeout, which is never longer than the budget it was started with.
    """

    def __init__(
        self,
        factory: LiveClientFactory,
        model: str,
        deadline_s: float,
        executor: concurrent.futures.Executor,
    ) -> None:
        self._factory = factory
        self._model = model
        self._deadline = time.monotonic() + deadline_s
        self._executor = executor
        self.budgets: list[float] = []
        """Budget handed to each call, for tests and logs."""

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
        remaining = self._deadline - time.monotonic()
        if remaining <= 0:
            raise LLMError(DEADLINE_MESSAGE)
        self.budgets.append(remaining)
        client = self._factory(self._model, remaining)
        future = self._executor.submit(client.generate, messages, schema, options)
        try:
            response = future.result(timeout=remaining)
        except concurrent.futures.TimeoutError as error:
            future.cancel()
            raise LLMError(DEADLINE_MESSAGE) from error
        if time.monotonic() > self._deadline:
            raise LLMError(DEADLINE_MESSAGE)  # a late reply is discarded
        return response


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

PUBLIC_NOTES: dict[str, str] = {
    "rejected": "Der Modelltext hat die Prüfung nicht bestanden; Vorlagentext ausgeliefert.",
    "invalid": "Keine gültige Modellantwort; Vorlagentext ausgeliefert.",
    "error": "Sprachmodell nicht erreichbar oder Zeitlimit erreicht; Vorlagentext ausgeliefert.",
    "replay_miss": "Für diese Eingabe gibt es keine Aufzeichnung; Vorlagentext ausgeliefert.",
    "template": "Der Modellpfad ist fehlgeschlagen; Vorlagentext ausgeliefert.",
}
"""Code-owned notes. The report module's own ``note`` may quote upstream errors."""


def public_note(request: ReportRequest, result: ReportResult) -> str | None:
    if request.source == "template" or result.status == "accepted":
        return None
    return PUBLIC_NOTES.get(result.status, PUBLIC_NOTES["template"])


def to_response(
    request: ReportRequest,
    case: InspectionInput,
    result: ReportResult,
    *,
    config: ReportConfig | None = None,
) -> ReportResponse:
    """Map a report result to the API envelope; every check is recomputed on delivered text.

    The narrative is re-checked with the version that gated it: v4 for a replay, the config's
    ``narrative_checker`` for a live narrative (v4 without a config).
    """
    if result.note:
        logger.info("report %s: status %s, %s", result.case_id, result.status, result.note)
    delivered = result.delivered
    sections = delivered.draft.sections()
    experimental = result.narrative_source == "llm_experimental"
    narrative_origin: SectionOrigin = "llm_experimental" if experimental else "template"
    sheet = build_facts(
        case,
        crack_near_threshold_logit_delta=(
            config.crack_near_threshold_logit_delta
            if config is not None
            else DEFAULT_CRACK_NEAR_THRESHOLD_LOGIT_DELTA
        ),
    )
    checker: NarrativeCheckerVersion = (
        config.narrative_checker
        if config is not None and request.source == "live"
        else COMPARISON_NARRATIVE_CHECKER
    )
    if experimental:
        facts = {name: text for name, text in sections.items() if name in FACT_SECTIONS}
        narrative = {name: text for name, text in sections.items() if name in NARRATIVE_SECTIONS}
        checks = _verdicts(check_sections(facts, sheet), violations_only=False)
        checks += _verdicts(
            check_narrative(narrative, version=checker, sheet=sheet), violations_only=False
        )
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
        model=result.model if request.source != "template" else None,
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
        note=public_note(request, result),
    )


@dataclass(frozen=True)
class _Recordings:
    records: dict[str, list[ReplayRecord]]
    cases: list[RecordedCase]


def _load_recordings(config: ReportConfig, narrative_version: str) -> _Recordings:
    """Narrative-mode replay records per model and the recorded cases they cover."""
    directory = project_path(config.replay_dir)
    records: dict[str, list[ReplayRecord]] = {}
    digests: dict[str, set[str]] = {}
    # The configured default model first, so clients can offer it as the preselection.
    ordered = sorted(config.models, key=lambda model: model != config.default_model)
    for model in ordered:
        path = replay_path(directory, model)
        if not path.exists():
            continue
        narrative = [r for r in load_records(path) if r.prompt_version == narrative_version]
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


ModelReadiness = Callable[[str], bool]
"""Whether the live backend can serve ``model`` right now."""


def _always_ready(model: str) -> bool:
    return True


class GeneratorReportService:
    """Serves reports through :func:`baulens.report.generate_report`.

    Everything that can fail on bad configuration (config, both prompts, recordings, the
    live model) is resolved here, so a broken report setup fails construction, which
    :func:`build_report_service` turns into a report-only 503.
    """

    def __init__(
        self,
        config: ReportConfig,
        *,
        live_factory: LiveClientFactory,
        live_max_concurrent: int,
        live_deadline_s: float,
        live_model: str | None = None,
        live_ready: ModelReadiness = _always_ready,
    ) -> None:
        self._config = config
        self._template_version = load_prompt(config.prompt_template).prompt_version
        narrative_version = load_prompt(config.narrative_prompt_template).prompt_version
        self._recordings = _load_recordings(config, narrative_version)
        model = live_model or config.default_model
        self.live_model = model
        self._live_problem: str | None = None
        if model not in config.models:
            # Only live generation depends on this; template and replay keep working.
            self._live_problem = (
                f"live model {model} (BAULENS_LLM_MODEL or default_model) is not in the "
                "report config's models; live generation is disabled"
            )
            logger.error(self._live_problem)
        self._live_factory = live_factory
        self._live_ready = live_ready
        self._live_slots = threading.BoundedSemaphore(live_max_concurrent)
        self._live_deadline_s = live_deadline_s
        # Threads that run (and may abandon) live calls; two per slot is plenty.
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=2 * live_max_concurrent, thread_name_prefix="baulens-live"
        )

    def status(self) -> ComponentStatus:
        replays = sum(len(records) for records in self._recordings.records.values())
        return ComponentStatus(
            ready=True,
            detail=(
                f"template narrative by default; {len(self._recordings.cases)} recorded "
                f"cases ({replays} replay records); "
                + (self._live_problem or f"live model {self.live_model}")
            ),
            model_name="template",
            model_version=self._template_version,
        )

    def recorded_cases(self) -> list[RecordedCase]:
        return list(self._recordings.cases)

    def _replay_model(self, request: ReportRequest) -> str:
        model = request.model or self._config.default_model
        if model not in self._config.models:
            raise ReportRequestError(
                f"unknown model {model!r}; available: {', '.join(self._config.models)}"
            )
        return model

    def _check_live_model(self, request: ReportRequest) -> str:
        if self._live_problem is not None:
            raise ReportUnavailableError(self._live_problem)
        if request.model is not None and request.model != self.live_model:
            raise ReportRequestError(f"live generation uses {self.live_model}")
        if not self._live_ready(self.live_model):
            raise ReportUnavailableError(
                f"Sprachmodell {self.live_model} ist noch nicht bereit "
                "(Download läuft oder Ollama nicht erreichbar)"
            )
        return self.live_model

    def generate(self, request: ReportRequest) -> ReportResponse:
        case = request.case
        if request.source == "template":
            result = generate_report(case, _NO_MODEL, self._config, narrative_source="template")
            return to_response(request, case, result, config=self._config)
        if request.source == "replay":
            model = self._replay_model(request)
            # A fresh client per request: replay clients keep per-case state.
            replay = ReplayClient(model, self._recordings.records.get(model, []))
            result = generate_report(
                case, replay, self._config, narrative_source="llm", mode="narrative"
            )
            return to_response(request, case, result, config=self._config)
        model = self._check_live_model(request)
        if not self._live_slots.acquire(blocking=False):
            raise ReportBusyError("a live narrative is already being generated; retry later")
        try:
            client = DeadlineClient(
                self._live_factory, model, self._live_deadline_s, self._executor
            )
            result = generate_report(
                case, client, self._config, narrative_source="llm", mode="narrative"
            )
        finally:
            self._live_slots.release()
        return to_response(request, case, result, config=self._config)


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


def ollama_readiness(settings: Settings) -> ModelReadiness:
    """True if Ollama answers and lists the model (pulled); any failure counts as not ready."""
    host = str(settings.ollama_host).rstrip("/")

    def ready(model: str) -> bool:
        try:
            response = httpx.get(f"{host}/api/tags", timeout=3.0)
            response.raise_for_status()
            names = {entry.get("name") for entry in response.json().get("models", [])}
        except Exception:
            logger.warning("Ollama model list unavailable at %s", host, exc_info=True)
            return False
        return model in names or f"{model}:latest" in names

    return ready


def build_report_service(
    config: ApiConfig,
    settings: Settings,
    live_factory: LiveClientFactory | None = None,
    live_ready: ModelReadiness | None = None,
) -> ReportService:
    """The report adapter for this process; unavailable (503) if anything cannot load."""
    path: Path = config.report_config
    try:
        report_config = load_config(path, ReportConfig)
        return GeneratorReportService(
            report_config,
            live_factory=live_factory or ollama_factory(settings, report_config),
            live_max_concurrent=config.live_max_concurrent,
            live_deadline_s=config.live_deadline_s,
            live_model=settings.llm_model,
            live_ready=live_ready or ollama_readiness(settings),
        )
    except Exception:
        logger.exception("report service not available (config %s)", path)
        return UnavailableReportService("report module could not be loaded (see server log)")
