"""Report adapter tests: template default, recorded replays, a fake live model and limits.

Replays use the committed recordings in ``data/report_replays/`` and the case manifest in
``data/report_cases/``; the live path uses :class:`baulens.report.FakeClient`. No Ollama.
"""

import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from baulens.api import create_app
from baulens.api.models import RecordedCase, ReportRequest, ReportResponse
from baulens.api.report_service import (
    PUBLIC_NOTES,
    GeneratorReportService,
    LiveClientFactory,
    ReportBusyError,
    ReportRequestError,
    ReportUnavailableError,
    build_report_service,
)
from baulens.config import ApiConfig, ReportConfig, Settings, load_config
from baulens.paths import project_path
from baulens.report import FakeClient, LLMClient, LLMError, OllamaClient
from baulens.report.clients import GenerationOptions
from baulens.report.facts import build_facts
from baulens.report.narrative import check_narrative
from baulens.report.prompting import ChatMessage, load_prompt
from baulens.report.replay import load_records, replay_path
from baulens.report.schemas import LLMResponse, Source
from baulens.schemas import InspectionInput

MODEL = "gemma3:4b"
REPORT_CONFIG = load_config(Path("configs/report.yaml"), ReportConfig)


def service(
    factory: LiveClientFactory | None = None,
    *,
    deadline_s: float = 30.0,
    ready: Callable[[str], bool] = lambda model: True,
) -> GeneratorReportService:
    def unused(model: str, timeout_s: float) -> LLMClient:
        raise AssertionError("no live client expected")

    return GeneratorReportService(
        REPORT_CONFIG,
        live_factory=factory or unused,
        live_max_concurrent=1,
        live_deadline_s=deadline_s,
        live_ready=ready,
    )


def _passes_v5(case: InspectionInput, response: ReportResponse) -> bool:
    narrative = {s.name: s.text for s in response.sections if s.origin == "llm_experimental"}
    return check_narrative(narrative, version=5, sheet=build_facts(case)).faithful


@pytest.fixture(scope="module")
def outcomes() -> dict[str, tuple[RecordedCase, ReportResponse]]:
    """Recorded gemma narratives: one passing checks v4 and v5, one passing only v4 (the
    replay check), one failing."""
    reports = service()
    found: dict[str, tuple[RecordedCase, ReportResponse]] = {}
    wanted = {"passed", "passed_v4_only", "failed"}
    for recorded in reports.recorded_cases():
        if MODEL not in recorded.models:
            continue
        response = reports.generate(ReportRequest(case=recorded.case, source="replay", model=MODEL))
        outcome = response.narrative_check
        if outcome == "passed" and not _passes_v5(recorded.case, response):
            outcome = "passed_v4_only"
        found.setdefault(outcome, (recorded, response))
        if wanted <= set(found):
            break
    assert wanted <= set(found), "recordings changed; pick other cases"
    return found


def test_recorded_cases_come_from_the_manifest_and_narrative_recordings() -> None:
    cases = service().recorded_cases()
    assert len(cases) == 28
    assert all(case.models[0] == MODEL for case in cases)  # default model first


def test_template_is_the_default_and_calls_no_model() -> None:
    case = service().recorded_cases()[0].case
    response = service().generate(ReportRequest(case=case))
    assert response.narrative_source == "template"
    assert response.narrative_check == "not_run"
    assert response.model is None
    assert all(check.status == "ok" for check in response.checks)
    assert {s.origin for s in response.sections} == {"code", "template"}


def test_passing_replay_is_labelled_experimental_and_recorded(
    outcomes: dict[str, tuple[RecordedCase, ReportResponse]],
) -> None:
    _, response = outcomes["passed"]
    assert response.narrative_source == "llm_experimental"
    assert response.experimental and response.replayed
    assert response.status == "accepted" and not response.fallback_used
    narrative = [s for s in response.sections if s.origin == "llm_experimental"]
    assert {s.name for s in narrative} == {"bewertung", "einschraenkungen", "empfehlung"}
    # Checks are computed on the delivered text: all findings verified, narrative clean.
    assert response.checks and all(check.status == "ok" for check in response.checks)
    assert not response.rejected_violations
    assert response.provenance.startswith("Befunde aus den Eingabedaten, von Code erzeugt")


def test_failed_replay_delivers_the_template_and_keeps_candidate_violations_apart(
    outcomes: dict[str, tuple[RecordedCase, ReportResponse]],
) -> None:
    _, response = outcomes["failed"]
    assert response.narrative_source == "template"
    assert not response.experimental and not response.replayed
    assert response.fallback_used and response.status == "rejected"
    assert response.rejected_violations
    assert all(check.status == "ok" for check in response.checks)
    delivered = {s.name: s.text for s in response.sections}
    # Candidate offsets refer to the rejected text, not to the delivered template text.
    for violation in response.rejected_violations:
        assert violation.section in {"bewertung", "einschraenkungen", "empfehlung"}
        assert delivered[violation.section][violation.start : violation.end] != violation.text


def test_replay_of_an_unrecorded_input_falls_back(
    outcomes: dict[str, tuple[RecordedCase, ReportResponse]],
) -> None:
    recorded, _ = outcomes["passed"]
    own = recorded.case.model_copy(update={"case_id": "OWN-1"})
    response = service().generate(ReportRequest(case=own, source="replay", model=MODEL))
    assert (response.status, response.narrative_check) == ("replay_miss", "no_output")
    assert response.narrative_source == "template"


def test_concurrent_replays_keep_their_own_case_context(
    outcomes: dict[str, tuple[RecordedCase, ReportResponse]],
) -> None:
    reports = service()
    pairs = [outcomes["passed"], outcomes["failed"]] * 4
    results: list[tuple[str, str]] = [("", "")] * len(pairs)

    def run(index: int) -> None:
        recorded, _ = pairs[index]
        response = reports.generate(ReportRequest(case=recorded.case, source="replay", model=MODEL))
        results[index] = (response.case_id, response.narrative_check)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(len(pairs))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert results == [(rc.case.case_id, expected.narrative_check) for rc, expected in pairs]


def _recorded_replies(case_id: str) -> list[str]:
    """The recorded replies of one case in call order (initial, then any retries)."""
    version = load_prompt(REPORT_CONFIG.narrative_prompt_template).prompt_version
    records = load_records(replay_path(project_path(REPORT_CONFIG.replay_dir), MODEL))
    mine = [r for r in records if r.case_id == case_id and r.prompt_version == version]
    return [r.response.text for r in sorted(mine, key=lambda r: r.call)]


def test_live_narrative_from_a_fake_model(
    outcomes: dict[str, tuple[RecordedCase, ReportResponse]],
) -> None:
    recorded, _ = outcomes["passed"]
    calls: list[tuple[str, float]] = []
    fake = FakeClient(_recorded_replies(recorded.case.case_id), model=MODEL)

    def factory(model: str, timeout_s: float) -> LLMClient:
        calls.append((model, timeout_s))
        return fake

    response = service(factory).generate(ReportRequest(case=recorded.case, source="live"))
    assert [model for model, _ in calls] == [MODEL] * len(fake.calls)
    assert all(0 < budget <= 30.0 for _, budget in calls)
    assert response.narrative_source == "llm_experimental"
    assert response.experimental and not response.replayed
    assert response.narrative_check == "passed"


def test_live_narrative_uses_checker_v5_and_replays_keep_v4(
    outcomes: dict[str, tuple[RecordedCase, ReportResponse]],
) -> None:
    """A recorded narrative that v4 accepted but v5 rejects: the replay still passes (v4, as
    recorded); the same text from a live model is rejected and the template is delivered."""
    recorded, replayed = outcomes["passed_v4_only"]
    assert replayed.narrative_check == "passed"
    assert not any(check.reason.startswith("Aussage") for check in replayed.checks)
    accepted = _recorded_replies(recorded.case.case_id)[-1]  # the reply v4 accepted

    def live(checker: int) -> ReportResponse:
        fake = FakeClient([accepted, accepted], model=MODEL)  # the correction repeats it
        reports = GeneratorReportService(
            REPORT_CONFIG.model_copy(update={"narrative_checker": checker}),
            live_factory=lambda model, timeout_s: fake,
            live_max_concurrent=1,
            live_deadline_s=30.0,
        )
        return reports.generate(ReportRequest(case=recorded.case, source="live"))

    assert REPORT_CONFIG.narrative_checker == 5
    response = live(5)
    assert response.narrative_check == "failed"
    assert response.narrative_source == "template" and response.fallback_used
    assert {s.origin for s in response.sections} == {"code", "template"}
    claims = [v for v in response.rejected_violations if v.status == "restated"]
    assert claims and all(v.matched_fields and v.reason.startswith("Aussage") for v in claims)
    assert response.note == PUBLIC_NOTES["rejected"]
    assert live(4).narrative_check == "passed"


def test_live_narrative_with_numbers_is_never_delivered() -> None:
    case = service().recorded_cases()[0].case
    reply = (
        '{"bewertung": "Der Beton erreicht 99 MPa.", '
        '"einschraenkungen": "Keine.", "empfehlung": "Keine."}'
    )

    def factory(model: str, timeout_s: float) -> LLMClient:
        return FakeClient([reply, reply], model=model)

    response = service(factory).generate(ReportRequest(case=case, source="live"))
    assert response.narrative_source == "template"
    assert response.narrative_check == "failed"
    assert any(v.text.startswith("99") for v in response.rejected_violations)
    assert "99" not in " ".join(s.text for s in response.sections)


def test_live_deadline_stops_further_calls() -> None:
    case = service().recorded_cases()[0].case

    def slow_invalid(messages: Sequence[ChatMessage]) -> str:
        time.sleep(0.3)  # longer than the deadline; the reply forces a schema retry
        return "not json"

    fake = FakeClient(slow_invalid, model=MODEL)
    response = service(lambda model, timeout_s: fake, deadline_s=0.1).generate(
        ReportRequest(case=case, source="live")
    )
    assert len(fake.calls) == 1  # the retry would start after the deadline
    assert (response.status, response.narrative_check) == ("error", "no_output")
    assert response.narrative_source == "template"


class _BlockingClient:
    def __init__(self, started: threading.Event, release: threading.Event) -> None:
        self._started, self._release = started, release

    @property
    def model(self) -> str:
        return MODEL

    @property
    def source(self) -> Source:
        return "fake"

    def generate(
        self, messages: Sequence[ChatMessage], schema: dict[str, Any], options: GenerationOptions
    ) -> LLMResponse:
        self._started.set()
        self._release.wait(10)
        raise RuntimeError("released")


def test_only_one_live_narrative_runs_at_a_time() -> None:
    started, release = threading.Event(), threading.Event()
    reports = service(lambda model, timeout_s: _BlockingClient(started, release))
    case = reports.recorded_cases()[0].case
    worker = threading.Thread(
        target=reports.generate, args=(ReportRequest(case=case, source="live"),)
    )
    worker.start()
    assert started.wait(10)
    try:
        with pytest.raises(ReportBusyError):
            reports.generate(ReportRequest(case=case, source="live"))
        # Template and replay requests are not limited by the live slot.
        assert reports.generate(ReportRequest(case=case)).narrative_source == "template"
    finally:
        release.set()
        worker.join()
    # The slot is free again once the first request has failed.
    assert reports.generate(ReportRequest(case=case)).status == "template"


def test_live_slot_is_reusable_after_a_failure_and_a_timeout(
    outcomes: dict[str, tuple[RecordedCase, ReportResponse]],
) -> None:
    recorded, _ = outcomes["passed"]
    mode = {"behaviour": "fail"}

    working = FakeClient(_recorded_replies(recorded.case.case_id), model=MODEL)

    def factory(model: str, timeout_s: float) -> LLMClient:
        if mode["behaviour"] == "fail":
            raise LLMError("connection refused")
        if mode["behaviour"] == "slow":
            return FakeClient(lambda messages: time.sleep(0.5) or "{}", model=model)
        return working

    reports = service(factory, deadline_s=0.2)
    request = ReportRequest(case=recorded.case, source="live")
    assert reports.generate(request).narrative_check == "no_output"  # failure
    mode["behaviour"] = "slow"
    assert reports.generate(request).narrative_check == "no_output"  # timeout
    mode["behaviour"] = "ok"
    reports._live_deadline_s = 30.0  # a normal budget for the last request
    assert reports.generate(request).narrative_check == "passed"


def test_late_valid_reply_is_discarded(
    outcomes: dict[str, tuple[RecordedCase, ReportResponse]],
) -> None:
    recorded, _ = outcomes["passed"]
    replies = _recorded_replies(recorded.case.case_id)

    def late(messages: Sequence[ChatMessage]) -> str:
        time.sleep(0.4)
        return replies[0]

    fake = FakeClient(late, model=MODEL)
    started = time.monotonic()
    response = service(lambda model, timeout_s: fake, deadline_s=0.1).generate(
        ReportRequest(case=recorded.case, source="live")
    )
    assert time.monotonic() - started < 0.35  # did not wait for the late reply
    assert response.narrative_source == "template"
    assert (response.status, response.narrative_check) == ("error", "no_output")
    assert response.note == PUBLIC_NOTES["error"]


def test_retries_get_only_the_remaining_budget() -> None:
    case = service().recorded_cases()[0].case
    budgets: list[float] = []

    def slow_invalid(messages: Sequence[ChatMessage]) -> str:
        time.sleep(0.15)
        return "not json"

    fake = FakeClient(slow_invalid, model=MODEL)

    def factory(model: str, timeout_s: float) -> LLMClient:
        budgets.append(timeout_s)
        return fake

    service(factory, deadline_s=2.0).generate(ReportRequest(case=case, source="live"))
    assert len(budgets) == 2  # initial call and one schema retry
    assert budgets[1] <= budgets[0] - 0.1  # Windows clocks tick in ~15 ms steps


def test_upstream_diagnostics_never_reach_the_response() -> None:
    case = service().recorded_cases()[0].case

    def upstream(request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, text="SECRET-DIAGNOSTIC upstream stack trace")

    def factory(model: str, timeout_s: float) -> LLMClient:
        return OllamaClient(
            "http://ollama:11434",
            model,
            timeout_s=timeout_s,
            transport=httpx.MockTransport(upstream),
        )

    response = service(factory).generate(ReportRequest(case=case, source="live"))
    assert "SECRET-DIAGNOSTIC" not in response.model_dump_json()
    assert response.note == PUBLIC_NOTES["error"]
    assert response.narrative_source == "template"


def test_live_model_must_be_ready() -> None:
    case = service().recorded_cases()[0].case
    reports = service(ready=lambda model: False)
    with pytest.raises(ReportUnavailableError, match="noch nicht bereit"):
        reports.generate(ReportRequest(case=case, source="live"))
    assert reports.generate(ReportRequest(case=case)).narrative_source == "template"


def test_live_requests_use_the_configured_live_model() -> None:
    case = service().recorded_cases()[0].case
    with pytest.raises(ReportRequestError, match="live generation uses"):
        service().generate(ReportRequest(case=case, source="live", model="qwen2.5:3b"))


def test_an_unlisted_live_model_disables_only_live_generation() -> None:
    config = load_config(Path("configs/smoke/api.yaml"), ApiConfig).model_copy(
        update={"report_config": Path("configs/report.yaml")}
    )
    settings = Settings(_env_file=None, BAULENS_LLM_MODEL="other:7b")  # type: ignore[call-arg]
    reports = build_report_service(config, settings, live_ready=lambda model: True)
    assert reports.status().ready
    assert "live generation is disabled" in reports.status().detail
    case = reports.recorded_cases()[0].case
    with pytest.raises(ReportUnavailableError, match="not in the report config"):
        reports.generate(ReportRequest(case=case, source="live"))
    assert reports.generate(ReportRequest(case=case)).narrative_source == "template"
    good = Settings(_env_file=None, BAULENS_LLM_MODEL="qwen2.5:3b")  # type: ignore[call-arg]
    assert build_report_service(config, good).status().detail.endswith("live model qwen2.5:3b")


def test_unknown_models_are_rejected() -> None:
    case = service().recorded_cases()[0].case
    with pytest.raises(ReportRequestError):
        service().generate(ReportRequest(case=case, source="replay", model="other:7b"))


def _http(
    tmp_path: Path, factory: Callable[[str, float], LLMClient] | None, llm_mode: str
) -> TestClient:
    config = load_config(Path("configs/smoke/api.yaml"), ApiConfig).model_copy(
        update={"artifacts_dir": tmp_path}
    )
    settings = Settings(_env_file=None, BAULENS_LLM_MODE=llm_mode)  # type: ignore[call-arg]
    return TestClient(create_app(config, settings, report_service=service(factory)))


def test_http_report_endpoints(
    tmp_path: Path, outcomes: dict[str, tuple[RecordedCase, ReportResponse]]
) -> None:
    started, release = threading.Event(), threading.Event()
    with _http(tmp_path, lambda m, t: _BlockingClient(started, release), "live") as api:
        cases = api.get("/api/v1/report/cases").json()
        assert len(cases) == 28
        recorded, expected = outcomes["passed"]
        body = {"case": recorded.case.model_dump(mode="json"), "source": "replay"}
        response = api.post("/api/v1/report", json=body)
        assert response.status_code == 200
        assert response.json()["replayed"] is True
        assert response.json()["sections"] == [
            section.model_dump() for section in expected.sections
        ]
        bad_model = api.post("/api/v1/report", json=body | {"model": "other:7b"})
        assert bad_model.status_code == 422

        worker = threading.Thread(
            target=api.post, args=("/api/v1/report",), kwargs={"json": body | {"source": "live"}}
        )
        worker.start()
        assert started.wait(10)
        try:
            busy = api.post("/api/v1/report", json=body | {"source": "live"})
            assert busy.status_code == 429
            assert busy.json()["request_id"] == busy.headers["X-Request-ID"]
        finally:
            release.set()
            worker.join()


def test_http_demo_mode_refuses_live_but_serves_replays(
    tmp_path: Path, outcomes: dict[str, tuple[RecordedCase, ReportResponse]]
) -> None:
    with _http(tmp_path, None, "replay") as demo:
        recorded, _ = outcomes["passed"]
        body = {"case": recorded.case.model_dump(mode="json"), "source": "live"}
        assert demo.post("/api/v1/report", json=body).status_code == 403
        assert demo.post("/api/v1/report", json=body | {"source": "replay"}).status_code == 200
        assert demo.post("/api/v1/report", json=body | {"source": "template"}).status_code == 200
