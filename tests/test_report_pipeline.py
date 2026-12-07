"""Ollama HTTP handling, evaluation cases, replays, comparison and CLI of the report module."""

import json
import os
import re
from collections.abc import Sequence
from pathlib import Path

import httpx
import pytest
from digests import digest
from report_helpers import NARRATIVE, both_case, crack_case, narrative_reply, template_reply
from typer.testing import CliRunner

import baulens.cli as cli
import baulens.report.compare as compare
from baulens.cli import app
from baulens.config import ReportConfig, load_config
from baulens.report.cases import SCENARIOS, generate_cases, load_cases
from baulens.report.clients import FakeClient, LLMError, OllamaClient
from baulens.report.compare import DOC_BEGIN, DOC_END, load_results, reusable, run_comparison
from baulens.report.facts import build_facts, is_near_crack_threshold
from baulens.report.generate import generate_report, generation_options, prompt_for
from baulens.report.metrics import compute_metrics
from baulens.report.prompting import ChatMessage, initial_messages, load_prompt
from baulens.report.replay import RecordingClient, ReplayClient, load_records, replay_path
from baulens.schemas import InspectionInput

# These tests exercise the opt-in LLM path; the template default has its own test.
CONFIG = load_config(Path("configs/report.yaml"), ReportConfig).model_copy(
    update={"narrative_source": "llm"}
)
CASES_PATH = Path(__file__).parents[1] / "data" / "report_cases" / "cases.jsonl"
REPLAY_DIR = Path(__file__).parents[1] / "data" / "report_replays"
runner = CliRunner()


def test_laptop_recording_uses_published_hardware_and_precision() -> None:
    recording = compare.RecordedComparison.model_validate_json(
        (REPLAY_DIR / "comparison.json").read_bytes()
    )
    page = (REPLAY_DIR.parents[1] / "docs" / "results" / "report.md").read_text(encoding="utf-8")
    laptop = page.split(DOC_BEGIN, 1)[1].split(DOC_END, 1)[0].strip()
    header = laptop.splitlines()[0]
    info = recording.info
    assert f"on {info.finished_at}:" in header
    assert (
        f"Ollama {info.ollama_version}, {info.machine}, {info.logical_cpus} logical CPUs, "
        f"{info.memory_gib:g} GiB RAM, system CPU load {info.cpu_before_percent:g} %"
    ) in header
    assert (info.memory_gib, info.logical_cpus) == (15, 16)
    for row in recording.metrics:
        # The published table supplies rounded allocations, without per-mode hardware samples.
        assert row.load is None and row.loaded_size_bytes is None and row.loaded_vram_bytes is None
        if row.mode == "free":
            assert row.backfilled is None
            continue
        assert row.backfilled is not None
        assert row.backfilled.source == "published table"
        line = [line for line in laptop.splitlines() if line.startswith(f"| {row.label} |")][-1]
        columns = [cell.strip() for cell in line.strip("|").split("|")]
        if row.mode is None:
            median, p95 = (float(value) for value in columns[1].split("/"))
            assert row.latency_median_s is None and row.latency_p95_s is None
            assert (row.backfilled.latency_median_s, row.backfilled.latency_p95_s) == (median, p95)
        else:
            assert row.load_time_s is None
            assert row.backfilled.load_time_s == float(columns[5])
            assert row.backfilled.model_size_gib == float(columns[6])
            assert row.backfilled.runner_rss_gib == float(columns[7])


def _chat_reply(content: str) -> dict[str, object]:
    return {
        "model": "qwen2.5:3b",
        "message": {"role": "assistant", "content": content},
        "done_reason": "stop",
        "eval_count": 120,
        "eval_duration": 6_000_000_000,
        "prompt_eval_count": 900,
        "prompt_eval_duration": 2_000_000_000,
        "load_duration": 10_000_000,
        "total_duration": 8_100_000_000,
    }


def test_ollama_client_sends_structured_output_request() -> None:
    seen: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=_chat_reply('{"a": "b"}'))

    client = OllamaClient(
        "http://ollama:11434/", "qwen2.5:3b", transport=httpx.MockTransport(handler)
    )
    messages = [ChatMessage(role="user", content="hallo")]
    response = client.generate(messages, {"type": "object"}, generation_options(CONFIG))
    assert response.text == '{"a": "b"}'
    assert response.source == "live"
    assert response.eval_count == 120 and response.eval_duration_ns == 6_000_000_000
    (payload,) = seen
    assert payload["stream"] is False
    assert payload["format"] == {"type": "object"}
    assert payload["options"] == {
        "temperature": 0.0,
        "seed": 42,
        "num_predict": 1024,
        "num_ctx": 4096,
    }
    assert payload["messages"] == [{"role": "user", "content": "hallo"}]


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(500, text="boom"),
        httpx.Response(200, text="not json"),
        httpx.Response(200, json={"error": "model not found"}),
        httpx.Response(200, json={"message": {"role": "assistant"}}),
    ],
)
def test_ollama_client_raises_llm_error(response: httpx.Response) -> None:
    client = OllamaClient("http://ollama", "m", transport=httpx.MockTransport(lambda _: response))
    with pytest.raises(LLMError):
        client.generate([], {}, generation_options(CONFIG))


def test_malformed_ollama_metadata_falls_back_to_the_template() -> None:
    # The review's payload: a 200 with an empty object and a list as done_reason.
    payload = {"message": {"content": "{}"}, "done_reason": [], "eval_count": -3}
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json=payload))
    client = OllamaClient("http://ollama", "m", transport=transport)
    response = client.generate([], {}, generation_options(CONFIG))
    assert response.done_reason is None and response.eval_count is None
    result = generate_report(crack_case(), client, CONFIG)
    assert result.status == "invalid" and result.fallback_used
    assert result.delivered.generator == "template"
    assert "Ersatz" in result.delivered.provenance


def test_ollama_client_wraps_transport_errors_and_reads_ps() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/ps":
            return httpx.Response(
                200, json={"models": [{"name": "m", "size": 2_000_000_000, "size_vram": 123}]}
            )
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.18"})
        raise httpx.ConnectError("refused", request=request)

    client = OllamaClient("http://ollama", "m", transport=httpx.MockTransport(handler))
    assert client.loaded_memory_bytes() == (2_000_000_000, 123)
    assert client.version() == "0.40.18"
    with pytest.raises(LLMError, match="refused"):
        client.unload()
    result = generate_report(crack_case(), client, CONFIG)
    assert result.status == "error" and result.delivered.generator == "template"


def test_committed_cases_match_the_seeded_generator() -> None:
    committed = load_cases(CASES_PATH)
    assert committed == generate_cases()
    assert 24 <= len(committed) <= 30 == len(SCENARIOS) + 2


def test_cases_cover_the_required_situations() -> None:
    cases = load_cases(CASES_PATH)
    strength = [case.strength for case in cases if case.strength is not None]
    crack = [case.crack for case in cases if case.crack is not None]
    assert any(case.crack is None for case in cases)
    assert any(case.strength is None for case in cases)
    assert any(case.crack is not None and case.strength is not None for case in cases)
    assert {prediction.label for prediction in crack} == {"crack", "no_crack"}
    near = [
        p
        for p in crack
        if is_near_crack_threshold(
            p.crack_probability, p.threshold, delta=CONFIG.crack_near_threshold_logit_delta
        )
    ]
    assert len(near) >= 4
    assert {p.label for p in near} == {"crack", "no_crack"}
    assert sum(not prediction.in_training_domain for prediction in strength) >= 3
    ages = {case.mix.age_days for case in cases if case.mix is not None}
    assert {1, 2, 3, 365} <= ages
    widths = [prediction.upper_mpa - prediction.lower_mpa for prediction in strength]
    assert min(widths) < 11 and max(widths) > 24
    assert any(prediction.lower_mpa < 0 for prediction in strength)
    elements = [case.image.element or "" for case in cases if case.image is not None]
    assert any(char in "äöüÄÖÜß" for element in elements for char in element)


def test_template_is_faithful_and_complete_on_every_case() -> None:
    from baulens.report.generate import generate_template

    for case in load_cases(CASES_PATH):
        result = generate_template(case)
        assert result.faithfulness is not None and result.faithfulness.faithful, case.case_id
        assert result.completeness is not None and result.completeness.score == 1.0


@pytest.mark.parametrize("mode", CONFIG.compare_modes)
@pytest.mark.parametrize("model", CONFIG.models)
def test_committed_replays_cover_every_case(model: str, mode: str) -> None:
    replay = ReplayClient.from_directory(REPLAY_DIR, model)
    version = prompt_for(CONFIG, mode).prompt_version  # type: ignore[arg-type]
    recorded = {record.prompt_version for record in load_records(replay_path(REPLAY_DIR, model))}
    if version not in recorded:
        pytest.skip(f"{model} has no recorded replies for prompt {version} yet")
    for case in load_cases(CASES_PATH):
        result = generate_report(case, replay, CONFIG, mode=mode)  # type: ignore[arg-type]
        assert result.source == "replay"
        assert result.status in {"accepted", "rejected", "invalid"}, (case.case_id, result.note)


def _scripted_reply(cases: list[InspectionInput]) -> FakeClient:
    """Template-based replies for both modes; the first case first invents a number."""

    def reply(messages: Sequence[ChatMessage]) -> str:
        case = next(c for c in cases if c.case_id in messages[1].content)
        first = case is cases[0] and len(messages) == 2
        if "Befunde, die im Bericht bereits stehen" in messages[1].content:
            extra = " Es sind drei Bohrkerne zu entnehmen." if first else ""
            return narrative_reply(empfehlung=NARRATIVE["empfehlung"] + extra)
        draft = json.loads(template_reply(case))
        draft["empfehlung"] += " Es sind 3 Bohrkerne zu entnehmen." if first else ""
        return json.dumps(draft, ensure_ascii=False)

    return FakeClient(reply, model="fake:1b")


def _smoke_config(tmp_path: Path, doc: Path | None = None) -> ReportConfig:
    return load_config(Path("configs/smoke/report.yaml"), ReportConfig).model_copy(
        update={
            "artifacts_dir": tmp_path / "artifacts",
            "models": ["fake:1b"],
            "replay_dir": tmp_path / "replays",
            "results_doc": doc,
            "figures_dir": tmp_path / "figures",
        }
    )


@pytest.mark.smoke
def test_compare_runs_both_modes_and_writes_outputs(tmp_path: Path) -> None:
    cases = load_cases(CASES_PATH)[:3]
    doc = tmp_path / "report.md"
    laptop = "\n".join([DOC_BEGIN, "| laptop CPU | 28 |", DOC_END])
    doc.write_text(
        "\n".join(
            ["# Results", laptop, "<!-- compare:gpu:begin -->", "old", "<!-- compare:gpu:end -->"]
        ),
        encoding="utf-8",
    )
    config = _smoke_config(tmp_path, doc).model_copy(update={"results_section": "gpu"})
    run = run_comparison(
        config, cases, models=["fake:1b"], client_factory=lambda _: _scripted_reply(cases)
    )
    free, narrative, template = run.metrics
    assert (free.mode, narrative.mode, template.mode) == ("free", "narrative", None)
    for row in (free, narrative):
        assert row.cases == 3
        assert row.faithful_initial == pytest.approx(2 / 3)
        assert row.faithful_final == 1.0
        assert row.violations_per_report["invented"] == pytest.approx(1 / 3)
    assert template.faithful_initial == template.faithful_final == 1.0
    run_dir = Path(run.run_dir)
    for mode in ("free", "narrative"):
        lines = (run_dir / f"results_fake_1b__{mode}.jsonl").read_text(encoding="utf-8")
        assert len(lines.splitlines()) == 3
    records = load_records(tmp_path / "replays" / "fake_1b.jsonl")
    assert len(records) == 8  # 3 cases x 2 modes + one correction per mode
    assert (tmp_path / "figures" / "model_comparison.png").stat().st_size > 10_000
    text = doc.read_text(encoding="utf-8")
    assert laptop in text
    assert "old" not in text and "| fake:1b / narrative | 3 |" in text
    assert reusable(run_dir, "fake:1b", "narrative", cases, config, "fake")[0] == narrative


@pytest.mark.smoke
def test_resume_rejects_changed_inputs_and_settings(tmp_path: Path) -> None:
    cases = load_cases(CASES_PATH)[:2]
    config = _smoke_config(tmp_path).model_copy(update={"compare_modes": ["free"]})
    run = run_comparison(
        config, cases, models=["fake:1b"], client_factory=lambda _: _scripted_reply(cases)
    )
    run_dir = Path(run.run_dir)
    assert reusable(run_dir, "fake:1b", "free", cases, config, "fake")[0] is not None
    assert cases[0].mix is not None
    changed_mix = cases[0].mix.model_copy(update={"cement": 950.0})
    changed = [cases[0].model_copy(update={"mix": changed_mix}), cases[1]]
    assert reusable(run_dir, "fake:1b", "free", changed, config, "fake") == (
        None,
        "inputs differs from the earlier run",
    )
    renamed = [cases[0].model_copy(update={"case_id": "PB-999"}), cases[1]]
    assert reusable(run_dir, "fake:1b", "free", renamed, config, "fake")[0] is None
    # A run recorded from one source is never reused as another (live vs replay).
    assert reusable(run_dir, "fake:1b", "free", cases, config, "replay") == (
        None,
        "source differs from the earlier run",
    )
    for update in ({"temperature": 0.7}, {"crack_near_threshold_logit_delta": 0.25}):
        changed_config = config.model_copy(update=update)
        assert (
            reusable(run_dir, "fake:1b", "free", cases, changed_config, "fake")[1]
            == "options differs from the earlier run"
        )


@pytest.mark.smoke
def test_replay_misses_are_counted_separately() -> None:
    cases = load_cases(CASES_PATH)[:2]
    results = [generate_report(case, ReplayClient("none", []), CONFIG) for case in cases]
    metrics = compute_metrics("none", results, mode="narrative")
    assert metrics.replay_misses == 2
    assert metrics.schema_valid == metrics.faithful_initial == metrics.faithful_final == 0.0
    assert metrics.completeness_mean is None and metrics.calls_per_case == 0.0


@pytest.mark.smoke
def test_cli_generate_check_and_reject_path(tmp_path: Path) -> None:
    case_path = tmp_path / "case.json"
    case_path.write_text(both_case().model_dump_json(), encoding="utf-8")
    result = runner.invoke(
        app, ["report", "generate", "--input", str(case_path), "--mode", "template"]
    )
    assert result.exit_code == 0, result.output
    assert "Prüfberichtsentwurf PB-022" in result.stdout and "status: template" in result.stdout

    replay = runner.invoke(
        app,
        [
            "report",
            "generate",
            "--input",
            str(case_path),
            "--mode",
            "replay",
            "--narrative",
            "llm",
            "--model",
            "none:0b",
            "--json",
        ],
    )
    assert replay.exit_code == 0
    assert json.loads(replay.stdout)["note"].startswith("Keine aufgezeichnete Antwort")

    good = tmp_path / "good.txt"
    good.write_text("Die Druckfestigkeit beträgt 61,9 MPa.", encoding="utf-8")
    bad = tmp_path / "bad.txt"
    bad.write_text("Die Druckfestigkeit beträgt 65,3 MPa bei 28 MPa.", encoding="utf-8")
    ok = runner.invoke(app, ["report", "check", "--input", str(case_path), "--text", str(good)])
    assert ok.exit_code == 0 and "0 violations" in ok.stdout
    flagged = runner.invoke(app, ["report", "check", "--input", str(case_path), "--text", str(bad)])
    assert flagged.exit_code == 1
    assert "invented" in flagged.stdout and "misattributed" in flagged.stdout


@pytest.mark.smoke
def test_fake_generation_rejects_and_falls_back() -> None:
    case = both_case()
    bad = template_reply(case, empfehlung="C30/37")
    result = generate_report(case, FakeClient([bad, bad]), CONFIG, mode="free")
    assert result.status == "rejected" and result.delivered.generator == "template"
    assert {check.text for check in result.faithfulness.violations} == {"30", "37"}  # type: ignore[union-attr]


@pytest.mark.slow
def test_live_ollama_report_is_valid() -> None:
    """Needs a running Ollama with the first configured model; never runs in CI."""
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    client = OllamaClient(host, CONFIG.models[0])
    if client.version() is None:
        pytest.skip("Ollama is not reachable")
    case = load_cases(CASES_PATH)[0]
    assert initial_messages(build_facts(case), load_prompt())
    result = generate_report(case, client, CONFIG)
    assert result.status in {"accepted", "rejected"}
    assert result.candidate is not None


@pytest.mark.smoke
def test_compare_from_replay_uses_the_recorded_replies(tmp_path: Path) -> None:
    """`report compare --source replay` must find replays recorded by a live comparison."""
    cases = load_cases(CASES_PATH)[:2]
    doc = tmp_path / "report.md"
    config = _smoke_config(tmp_path, doc).model_copy(update={"compare_modes": ["narrative"]})
    published = f"{DOC_BEGIN}\n| Reference timings |\n{DOC_END}\n"
    doc.write_text(published, encoding="utf-8")

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/chat":
            return httpx.Response(200, json=_chat_reply(narrative_reply()))
        if request.url.path == "/api/ps":
            return httpx.Response(
                200, json={"models": [{"name": "fake:1b", "size": 20, "size_vram": 10}]}
            )
        return httpx.Response(200, json={})

    transport = httpx.MockTransport(handle)
    live_run = run_comparison(
        config,
        cases,
        client_factory=lambda model: OllamaClient("http://ollama", model, transport=transport),
    )
    live = doc.read_bytes()
    assert config.figures_dir is not None
    figure = config.figures_dir / "model_comparison.png"
    live_figure = figure.read_bytes()
    doc.write_text(published, encoding="utf-8")
    figure.unlink()
    replayed = run_comparison(
        config.model_copy(update={"artifacts_dir": tmp_path / "replayed"}),
        cases,
        models=["fake:1b"],
        client_factory=lambda model: ReplayClient.from_directory(tmp_path / "replays", model),
        record_replays=False,
        source="replay",
    )
    row = replayed.metrics[0]
    assert row.replay_misses == 0 and row.faithful_final == 1.0
    assert row.load_time_s is not None and row.loaded_vram_bytes == 10
    assert replayed.info.source == "replay"
    assert replayed.info.started_at >= live_run.info.finished_at
    assert replayed.recording_info == live_run.info
    summary = json.loads((Path(replayed.run_dir) / "summary.json").read_bytes())
    assert summary["info"]["source"] == "replay"
    assert summary["info"]["started_at"] == replayed.info.started_at
    assert summary["recording_info"]["finished_at"] == live_run.info.finished_at
    assert replayed.metrics == live_run.metrics
    assert doc.read_bytes() == live
    assert digest(figure) == digest(live_figure)


@pytest.mark.smoke
def test_partial_replay_misses_are_excluded_from_rates(tmp_path: Path) -> None:
    case = load_cases(CASES_PATH)[0]
    recorder = RecordingClient(_scripted_reply([case]))
    generate_report(case, recorder, CONFIG)
    assert len(recorder.records) == 2  # first draft invents a number, the correction is clean
    first_only = ReplayClient("fake:1b", recorder.records[:1])
    partial = generate_report(case, first_only, CONFIG)
    assert partial.status == "replay_miss" and len(partial.attempts) == 1
    metrics = compute_metrics("fake:1b", [partial], mode="narrative")
    assert metrics.replay_misses == 1 and metrics.cases == 1
    assert metrics.schema_valid == metrics.faithful_initial == 0.0
    assert metrics.calls_per_case == 0.0 and metrics.latency_median_s is None


@pytest.mark.smoke
def test_cli_compare_from_committed_replays_has_no_misses() -> None:
    """The documented offline command re-scores committed records without a model."""
    result = runner.invoke(
        app,
        ["report", "compare", "--source", "replay", "--model", "qwen2.5:3b", "--mode", "free",
         "--limit", "1", "--no-replays", "--no-docs"],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    run_dir = Path(result.stdout.strip().splitlines()[-1].removeprefix("results: "))
    for mode in ("free",):
        rows = load_results(run_dir / f"results_qwen2.5_3b__{mode}.jsonl")
        assert [row.status for row in rows] != ["replay_miss"]
        assert all(row.source == "replay" for row in rows)


@pytest.mark.smoke
def test_recording_one_mode_keeps_the_other_modes_replies(tmp_path: Path) -> None:
    cases = load_cases(CASES_PATH)[:1]
    config = _smoke_config(tmp_path)
    factory = lambda _: _scripted_reply(cases)  # noqa: E731
    run_comparison(config.model_copy(update={"compare_modes": ["free"]}), cases,
                   models=["fake:1b"], client_factory=factory)  # fmt: skip
    run_comparison(config.model_copy(update={"compare_modes": ["narrative"]}), cases,
                   models=["fake:1b"], client_factory=factory)  # fmt: skip
    versions = {
        record.prompt_version for record in load_records(tmp_path / "replays" / "fake_1b.jsonl")
    }
    assert {
        prompt_for(config, "free").prompt_version,
        prompt_for(config, "narrative").prompt_version,
    } <= versions


@pytest.mark.smoke
def test_cli_limited_live_run_keeps_other_recordings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cases = load_cases(CASES_PATH)[:2]
    doc = tmp_path / "report.md"
    doc.write_text(f"{DOC_BEGIN}\noriginal\n{DOC_END}\n", encoding="utf-8")
    config = _smoke_config(tmp_path, doc)
    run_comparison(config, cases, client_factory=lambda _: _scripted_reply(cases))
    path = replay_path(config.replay_dir, "fake:1b")
    original = path.read_bytes()
    published = doc.read_bytes()
    assert config.figures_dir is not None
    figure = config.figures_dir / "model_comparison.png"
    original_figure = figure.read_bytes()

    class Client(FakeClient):
        def __init__(self, _host: str, model: str, **_kwargs: object) -> None:
            super().__init__(lambda _: template_reply(cases[0]), model=model)

        def version(self) -> str:
            return "test"

        def close(self) -> None:
            pass

    monkeypatch.setattr(cli, "OllamaClient", Client)
    monkeypatch.setattr(cli, "load_config", lambda *_: config)
    monkeypatch.setattr(cli, "load_cases", lambda _: cases)
    result = runner.invoke(app, ["report", "compare", "--limit", "1"])

    assert result.exit_code == 0, result.output
    assert "partial selection" in result.output
    assert path.read_bytes() == original
    run_dir = Path(result.stdout.strip().splitlines()[-1].removeprefix("results: "))
    updated = replay_path(run_dir / "replays", "fake:1b").read_bytes()
    assert updated != original
    other = cases[1].case_id
    assert [line for line in updated.splitlines() if json.loads(line)["case_id"] == other] == [
        line for line in original.splitlines() if json.loads(line)["case_id"] == other
    ]
    assert doc.read_bytes() == published
    assert digest(figure) == digest(original_figure)


@pytest.mark.smoke
def test_model_load_failure_keeps_publication_and_replays(tmp_path: Path) -> None:
    cases = load_cases(CASES_PATH)[:1]
    doc = tmp_path / "report.md"
    doc.write_text(f"{DOC_BEGIN}\noriginal\n{DOC_END}\n", encoding="utf-8")
    config = _smoke_config(tmp_path, doc)
    run_comparison(config, cases, client_factory=lambda _: _scripted_reply(cases))
    assert config.figures_dir is not None
    paths = [
        doc,
        config.figures_dir / "model_comparison.png",
        replay_path(config.replay_dir, "fake:1b"),
    ]
    before = [path.read_bytes() for path in paths]
    progress: list[str] = []
    transport = httpx.MockTransport(lambda _: httpx.Response(500, text="load failed"))
    run = run_comparison(
        config,
        cases,
        client_factory=lambda model: OllamaClient("http://ollama", model, transport=transport),
        progress=progress.append,
    )
    assert any(row.errors for row in run.metrics)
    assert any("Published outputs left unchanged (failed run)" in line for line in progress)
    assert [path.read_bytes() for path in paths] == before


@pytest.mark.smoke
@pytest.mark.parametrize("phase", ["staging", "replacement"])
def test_second_replay_write_failure_preserves_entire_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    cases = load_cases(CASES_PATH)[:1]
    doc = tmp_path / "report.md"
    placeholder = f"{DOC_BEGIN}\noriginal\n{DOC_END}\n"
    doc.write_text(placeholder, encoding="utf-8")
    config = _smoke_config(tmp_path, doc).model_copy(
        update={"models": ["first:1b", "second:1b"], "compare_modes": ["narrative"]}
    )
    live = run_comparison(
        config, cases, client_factory=lambda model: FakeClient([narrative_reply()], model=model)
    )
    assert config.figures_dir is not None
    figure = config.figures_dir / "model_comparison.png"
    paths = [replay_path(config.replay_dir, model) for model in config.models] + [
        config.replay_dir / "comparison.json",
        doc,
        figure,
        *Path(live.run_dir).iterdir(),
    ]
    before = {path: digest(path) for path in paths}
    first, second = paths[:2]
    real_replace = Path.replace
    real_merge = compare.merge_records

    def replace(incoming: Path, target: Path) -> Path:
        if target == second:
            assert digest(first) != before[first]
            raise PermissionError("second replay replacement failed")
        return real_replace(incoming, target)

    def merge(*args: object, **kwargs: object) -> None:
        if kwargs["previous"] == second:
            assert digest(first) == before[first]
            raise PermissionError("second replay staging failed")
        real_merge(*args, **kwargs)  # type: ignore[arg-type]

    with monkeypatch.context() as patch:
        if phase == "staging":
            patch.setattr(compare, "merge_records", merge)
        else:
            patch.setattr(Path, "replace", replace)
        with pytest.raises(PermissionError, match="second replay"):
            run_comparison(
                config,
                cases,
                client_factory=lambda model: FakeClient(
                    [narrative_reply(empfehlung="Eine Materialprüfung ist sinnvoll.")], model=model
                ),
            )
    assert {path: digest(path) for path in paths} == before
    doc.write_text(placeholder, encoding="utf-8")
    figure.unlink()
    run_comparison(
        config,
        cases,
        client_factory=lambda model: ReplayClient.from_directory(config.replay_dir, model),
        source="replay",
        record_replays=False,
    )
    assert digest(doc) == before[doc]
    assert digest(figure) == before[figure]


@pytest.mark.smoke
def test_cli_live_no_replays_conflicts_with_explicit_docs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cases = load_cases(CASES_PATH)[:1]
    doc = tmp_path / "report.md"
    original = f"{DOC_BEGIN}\noriginal\n{DOC_END}\n"
    doc.write_text(original, encoding="utf-8")
    config = _smoke_config(tmp_path, doc).model_copy(update={"compare_modes": ["narrative"]})
    requests: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request.url.path)
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "test"})
        if request.url.path == "/api/chat":
            return httpx.Response(200, json=_chat_reply(narrative_reply()))
        return httpx.Response(200, json={})

    transport = httpx.MockTransport(handle)
    monkeypatch.setattr(cli, "load_config", lambda *_: config)
    monkeypatch.setattr(cli, "load_cases", lambda _: cases)
    monkeypatch.setattr(
        cli,
        "OllamaClient",
        lambda host, model, **kwargs: OllamaClient(host, model, transport=transport, **kwargs),
    )
    explicit = runner.invoke(
        app, ["report", "compare", "--no-replays", "--docs"], env={"COLUMNS": "200"}
    )
    assert explicit.exit_code == 2, explicit.output
    # CI may force colour and a narrow box; compare the message without styling or wrapping.
    unstyled = re.sub(r"\x1b\[[0-9;]*m", "", explicit.output)
    plain = " ".join(re.sub(r"[\u2500-\u257f]", " ", unstyled).split())
    assert "--docs requires --replays for a live comparison" in plain
    assert not requests

    default = runner.invoke(app, ["report", "compare", "--no-replays"])
    assert default.exit_code == 0, default.output
    assert "Skipping live publication because --no-replays was selected." in default.output
    assert "/api/chat" in requests
    assert doc.read_text(encoding="utf-8") == original
    assert not config.replay_dir.exists()
    assert config.figures_dir is not None and not config.figures_dir.exists()
