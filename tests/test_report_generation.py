"""Guarded generation with scripted model replies, including unfaithful ones."""

from math import exp, log, nextafter
from pathlib import Path
from random import Random

import pytest
from report_helpers import both_case, crack_case, narrative_reply, strength_case, template_reply

from baulens.config import ReportConfig, load_config
from baulens.report.clients import FakeClient, LLMError
from baulens.report.completeness import check_completeness
from baulens.report.facts import build_facts, is_near_crack_threshold
from baulens.report.faithfulness import check_sections
from baulens.report.generate import (
    generate_report,
    generate_template,
    generation_options,
    input_sha256,
)
from baulens.report.prompting import (
    ChatMessage,
    DraftError,
    draft_schema,
    initial_messages,
    load_prompt,
    parse_draft,
    required_sections,
)
from baulens.report.replay import (
    RecordingClient,
    ReplayClient,
    load_records,
    replay_path,
    write_records,
)
from baulens.report.schemas import DISCLAIMER, InspectionReport, ReportDraft
from baulens.report.template import template_draft
from baulens.schemas import InspectionInput

# These tests exercise the opt-in LLM path; the template default has its own test.
CONFIG = load_config(Path("configs/report.yaml"), ReportConfig).model_copy(
    update={"narrative_source": "llm"}
)
FREE = CONFIG.model_copy(update={"generation_mode": "free"})


def faithful_reply(case: InspectionInput, **changes: str) -> str:
    return template_reply(case, **changes)


def test_prompt_lists_the_facts_and_sections() -> None:
    sheet = build_facts(both_case(in_training_domain=False))
    system, user = initial_messages(sheet, load_prompt())
    assert system.role == "system" and "Erfinde keine Zahlen" in system.content
    assert "Prognostizierte Druckfestigkeit: 61,9 MPa" in user.content
    assert "Risswahrscheinlichkeit: 93,1 %" in user.content
    assert "außerhalb des Wertebereichs der Trainingsdaten" in user.content
    assert "- rissbefund:" in user.content
    assert load_prompt().prompt_version.startswith("report-v2+")
    assert "Alle Eingaben liegen im Wertebereich" not in user.content


def test_schema_requires_exactly_the_sections_of_the_case() -> None:
    assert required_sections(build_facts(strength_case())) == (
        "zusammenfassung",
        "druckfestigkeit",
        "einschraenkungen",
        "empfehlung",
    )
    schema = draft_schema(build_facts(crack_case()))
    assert schema["required"] == ["zusammenfassung", "rissbefund", "einschraenkungen", "empfehlung"]
    assert schema["additionalProperties"] is False


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("not json", "kein gültiges JSON"),
        ("[]", "JSON-Objekt erwartet"),
        ('{"zusammenfassung": "x"}', "fehlende Felder"),
        (
            '{"zusammenfassung": "x", "rissbefund": "y", "einschraenkungen": "z", '
            '"empfehlung": "w", "druckfestigkeit": "v"}',
            "unzulässige Felder",
        ),
        (
            '{"zusammenfassung": " ", "rissbefund": "y", "einschraenkungen": "z", '
            '"empfehlung": "w"}',
            "zusammenfassung",
        ),
    ],
)
def test_parse_draft_rejects_invalid_replies(text: str, message: str) -> None:
    with pytest.raises(DraftError, match=message):
        parse_draft(text, build_facts(crack_case()))


def test_faithful_reply_is_accepted_and_delivered() -> None:
    case = both_case()
    client = FakeClient([faithful_reply(case)], model="fake-a")
    result = generate_report(case, client, FREE)
    assert result.status == "accepted"
    assert result.source == "fake"
    assert result.delivered.generator == "fake-a"
    assert result.delivered.disclaimer == DISCLAIMER
    assert not result.fallback_used
    assert result.completeness is not None and result.completeness.score == 1.0
    assert len(client.calls) == 1
    assert result.input_sha256 == input_sha256(case)


def test_corrective_retry_lists_the_offending_numbers() -> None:
    case = both_case()
    bad = faithful_reply(case, empfehlung="Es sind 3 Bohrkerne nach 7 Tagen zu entnehmen.")
    client = FakeClient([bad, faithful_reply(case)])
    result = generate_report(case, client, FREE)
    assert result.status == "accepted"
    assert [attempt.kind for attempt in result.attempts] == ["initial", "correction"]
    assert result.initial_faithfulness is not None
    assert len(result.initial_faithfulness.violations) == 2
    correction = client.calls[1][-1].content
    assert "„3“" in correction and "„7 Tagen“" in correction
    assert client.calls[1][-2] == ChatMessage(role="assistant", content=bad)


def test_persistently_unfaithful_report_is_rejected_never_delivered() -> None:
    case = strength_case()
    bad = faithful_reply(case, zusammenfassung="Die Druckfestigkeit beträgt 65,3 MPa.")
    result = generate_report(case, FakeClient([bad, bad]), FREE)
    assert result.status == "rejected"
    assert result.fallback_used
    assert result.delivered.generator == "template"
    assert result.candidate is not None and "65,3" in result.candidate.draft.zusammenfassung
    assert result.faithfulness is not None and not result.faithfulness.faithful
    assert result.note is not None and "Vorlagentext" in result.note


def test_invalid_json_gets_one_schema_retry_then_fails_cleanly() -> None:
    case = crack_case()
    recovered = generate_report(case, FakeClient(["{", faithful_reply(case)]), FREE)
    assert recovered.status == "accepted"
    assert [attempt.kind for attempt in recovered.attempts] == ["initial", "schema_retry"]
    assert recovered.attempts[0].schema_error is not None

    failed = generate_report(case, FakeClient(["{", "{"]), FREE)
    assert failed.status == "invalid"
    assert failed.candidate is None and failed.completeness is None
    assert failed.delivered.generator == "template"


def test_invalid_correction_keeps_the_rejection() -> None:
    case = crack_case()
    bad = faithful_reply(case, empfehlung="Wiederholung in 6 Monaten.")
    result = generate_report(case, FakeClient([bad, "{", "{"]), FREE)
    assert result.status == "rejected"
    assert [attempt.kind for attempt in result.attempts] == [
        "initial",
        "correction",
        "schema_retry",
    ]


def test_service_errors_fall_back_to_the_template() -> None:
    result = generate_report(crack_case(), FakeClient([]), FREE)
    assert result.status == "error"
    assert result.delivered.generator == "template"
    assert result.note is not None and "fehlgeschlagen" in result.note


def test_template_report_is_faithful_and_complete() -> None:
    for case in (strength_case(), crack_case(0.2), both_case(in_training_domain=False)):
        result = generate_template(case)
        assert result.status == "template"
        assert result.faithfulness is not None and result.faithfulness.faithful
        assert result.completeness is not None and result.completeness.score == 1.0


@pytest.mark.parametrize(
    ("probability", "threshold", "near"),
    [
        (1.0, 0.954, False),
        (0.93, 0.954, True),
        (0.0, 0.046, False),
        (0.25, 0.5, False),
        (0.30, 0.5, True),
        (0.50, 0.5, True),
        (0.70, 0.5, True),
        (0.75, 0.5, False),
    ],
)
def test_template_crack_finding_uses_logit_distance(
    probability: float, threshold: float, near: bool
) -> None:
    result = generate_template(crack_case(probability, threshold))
    finding = result.delivered.draft.sections()["rissbefund"]
    assert ("liegt nahe an der Entscheidungsschwelle" in finding) is near
    assert ("Ergebnis der Klassifikation: Riss erkannt." in finding) is (probability >= threshold)


def test_logit_distance_boundary_is_exclusive() -> None:
    # Odds are exactly 3 at p = 0.75 and exactly 1 at the threshold.
    delta = log(3.0)
    assert is_near_crack_threshold(nextafter(0.75, 0.5), 0.5, delta=delta)
    assert not is_near_crack_threshold(0.75, 0.5, delta=delta)
    assert not is_near_crack_threshold(nextafter(0.75, 1.0), 0.5, delta=delta)


@pytest.mark.parametrize("threshold", [0.001, 0.1, 0.5, 0.954, 0.999])
def test_near_flag_is_monotone_in_logit_distance(threshold: float) -> None:
    rng = Random(42)
    distances = sorted([0.0, 5.0, *(rng.uniform(0.0, 5.0) for _ in range(100))])
    threshold_odds = threshold / (1.0 - threshold)
    flags = []
    for distance in distances:
        for direction in (-1, 1):
            odds = threshold_odds * exp(direction * distance)
            probability = odds / (1.0 + odds)
            flags.append(is_near_crack_threshold(probability, threshold, delta=1.0))
    assert flags[0] and not flags[-1]
    assert flags == sorted(flags, reverse=True)


@pytest.mark.parametrize(("delta", "near"), [(0.25, False), (1.0, True)])
def test_report_delta_applies_to_template_prompt_and_delivery(delta: float, near: bool) -> None:
    case = crack_case(0.93, 0.954)
    config = CONFIG.model_copy(update={"crack_near_threshold_logit_delta": delta})
    client = FakeClient([narrative_reply()])
    template = generate_report(case, client, config, narrative_source="template")
    assert not client.calls
    accepted = generate_report(case, client, config)
    fallback = generate_report(case, FakeClient([]), config)
    assert (template.status, accepted.status, fallback.status) == ("template", "accepted", "error")
    note = "liegt nahe an der Entscheidungsschwelle"
    assert (note in client.calls[0][1].content) is near
    for result in (template, accepted, fallback):
        assert (note in result.delivered.draft.sections()["rissbefund"]) is near


def test_completeness_flags_missing_facts_and_caveats() -> None:
    case = both_case(in_training_domain=False)
    sheet = build_facts(case)
    draft = ReportDraft(
        zusammenfassung="Die Druckfestigkeit beträgt 61,9 MPa.",
        druckfestigkeit="Prognose 61,9 MPa.",
        rissbefund="Es wurde kein Riss festgestellt.",
        einschraenkungen="Keine.",
        empfehlung="Keine.",
    )
    report = InspectionReport(case_id=case.case_id, draft=draft, generator="fake")
    result = check_completeness(report, check_sections(draft.sections(), sheet), sheet)
    missing = set(result.missing)
    assert {
        "interval_bounds",
        "interval_coverage",
        "age",
        "out_of_domain_warning",
        "testing_reference",
        "crack_probability",
        "crack_label",
        "patch_caveat",
        "visual_inspection",
    } <= missing
    assert "strength_point" not in missing and "estimate_caveat" not in missing
    assert 0 < result.score < 0.5


def test_recorded_replies_replay_the_same_path(tmp_path: Path) -> None:
    case = both_case()
    bad = faithful_reply(case, empfehlung="Wiederholung in 6 Monaten.")
    recorder = RecordingClient(FakeClient([bad, faithful_reply(case)], model="m:1b"))
    live = generate_report(case, recorder, FREE)
    path = replay_path(tmp_path, "m:1b")
    assert path.name == "m_1b.jsonl"
    write_records(path, recorder.records)
    records = load_records(path)
    assert [record.call for record in records] == [0, 1]
    assert records[0].prompt_version == load_prompt().prompt_version
    assert records[0].input_sha256 == input_sha256(case)

    replay = ReplayClient.from_directory(tmp_path, "m:1b")
    replayed = generate_report(case, replay, FREE)
    assert replayed.source == "replay"
    assert replayed.status == live.status == "accepted"
    assert replayed.delivered.draft == live.delivered.draft
    assert "Replay" in replayed.delivered.provenance
    assert [a.kind for a in replayed.attempts] == [a.kind for a in live.attempts]


def test_unknown_input_in_replay_mode_falls_back_and_says_so(tmp_path: Path) -> None:
    result = generate_report(crack_case(), ReplayClient.from_directory(tmp_path, "m"), FREE)
    assert result.status == "replay_miss"
    assert result.source == "replay"
    assert result.fallback_used and result.delivered.generator == "template"
    assert "Ersatz" in result.delivered.to_markdown()
    assert result.note is not None and "Keine aufgezeichnete Antwort" in result.note


def test_fake_client_rejects_missing_script() -> None:
    client = FakeClient(["a"])
    options = generation_options(CONFIG)
    client.generate([], {}, options)
    with pytest.raises(LLMError):
        client.generate([], {}, options)


@pytest.mark.parametrize(
    ("sentence", "consistent"),
    [
        ("Die Prognose liegt außerhalb des Wertebereichs der Trainingsdaten.", False),
        ("Die Prognose ist unsicher, wenn Eingaben außerhalb des Trainingsbereichs liegen.", True),
        ("Die Eingaben liegen nicht außerhalb des Wertebereichs der Trainingsdaten.", True),
        ("Die Eingaben liegen innerhalb des Wertebereichs der Trainingsdaten.", True),
    ],
)
def test_in_domain_case_must_not_be_declared_out_of_domain(sentence: str, consistent: bool) -> None:
    case = strength_case()
    sheet = build_facts(case)
    draft = template_draft(sheet).model_copy(update={"einschraenkungen": sentence})
    report = InspectionReport(case_id=case.case_id, draft=draft, generator="fake")
    result = check_completeness(report, check_sections(draft.sections(), sheet), sheet)
    item = next(item for item in result.items if item.name == "no_false_domain_warning")
    assert item.satisfied is consistent


def test_delivered_markdown_carries_its_provenance(tmp_path: Path) -> None:
    case = crack_case()
    live = generate_report(case, FakeClient([faithful_reply(case)], model="m"), FREE)
    assert "Experimentell" in live.delivered.to_markdown()
    narrative = generate_report(case, FakeClient([narrative_reply()], model="m"), CONFIG)
    assert "von Code erzeugt" in narrative.delivered.to_markdown()
    assert "Testausgabe von m" in narrative.delivered.to_markdown()
    template = generate_template(case).delivered.to_markdown()
    assert "Herkunft: Vorlagenbericht ohne Sprachmodell" in template


def test_replay_lookup_uses_the_full_input_identity(tmp_path: Path) -> None:
    case = crack_case()
    recorder = RecordingClient(FakeClient([narrative_reply()], model="m"))
    generate_report(case, recorder, CONFIG)
    write_records(replay_path(tmp_path, "m"), recorder.records)
    replay = ReplayClient.from_directory(tmp_path, "m")
    assert generate_report(case, replay, CONFIG).status == "accepted"
    assert case.image is not None
    changed = case.model_copy(update={"image": case.image.model_copy(update={"sha256": "a" * 64})})
    # Same messages (the hash is not in the prompt), but a different input: a miss.
    assert initial_messages(build_facts(changed), load_prompt("report_narrative_v1")) == (
        initial_messages(build_facts(case), load_prompt("report_narrative_v1"))
    )
    assert generate_report(changed, replay, CONFIG).status == "replay_miss"


def test_crack_finding_must_be_stated_explicitly() -> None:
    case = crack_case()
    sheet = build_facts(case)
    draft = template_draft(sheet).model_copy(
        update={
            "rissbefund": "Risswahrscheinlichkeit: 93,1 %. Entscheidungsschwelle: 50 %. "
            "Einzelner Bildausschnitt."
        }
    )
    report = InspectionReport(case_id=case.case_id, draft=draft, generator="fake")
    result = check_completeness(report, check_sections(draft.sections(), sheet), sheet)
    assert "crack_label" in result.missing and result.score < 1.0
