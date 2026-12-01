import json
from collections.abc import Sequence
from pathlib import Path

import pytest
from retrieval_helpers import smoke_config

from baulens.report.clients import FakeClient, LLMError
from baulens.report.prompting import ChatMessage
from baulens.report.replay import RecordingClient, ReplayClient
from baulens.retrieval.answering import (
    REFUSAL,
    REJECTED,
    UNAVAILABLE,
    answer_question,
    answer_schema,
    input_sha256,
    load_prompt,
)
from baulens.retrieval.checker import check_answer, describe
from baulens.retrieval.chunking import Chunk

CHUNKS = [
    Chunk(
        id="beton#3",
        doc_id="beton",
        title="Beton",
        section="Herstellung",
        text="Für einen Kubikmeter C25/30 braucht man ungefähr 300 kg Zement und 180 l Wasser. "
        "Die Betontemperatur soll zwischen +5 °C und +30 °C liegen.",
    ),
    Chunk(
        id="rueckprallhammer#4",
        doc_id="rueckprallhammer",
        title="Rückprallhammer",
        section="Durchführung",
        text="Es sind mindestens neun Prüfpunkte notwendig (DIN EN 12504-2). Die Rohstoffe "
        "werden bei etwa 1.450 °C erhitzt.",
    ),
    Chunk(
        id="zement#1",
        doc_id="zement",
        title="Zement",
        section="Einleitung",
        text="CEM III. Das C³-Projekt nennt DIN EN 4500.",
    ),
]
BY_ID = {chunk.id: chunk for chunk in CHUNKS}


def reply(answerable: bool, answer: str, sources: Sequence[str]) -> str:
    return json.dumps({"beantwortbar": answerable, "antwort": answer, "quellen": list(sources)})


@pytest.mark.parametrize(
    "answer",
    [
        "Etwa 300 kg Zement und 180 l Wasser.",
        "Zwischen +5 °C und +30 °C.",
        "Mindestens neun Prüfpunkte.",
        "Mindestens 9 Prüfpunkte nach DIN EN 12504-2.",
        "Bei etwa 1450 °C (siehe rueckprallhammer#4).",
        "Für C25/30.",
        "Das Projekt C³ wird gefördert.",
    ],
)
def test_supported_answers_pass(answer: str) -> None:
    check = check_answer(answer, ["beton#3", "rueckprallhammer#4", "zement#1"], BY_ID)
    assert check.passed, describe(check)


@pytest.mark.parametrize(
    ("answer", "citations", "kind"),
    [
        ("Etwa 350 kg Zement.", ["beton#3"], "unsupported_number"),
        ("Etwa 300.5 kg Zement.", ["beton#3"], "foreign_number"),
        ("Mindestens zehn Prüfpunkte.", ["rueckprallhammer#4"], "unsupported_number"),
        ("Etwa 300 kg Zement.", ["rueckprallhammer#4"], "unsupported_number"),  # wrong chunk
        ("Etwa 300 kg Zement.", [], "no_citation"),
        ("Etwa 300 kg Zement.", ["beton#99"], "unretrieved_citation"),
        ("Nach DIN EN 206.", ["beton#3"], "unsupported_number"),
        ("Bei -5 °C.", ["beton#3"], "unsupported_number"),
        ("Ein CEM II.", ["zement#1"], "unsupported_number"),
        ("Nach DIN EN 450.", ["zement#1"], "unsupported_number"),
        ("", ["beton#3"], "empty_answer"),
    ],
)
def test_unsupported_answers_fail(answer: str, citations: list[str], kind: str) -> None:
    check = check_answer(answer, citations, BY_ID)
    assert not check.passed
    assert kind in {violation.kind for violation in check.violations}
    assert describe(check)


def test_schema_restricts_citations_to_the_retrieved_ids() -> None:
    schema = answer_schema(["a#1", "b#2"])
    assert schema["properties"]["quellen"]["items"]["enum"] == ["a#1", "b#2"]
    assert schema["required"] == ["beantwortbar", "antwort", "quellen"]


def _answer(client: FakeClient | RecordingClient | ReplayClient, tmp_path: Path):  # type: ignore[no-untyped-def]
    return answer_question(
        "q01",
        "Wie viel Zement braucht ein Kubikmeter C25/30?",
        CHUNKS,
        client,
        smoke_config(tmp_path),
    )


def test_checked_answer_is_delivered_with_its_citations(tmp_path: Path) -> None:
    client = FakeClient([reply(True, "Etwa 300 kg Zement.", ["beton#3", "beton#3"])])
    result = _answer(client, tmp_path)
    assert result.status == "answered"
    assert result.delivered == "Etwa 300 kg Zement."
    assert result.citations == ["beton#3"]
    assert result.calls == 1
    prompt = client.calls[0][1].content
    assert "[beton#3] Beton \u2013 Herstellung" in prompt
    assert "Frage: Wie viel Zement" in prompt


def test_refusal_is_delivered_as_refusal(tmp_path: Path) -> None:
    result = _answer(FakeClient([reply(False, "", [])]), tmp_path)
    assert (result.status, result.delivered, result.first_check) == ("refused", REFUSAL, None)


def test_a_failed_check_gets_one_correction(tmp_path: Path) -> None:
    client = FakeClient(
        [reply(True, "Etwa 350 kg Zement.", ["beton#3"]), reply(True, "Etwa 300 kg.", ["beton#3"])]
    )
    result = _answer(client, tmp_path)
    assert result.status == "answered"
    assert result.first_check is not None and not result.first_check.passed
    assert [attempt.kind for attempt in result.attempts] == ["initial", "correction"]
    assert "„350 kg“ steht in keinem" in client.calls[1][-1].content


def test_an_answer_that_fails_twice_is_never_delivered(tmp_path: Path) -> None:
    client = FakeClient([reply(True, "Etwa 350 kg.", ["beton#3"])] * 2)
    result = _answer(client, tmp_path)
    assert (result.status, result.delivered) == ("rejected", REJECTED)
    assert result.citations == []
    assert result.model_answer == "Etwa 350 kg."


def test_invalid_json_gets_one_schema_retry(tmp_path: Path) -> None:
    ok = _answer(FakeClient(["kein JSON", reply(True, "Etwa 300 kg.", ["beton#3"])]), tmp_path)
    assert (ok.status, ok.calls, ok.attempts[1].kind) == ("answered", 2, "schema_retry")
    bad = _answer(FakeClient(["kein JSON", "[]"]), tmp_path)
    assert (bad.status, bad.delivered) == ("invalid", REJECTED)
    extra = _answer(FakeClient(['{"beantwortbar": true}'] * 2), tmp_path)
    assert extra.status == "invalid"


def test_service_errors_are_refusals(tmp_path: Path) -> None:
    def fail(messages: Sequence[ChatMessage]) -> str:
        raise LLMError("down")

    result = _answer(FakeClient(fail), tmp_path)
    assert (result.status, result.delivered, result.note) == ("error", UNAVAILABLE, "down")


def test_recorded_replies_replay_the_same_path(tmp_path: Path) -> None:
    recorder = RecordingClient(
        FakeClient([reply(True, "Etwa 350 kg.", ["beton#3"]), reply(True, "300 kg.", ["beton#3"])])
    )
    live = _answer(recorder, tmp_path)
    assert [record.case_id for record in recorder.records] == ["q01", "q01"]
    assert recorder.records[0].input_sha256 == input_sha256(
        "Wie viel Zement braucht ein Kubikmeter C25/30?", CHUNKS
    )
    assert recorder.records[0].prompt_version == load_prompt().prompt_version
    replay = ReplayClient("fake", recorder.records)
    replayed = _answer(replay, tmp_path)
    assert replayed.status == live.status == "answered"
    assert replayed.delivered == live.delivered
    assert replayed.source == "replay"
    other = answer_question("q01", "Andere Frage?", CHUNKS, replay, smoke_config(tmp_path))
    assert other.status == "replay_miss"
