"""Checker v2: units, whole tokens, malformed numbers and inline citations (review round 1)."""

import pytest

from baulens.retrieval.checker import check_answer
from baulens.retrieval.chunking import Chunk

SOURCE = Chunk(
    id="beton#1",
    doc_id="beton",
    title="Beton",
    section="Einleitung",
    text="Die Betondeckung beträgt 2,5 mm, die Festigkeit 4 N/mm². Stichtag ist der 11.01.2020. "
    "Geregelt in DIN EN 206-1. Es gibt 1000 Proben und 5 Serien, 1.000 Würfel und 2,5 MPa. "
    "Das C³-Projekt läuft.",
)
OTHER = Chunk(id="rueckprallhammer#26", doc_id="r", title="R", section="Einleitung", text="x")
SHORT = Chunk(id="rueckprallhammer#2", doc_id="r", title="R", section="Einleitung", text="y")
RETRIEVED = {chunk.id: chunk for chunk in (SOURCE, SHORT)}


def _kinds(answer: str, *, version: int = 2) -> set[str]:
    check = check_answer(answer, ["beton#1"], RETRIEVED, version=version)  # type: ignore[arg-type]
    return {violation.kind for violation in check.violations}


@pytest.mark.parametrize(
    ("answer", "kind"),
    [
        ("Sie beträgt 2,5 cm.", "unsupported_number"),  # wrong unit
        ("Die Festigkeit beträgt 4 N/mm³.", "unsupported_number"),  # wrong unit exponent
        ("Stichtag ist der 1.01.2020.", "unsupported_number"),  # date inside another date
        ("Geregelt in DIN EN 206.", "unsupported_number"),  # standard inside another one
        ("Es gibt 1.000.5 Proben.", "malformed_number"),  # not read as 1000 and 5
        ("Quelle [mauerwerk#20]: 2,5 mm.", "unretrieved_citation"),  # inline ID not retrieved
        ("Siehe rueckprallhammer#26: 2,5 mm.", "unretrieved_citation"),  # not cut to #2 + "6"
        ("Es sind 61.9 MPa.", "foreign_number"),
    ],
)
def test_v2_rejects(answer: str, kind: str) -> None:
    assert kind in _kinds(answer)


@pytest.mark.parametrize(
    "answer",
    [
        "Sie beträgt 2,5 mm.",
        "Die Festigkeit beträgt 4 MPa.",  # N/mm² and MPa are one unit
        "Stichtag ist der 11.01.2020.",
        "Geregelt in DIN EN 206-1.",
        "Es gibt 1.000 Würfel und 2,5 MPa.",  # grouping and decimal comma still work
        "Es gibt 1000 Proben [beton#1] und 5 Serien [1].",  # inline ID and footnote ignored
        "Das C³-Projekt läuft (rueckprallhammer#2).",
    ],
)
def test_v2_accepts(answer: str) -> None:
    assert _kinds(answer) == set()


def test_v1_is_unchanged_for_the_recorded_replies() -> None:
    # v1 produced the recordings and must keep its known gaps so that they replay exactly.
    assert _kinds("Sie beträgt 2,5 cm.", version=1) == set()
    assert _kinds("Es gibt 1.000.5 Proben.", version=1) == set()
    assert "unsupported_number" in _kinds("Es sind 2,5 mm [1].", version=1)


def _check(answer: str, source: str) -> set[str]:
    chunk = Chunk(id="beton#1", doc_id="beton", title="Beton", section="Einleitung", text=source)
    check = check_answer(answer, ["beton#1"], {"beton#1": chunk}, version=2)
    return {f"{violation.kind}:{violation.text}" for violation in check.violations}


@pytest.mark.parametrize(
    ("answer", "source"),
    [
        ("Der Abstand beträgt 4  cm.", "Der Abstand beträgt 4 mm."),  # double space
        ("Es sind 4 ℃.", "Es sind 4 %."),  # U+2103 is °C, not %
        ("Die Last beträgt 4 N.", "Die Last beträgt 4 kN (= Messwert 4)."),  # bare 4 elsewhere
        ("Die Last beträgt 4 kN.", "Der Anteil beträgt 4 %."),
        ("Es sind 4 °C.", "Es sind 4 %."),
        ("Nach DIN EN 206.", "Nach DIN EN 206:2014."),  # edition must match
        ("Nach DIN EN 206.", "Nach DIN EN 206-1."),  # part must match
        ("Nach DIN EN 1992-1-1.", "Nach DIN EN 1992-1-1/NA."),  # national annex must match
        ("Es gibt 1000,,5 Proben.", "Es gibt 1000 Proben und 5 Serien."),  # repeated separator
        ("Die Festigkeit beträgt [999] MPa.", "Die Festigkeit beträgt 4 MPa."),  # not a footnote
        ("Die Festigkeit beträgt [999].", "Die Festigkeit beträgt 4 MPa."),  # value position
        ("Quelle [beton#1-extra]: 4 MPa.", "Die Festigkeit beträgt 4 MPa."),  # not an exact ID
    ],
)
def test_v2_round_two_rejects(answer: str, source: str) -> None:
    assert _check(answer, source)


@pytest.mark.parametrize(
    ("answer", "source"),
    [
        ("Es sind 4 ℃.", "Es sind 4 °C."),
        ("Es sind 4 Grad Celsius.", "Es sind 4 °C."),
        ("Es sind 2 N/mm2.", "Es sind 2 N/mm²."),
        ("Es sind 2 MPa.", "Es sind 2 N/mm2."),
        ("Es sind 20 N/mm².", "wenigstens 20 Newton pro Quadratmillimeter"),
        ("Die Last beträgt 4 kN.", "Die Last beträgt 4 kN (= Messwert 4)."),
        ("Klassen mit 32,5 MPa und 42,5 MPa.", "Klassen mit 32,5, 42,5 und 52,5 MPa."),
        ("Nach DIN EN 206:2014.", "Nach DIN EN 206:2014."),
        ("Nach EN 206-1.", "Nach DIN EN 206-1."),  # the national prefix is optional
        ("Die Festigkeit beträgt 4 MPa [1].", "Die Festigkeit beträgt 4 MPa."),  # footnote
        ("Quelle [beton#1]: 4 MPa.", "Die Festigkeit beträgt 4 MPa."),
    ],
)
def test_v2_round_two_accepts(answer: str, source: str) -> None:
    assert _check(answer, source) == set()


@pytest.mark.parametrize(
    ("answer", "source", "passes"),
    [
        ("Abstand 4\tcm.", "Abstand 4 mm.", False),  # a tab is whitespace too
        ("Es sind 4 N/mm^2.", "Es sind 4 N/mm².", True),  # ^2 is an exponent
        ("Es sind 4 N/mm^2.", "Es sind 4 N/mm^3 und 2 Proben.", False),  # not the number 2
        ("Nach iso 9001.", "Seit 9001 Jahren.", False),  # prefix in any case
        ("Nach ISO 9001.", "Nach iso 9001.", True),
        ("Nach EN 206:2013.", "Nach EN 206:2013+A2:2021.", False),  # amendment differs
        ("Nach EN 206:2013+A2:2021.", "Nach EN 206:2013+A2:2021.", True),
        ("Es sind [4] MPa.", "Es sind 4 Proben und 9 MPa.", False),  # read as 4 MPa
        ("Es sind [4] MPa.", "Es sind 4 MPa.", True),
        ("Der Messwert ist: [999].", "Der Messwert ist 4.", False),  # a value after ":"
        ("Quelle [BETON#1]: 4 MPa.", "Es sind 4 MPa.", False),  # exact case
        ("Quelle [beton#1/foo]: 4 MPa.", "Es sind 4 MPa.", False),  # ID ends at "]" only
        ("Es sind 4 MPa (beton#1).", "Es sind 4 MPa.", True),
        ("Klasse C30/37.", "Klassen C30/40 und C28/37.", False),  # one class, not 30 and 37
        ("Klasse C30/37.", "Klasse C30/37 und C35/45.", True),
        ("Klasse LC25/28.", "Klasse C25/28.", False),
        ("Klasse LC25/28.", "Klasse LC 25/28.", True),
    ],
)
def test_v2_round_three(answer: str, source: str, passes: bool) -> None:
    assert (_check(answer, source) == set()) is passes


def test_q23_depends_on_the_spelled_out_unit_alias(monkeypatch: pytest.MonkeyPatch) -> None:
    # The alias table was added after q23's test failure was inspected; without it the
    # q23 pattern is rejected (results page, "Post-hoc re-check").
    answer, source = "Es sind 20 N/mm².", "wenigstens 20 Newton pro Quadratmillimeter"
    assert _check(answer, source) == set()
    monkeypatch.setattr("baulens.retrieval.checker._UNIT_WORDS", ())
    assert _check(answer, source)
