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
