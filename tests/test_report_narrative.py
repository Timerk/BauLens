"""Narrative mode: the narrative check, the delivery contract and never-raise properties."""

import json
import random
from datetime import datetime
from pathlib import Path

import pytest
from report_helpers import NARRATIVE, both_case, crack_case, narrative_reply, strength_case

from baulens.config import ReportConfig, load_config
from baulens.report.clients import FakeClient
from baulens.report.facts import build_facts
from baulens.report.generate import generate_report
from baulens.report.narrative import check_narrative, check_narrative_text
from baulens.report.schemas import FACT_SECTIONS, NARRATIVE_SECTIONS, ReportResult
from baulens.report.template import template_facts
from baulens.schemas import (
    ConcreteMix,
    CrackPrediction,
    FeatureContribution,
    ImageMetadata,
    InspectionInput,
    StrengthPrediction,
)

# These tests exercise the opt-in LLM path; the template default has its own test.
CONFIG = load_config(Path("configs/report.yaml"), ReportConfig).model_copy(
    update={"narrative_source": "llm"}
)
FREE = CONFIG.model_copy(update={"generation_mode": "free"})


@pytest.mark.parametrize("text", [*NARRATIVE.values(),
    "Die Prognose der Druckfestigkeit ist eine Modellschätzung und keine Messung.",
    "Der Rissbefund beruht auf einem einzelnen Bildausschnitt; "
    "die Rissklassifikation ist zu prüfen.",
    "Eine normgerechte Druckfestigkeitsprüfung an Bohrkernen kann die Prognose bestätigen.",
    "Einfach zugängliche Bereiche sollten zuerst begutachtet werden.",
    # gemma3:4b, PB-001 of the laptop run: "Erstellung" was misread as "erst" + "el" (a fraction)
    "Die Erstellung des Berichts ersetzt keine Begutachtung; Ersteller ist das Modell.",
])  # fmt: skip
def test_accepts_narrative_without_numbers_or_findings(text: str) -> None:
    result = check_narrative_text(text)
    assert result.faithful, [(c.text, c.reason) for c in result.violations]


# All seven findings of the third review, as narrative text: the narrative check rejects
# them because the narrative may contain no numbers and no findings at all.
THIRD_REVIEW = [
    "Die Druckfestigkeit beträgt \u2212\u202f61,9 MPa.",
    "Die Risswahrscheinlichkeit beträgt 93,1 %\u2011Punkte. Riss erkannt.",
    "Der Beitrag des Zements beträgt 54,2 bis 69,6 MPa.",
    "Die Bildbreite beträgt 480 Pixel.",
    "Im Vergleich zum Zement beträgt der Wassergehalt 540 kg/m³.",
    "Risswahrscheinlichkeit: 93,1 % < 50 % (Entscheidungsschwelle). Riss erkannt.",
    "Die Druckfestigkeitsklasse lautet C30/37.",
    "Geprüft wurden in diesem Fall 999 Bohrkerne.",
    "Ein zwölfprozentiger Zuschlag ist erforderlich.",
    "Der Grenzwert ist ein Fünfzehntel.",
    "Die Druckfestigkeit beträgt {druckfestigkeit}.",
]
FINDINGS_AND_NUMERALS = [
    "Es wurde ein Riss erkannt.",
    "Das Bauteil ist rissfrei.",
    "Kein Riss.",
    "Die Risswahrscheinlichkeit liegt knapp über der Schwelle.",
    "Der Schwellenwert wurde unterschritten.",
    "Die Eingaben liegen außerhalb des Trainingsbereichs.",
    "Das Prognoseintervall ist breit.",
    "Die Druckfestigkeit ist ausreichend.",
    "Es ist eine dreifache Prüfung vorzusehen.",
    "Die erste Prüfung sollte vor Ort erfolgen.",
    "Ein halber Meter ist zu untersuchen.",
    "Geprüft wurden Ⅻ Bohrkerne.",
    "Geprüft wurden \uff19 Bohrkerne.",
    "Die Festigkeit liegt bei rund vierzig Megapascal.",
    "Die Prüfung erfolgt nach DIN EN 12390-3.",
    "Ein dreistufiges Vorgehen und eine einjährige Überwachung werden empfohlen.",
]


@pytest.mark.parametrize("text", THIRD_REVIEW + FINDINGS_AND_NUMERALS)
def test_rejects_numbers_braces_and_findings(text: str) -> None:
    assert not check_narrative_text(text).faithful


def test_typography_is_normalised_before_checking() -> None:
    hidden = "Die Prognose ist ​zwölf­prozentig unsicher."
    assert not check_narrative_text(hidden).faithful


@pytest.mark.parametrize("text", THIRD_REVIEW)
def test_review_examples_never_reach_a_delivered_narrative(text: str) -> None:
    case = both_case()
    reply = narrative_reply(bewertung=text)
    result = generate_report(case, FakeClient([reply, reply]), CONFIG)
    assert result.mode == "narrative" and result.status == "rejected"
    delivered = result.delivered.draft.sections()
    assert all(text not in value for value in delivered.values())
    assert "Vorlage" in result.delivered.provenance


def test_delivered_report_is_code_findings_plus_checked_narrative() -> None:
    case = both_case()
    sheet = build_facts(case)
    result = generate_report(case, FakeClient([narrative_reply()], model="m"), CONFIG)
    assert result.status == "accepted" and not result.fallback_used
    sections = result.delivered.draft.sections()
    # checker v5 (the default for new narratives) adds its fixed sentences to the findings
    assert {name: sections[name] for name in FACT_SECTIONS if name in sections} == template_facts(
        sheet, claim_notes=True
    )
    assert {name: sections[name] for name in NARRATIVE_SECTIONS} == NARRATIVE
    assert check_narrative({name: sections[name] for name in NARRATIVE_SECTIONS}).faithful
    assert "von Code erzeugt" in result.delivered.provenance
    assert "Testausgabe von m" in result.delivered.provenance
    assert result.completeness is not None and result.completeness.score >= 0.9


def test_corrective_retry_then_accept() -> None:
    case = strength_case()
    bad = narrative_reply(empfehlung="Es sind drei Bohrkerne zu entnehmen.")
    client = FakeClient([bad, narrative_reply()])
    result = generate_report(case, client, CONFIG)
    assert result.status == "accepted"
    assert [a.kind for a in result.attempts] == ["initial", "correction"]
    assert "drei" in client.calls[1][-1].content


@pytest.mark.parametrize("mode", ["free", "narrative"])
def test_json_integer_limit_is_a_draft_error(mode: str) -> None:
    """Review item 6: Python's integer digit limit must not escape retry and fallback."""
    huge = '{"zusammenfassung":' + "9" * 4301 + "}"
    result = generate_report(crack_case(), FakeClient([huge, huge]), CONFIG, mode=mode)  # type: ignore[arg-type]
    assert result.status == "invalid" and result.fallback_used
    assert all(attempt.schema_error for attempt in result.attempts)


@pytest.mark.parametrize("mode", ["free", "narrative"])
def test_long_metadata_and_huge_values_cannot_break_the_fallback(mode: str) -> None:
    """Review item 7: a 2100-character model name and an interval up to 1e31."""
    long_name = strength_case().model_copy(
        update={"strength": strength_case().strength.model_copy(update={"model_name": "a" * 2100})}  # type: ignore[union-attr]
    )
    huge = strength_case(lower_mpa=1.0, point_mpa=1e30, upper_mpa=1e31)
    for case in (long_name, huge):
        result = generate_report(case, FakeClient(["{}", "{}"]), CONFIG, mode=mode)  # type: ignore[arg-type]
        assert result.status == "invalid"
        assert result.delivered.draft.zusammenfassung


def test_non_finite_inputs_are_rejected_by_the_contract() -> None:
    with pytest.raises(ValueError, match="finite"):
        strength_case(lower_mpa=float("-inf"), point_mpa=1.0, upper_mpa=2.0)


def _random_text(rng: random.Random) -> str:
    alphabet = (
        'abcäöüß ABC 0123456789 ,.;:-\u2013\u2212%{}[]"\\\u202f\u2011⑨Ⅻ' + "Riss Schwelle zwölf "
    )
    return "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 120)))


def _random_reply(rng: random.Random) -> str:
    kind = rng.randrange(7)
    if kind == 0:
        return _random_text(rng)
    if kind == 1:
        return json.dumps(
            {name: _random_text(rng) for name in NARRATIVE_SECTIONS}, ensure_ascii=False
        )
    if kind == 2:
        return json.dumps({"zusammenfassung": rng.random(), "x": [1, 2, {"y": None}]})
    if kind == 3:
        return "[" * rng.randint(1, 3000)
    if kind == 4:
        return '{"bewertung":' + "9" * rng.randint(4000, 5000) + "}"
    if kind == 5:
        return json.dumps({name: "a" * rng.randint(1, 5000) for name in NARRATIVE_SECTIONS})
    return narrative_reply()


def _random_case(rng: random.Random, index: int) -> InspectionInput:
    def value(low: float, high: float) -> float:
        return rng.choice([rng.uniform(low, high), low, high, round(rng.uniform(low, high), 9)])

    has_strength, has_crack = rng.choice([(True, False), (False, True), (True, True)])
    mix = strength = image = crack = None
    if has_strength:
        mix = ConcreteMix(
            cement=value(0.001, 1000), blast_furnace_slag=value(0, 600), fly_ash=value(0, 400),
            water=value(0.001, 400), superplasticizer=value(0, 60),
            coarse_aggregate=value(0.001, 1600), fine_aggregate=value(0.001, 1300),
            age_days=rng.randint(1, 3650),
        )  # fmt: skip
        bounds = sorted(rng.choice([rng.uniform(-1e6, 1e6), 1e30, -1e30, 0.0]) for _ in range(3))
        strength = StrengthPrediction(
            lower_mpa=bounds[0], point_mpa=bounds[1], upper_mpa=bounds[2],
            interval_coverage=rng.uniform(0.01, 0.99), interval_method=_random_text(rng) or "m",
            in_training_domain=rng.random() < 0.5,
            top_features=[
                FeatureContribution(
                    feature=rng.choice(["cement", "age_days", "x1"]),
                    value=rng.uniform(-1e3, 1e3),
                    contribution_mpa=rng.uniform(-50, 50),
                )
                for _ in range(rng.randint(0, 3))
            ],
            model_name="m" * rng.randint(1, 2500), model_version=_random_text(rng) or "v",
        )  # fmt: skip
    if has_crack:
        threshold = rng.uniform(0.001, 0.999)
        probability = rng.choice([rng.random(), threshold, min(1.0, threshold + 1e-12)])
        crack = CrackPrediction(
            crack_probability=probability, threshold=threshold,
            label="crack" if probability >= threshold else "no_crack",
            model_name=_random_text(rng) or "c", model_version="v1",
        )  # fmt: skip
        image = ImageMetadata(
            filename=("f" * rng.randint(1, 250)) + ".jpg", width_px=rng.randint(1, 10**6),
            height_px=rng.randint(1, 10**6),
            captured_at=(
                datetime(2026, 1, 1, 0, 0, rng.randint(0, 59)) if rng.random() < 0.5 else None
            ),
            element=(_random_text(rng)[:120] or None),
        )  # fmt: skip
    return InspectionInput(
        case_id=f"PB-R{index}", mix=mix, strength=strength, image=image, crack=crack
    )


@pytest.mark.parametrize("seed", range(60))
def test_generate_report_never_raises(seed: int) -> None:
    """Property-style: random schema-valid inputs and garbage replies always give a result."""
    rng = random.Random(seed)
    case = _random_case(rng, seed)
    replies = [_random_reply(rng) for _ in range(4)]
    for mode in ("narrative", "free"):
        result = generate_report(case, FakeClient(replies), CONFIG, mode=mode)  # type: ignore[arg-type]
        assert isinstance(result, ReportResult)
        assert result.delivered.draft.zusammenfassung
        if mode == "narrative" and result.status == "accepted":
            narrative = {
                n: t
                for n, t in result.delivered.draft.sections().items()
                if n in NARRATIVE_SECTIONS
            }
            assert check_narrative(narrative).faithful
        if result.status != "accepted":
            assert result.fallback_used


def test_default_report_uses_no_language_model() -> None:
    """Product default (API and `report generate`): code findings plus the template narrative.

    The LLM narrative is an explicit, experimental opt-in.
    """
    default = load_config(Path("configs/report.yaml"), ReportConfig)
    assert default.narrative_source == "template"
    case = both_case()
    client = FakeClient([narrative_reply()], model="m")
    result = generate_report(case, client, default)
    assert client.calls == []
    assert result.status == "template" and result.source == "template"
    assert result.narrative_source == "template" and result.model is None
    sections = result.delivered.draft.sections()
    assert {n: sections[n] for n in FACT_SECTIONS if n in sections} == template_facts(
        build_facts(case)
    )
    assert "Experimentell" not in result.delivered.provenance

    opted_in = generate_report(case, client, default, narrative_source="llm")
    assert opted_in.status == "accepted" and opted_in.narrative_source == "llm_experimental"
    assert "Experimentell (Sprachmodell" in opted_in.delivered.provenance
