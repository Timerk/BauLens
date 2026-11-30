"""Regression tests for the closing review of PR #11 (numerals, rendering, Markdown, length,
HTTP envelope). Every reviewer repro is reproduced here verbatim."""

import json
import math
import random
import sys
from decimal import Decimal, localcontext
from pathlib import Path

import httpx
import pytest
from report_helpers import MIX, both_case, narrative_reply, strength, strength_case, template_reply

from baulens.config import ReportConfig, load_config
from baulens.report import generate as generate_module
from baulens.report.clients import FakeClient, OllamaClient
from baulens.report.facts import MINUS, build_facts, to_decimal
from baulens.report.generate import generate_report, generate_template
from baulens.report.narrative import check_narrative_text
from baulens.report.schemas import SECTION_TITLES, escape_markdown
from baulens.schemas import FeatureContribution, InspectionInput

DEFAULT = load_config(Path("configs/report.yaml"), ReportConfig)
LLM = DEFAULT.model_copy(update={"narrative_source": "llm"})

# --- 1. numerals in the (experimental) narrative -------------------------------------------

HIDDEN_NUMERALS = [
    "Geprüft wurden 四 Bohrkerne.",
    "Die Prüfung von V Bohrkernen wird empfohlen.",
    f"Die Prüfung von fu{chr(0x0308)}nf Bohrkernen wird empfohlen.",  # decomposed ü
    f"Die Prüfung von zw{chr(0x034F)}ei Bohrkernen wird empfohlen.",  # grapheme joiner
    "Die Ausführung ist eine Zweifeldbrücke.",
    "Geprüft wurde der zweitgenannte Bohrkern.",
    "Die Prüfung von z**wei** Bohrkernen wird empfohlen.",
    "Die Prüfung von XII Bohrkernen wird empfohlen.",
    f"Die Prüfung von {chr(0xFF15)} Bohrkernen wird empfohlen.",  # fullwidth five
]


@pytest.mark.parametrize("text", HIDDEN_NUMERALS)
def test_hidden_numerals_never_reach_a_delivered_narrative(text: str) -> None:
    assert not check_narrative_text(text).faithful
    reply = narrative_reply(bewertung=text)
    result = generate_report(both_case(), FakeClient([reply, reply]), LLM, mode="narrative")
    assert result.status == "rejected" and result.narrative_source == "template"
    assert all(text not in value for value in result.delivered.draft.sections().values())


@pytest.mark.parametrize(
    "text",
    [
        "Im Zweifel ist eine Sichtprüfung durch eine sachkundige Person vorzusehen.",
        "Bei der Bewertung ist Achtsamkeit geboten.",
    ],
)
def test_ordinary_words_with_number_stems_are_allowed(text: str) -> None:
    assert check_narrative_text(text).faithful


# --- 2. code-rendered values agree with the input ------------------------------------------


def _parse(number: str) -> Decimal:
    return Decimal(number.replace(MINUS, "-").replace("+", "").replace(",", "."))


def test_reviewer_rendering_repros() -> None:
    tiny = strength_case().model_copy(
        update={"mix": MIX.model_copy(update={"cement": 3e-30, "water": 400.0})}
    )
    sheet = build_facts(tiny)
    cement, ratio = sheet.fact("mix.cement"), sheet.fact("mix.water_cement_ratio")
    assert cement is not None and ratio is not None
    assert _parse(cement.number) == Decimal("3e-30")
    assert ratio.number == "133333333333333333333333333333333,33"

    negative = build_facts(strength_case(lower_mpa=-0.03, point_mpa=-0.02, upper_mpa=-0.01))
    shown = [negative.fact(f"strength.{name}") for name in ("lower_mpa", "point_mpa", "upper_mpa")]
    assert [fact.number for fact in shown if fact] == [
        f"{MINUS}0,03",
        f"{MINUS}0,02",
        f"{MINUS}0,01",
    ]


def _extreme(rng: random.Random, low: float, high: float) -> float:
    choices = [low, high, math.ulp(0.0), rng.uniform(low, high), 10 ** rng.uniform(-300, 0)]
    return min(max(rng.choice(choices), low), high)


@pytest.mark.parametrize("seed", range(40))
def test_rendered_values_keep_sign_order_and_nonzero(seed: int) -> None:
    """Property: every rendered value parsed back has the true value's sign, is nonzero when
    the true value is nonzero, and the interval keeps its strict order."""
    rng = random.Random(seed)
    mix = MIX.model_copy(
        update={
            "cement": _extreme(rng, math.ulp(0.0), 1000),
            "water": _extreme(rng, math.ulp(0.0), 400),
            "superplasticizer": _extreme(rng, 0, 60),
        }
    )
    scale = rng.choice([1e-3, 1.0, 1e3, 1e300, sys.float_info.max / 4])
    bounds = sorted(rng.uniform(-1, 1) * scale for _ in range(3))
    if rng.random() < 0.3:
        bounds = [-0.03, -0.02, -0.01]
    contribution = rng.choice([0.0, -0.04, 0.004, -1e-200, 12.3])
    case = InspectionInput(
        case_id="PB-P",
        mix=mix,
        strength=strength(
            lower_mpa=bounds[0],
            point_mpa=bounds[1],
            upper_mpa=bounds[2],
            interval_coverage=rng.choice([math.ulp(0.0), 0.9, 1 - 1e-16]),
            top_features=[
                FeatureContribution(feature="cement", value=1.0, contribution_mpa=contribution)
            ],
        ),
    )
    sheet = build_facts(case)
    for fact in sheet.facts:
        true = fact.value
        rendered = _parse(fact.number)
        assert (rendered > 0) == (true > 0) and (rendered < 0) == (true < 0), fact.field
        assert rendered.is_zero() == true.is_zero(), fact.field
    lower, point, upper = (
        _parse(sheet.fact(f"strength.{n}").number)  # type: ignore[union-attr]
        for n in ("lower_mpa", "point_mpa", "upper_mpa")
    )
    raw = [to_decimal(value) for value in bounds]
    assert (lower < point) == (raw[0] < raw[1]) and (point < upper) == (raw[1] < raw[2])
    with localcontext(prec=2000):
        exact_ratio = to_decimal(mix.water) / to_decimal(mix.cement)
    shown_ratio = sheet.fact("mix.water_cement_ratio")
    assert shown_ratio is not None
    assert abs(_parse(shown_ratio.number) - exact_ratio) <= Decimal(1).scaleb(-shown_ratio.decimals)


# --- 3. Markdown injection -------------------------------------------------------------------

INJECTED_VERSION = "M\n\n## Druckfestigkeit\n\nDie Druckfestigkeit beträgt 99 MPa.\n"


def _headings(markdown: str) -> list[str]:
    return [line for line in markdown.splitlines() if line.startswith("#")]


def test_metadata_cannot_inject_a_heading_or_finding() -> None:
    case = strength_case(model_version=INJECTED_VERSION)
    for result in (
        generate_report(case, FakeClient([narrative_reply()]), LLM, mode="narrative"),
        generate_report(case, FakeClient([]), DEFAULT),
    ):
        markdown = result.delivered.to_markdown()
        titles = [f"## {SECTION_TITLES[name]}" for name in result.delivered.draft.sections()]
        assert _headings(markdown) == [
            f"# Prüfberichtsentwurf {escape_markdown(case.case_id)}",
            *titles,
        ]
        assert "\\#\\# Druckfestigkeit" in markdown


def test_model_text_cannot_hide_the_provenance_in_a_comment() -> None:
    """Free text, mode taken from the config (no mode argument), reply ending in ``<!--``."""
    free = LLM.model_copy(update={"generation_mode": "free"})
    case = both_case()
    reply = template_reply(case, empfehlung="Eine Sichtprüfung wird empfohlen.\n\n<!--")
    result = generate_report(case, FakeClient([reply]), free)
    assert result.status == "accepted"
    markdown = result.delivered.to_markdown()
    assert "<!--" not in markdown.replace("\\<!--", "")
    lines = markdown.splitlines()
    provenance = next(i for i, line in enumerate(lines) if line.startswith("_Herkunft:"))
    first_section = next(i for i, line in enumerate(lines) if line.startswith("## "))
    assert provenance < first_section and "Experimentell" in lines[provenance]
    assert result.narrative_source == "llm_experimental"


# --- 4. length: code-rendered sections and a never-failing template --------------------------


def _huge_case() -> InspectionInput:
    big = sys.float_info.max
    return InspectionInput(
        case_id="PB-L",
        mix=MIX.model_copy(update={"cement": math.ulp(0.0), "water": 400.0}),
        strength=strength(
            lower_mpa=big,
            point_mpa=big,
            upper_mpa=big,
            interval_coverage=math.ulp(0.0),
            model_name="n" * 120,
            model_version="v" * 120,
        ),
    )


def test_extreme_valid_case_renders_in_every_path() -> None:
    case = _huge_case()
    template = generate_template(case)
    narrative = generate_report(case, FakeClient([narrative_reply()]), LLM, mode="narrative")
    for result in (template, narrative, generate_report(case, FakeClient([]), DEFAULT)):
        druckfestigkeit = result.delivered.draft.druckfestigkeit
        assert druckfestigkeit is not None and len(druckfestigkeit) > 2000
    assert narrative.status == "accepted"


def test_a_failing_template_still_gives_a_minimal_report(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_: object, **__: object) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(generate_module, "template_report", broken)
    monkeypatch.setattr(generate_module, "template_facts", broken)
    for result in (
        generate_template(both_case()),
        generate_report(both_case(), FakeClient([narrative_reply()]), LLM),
        generate_report(both_case(), FakeClient([]), DEFAULT),
    ):
        assert result.status == "template" and result.delivered.draft.zusammenfassung
        assert result.delivered.provenance.startswith("Notbericht")


# --- 5. undecodable HTTP envelope ------------------------------------------------------------


@pytest.mark.parametrize("force_recursion_error", [False, True])
def test_deeply_nested_envelope_is_a_model_error(
    force_recursion_error: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reviewer's 5,000-deep envelope. Whether ``json`` raises ``RecursionError`` on it
    depends on the platform's stack (it does on Windows, not on the Linux runner), so the
    decoder error is also forced; either way generation falls back and never raises."""
    body = b'{"message":{"content":"{}"},"extra":' + b"[" * 5000 + b"0" + b"]" * 5000 + b"}"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body, headers={"content-type": "application/json"})

    if force_recursion_error:

        def deep(self: httpx.Response, **_: object) -> object:
            raise RecursionError("maximum recursion depth exceeded")

        monkeypatch.setattr(httpx.Response, "json", deep)
    client = OllamaClient("http://ollama", "m", transport=httpx.MockTransport(handler))
    result = generate_report(both_case(), client, LLM, mode="narrative")
    assert result.fallback_used and result.narrative_source == "template"
    assert json.loads(result.model_dump_json())["narrative_source"] == "template"
    if force_recursion_error:
        assert result.status == "error" and "RecursionError" in (result.note or "")
    else:
        assert result.status in {"error", "invalid"}
