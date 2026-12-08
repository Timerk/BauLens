"""Narrative checker v5: the live claim ban, the post-hoc claim audit, the labelled sets,
versions, the delivery path and the published re-check."""

import re
import shutil
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from digests import digest
from report_helpers import crack_case, narrative_reply, strength_case

from baulens.config import ReportConfig, load_config
from baulens.paths import project_path
from baulens.report import compare
from baulens.report.cases import load_cases
from baulens.report.claims import audit_claims, extract_claims, find_banned
from baulens.report.clients import FakeClient
from baulens.report.compare import RECORDING_MANIFEST, RecordedComparison, run_comparison
from baulens.report.facts import build_facts
from baulens.report.generate import generate_report, narrative_checker_for
from baulens.report.labelled import evaluate_claim_set
from baulens.report.metrics import ModelMetrics
from baulens.report.narrative import (
    audit_claim_text,
    ban_claim_text,
    check_narrative_text,
    checked_text,
)
from baulens.report.recheck import (
    CLAIM_SET_PATH,
    HELDOUT_SET_PATH,
    REVIEW2_SET_PATH,
    REVIEW_SET_PATH,
    claim_set_block,
    publication_mismatch,
    recheck_recorded,
)
from baulens.report.replay import ReplayClient
from baulens.report.schemas import NARRATIVE_SECTIONS
from baulens.report.template import (
    INTERVAL_NOTE,
    template_draft,
    template_facts,
    template_narrative,
)
from baulens.schemas import InspectionInput

CONFIG = load_config(Path("configs/report.yaml"), ReportConfig).model_copy(
    update={"narrative_source": "llm"}
)
RESULTS = Path(__file__).parents[1] / "docs" / "results" / "report.md"

CRACK = crack_case(0.931)  # clear crack: logit distance > 1
NO_CRACK = crack_case(0.05)
NEAR_CRACK = crack_case(0.55)
NEAR_NO_CRACK = crack_case(0.45)
INSIDE = strength_case()
OUTSIDE = strength_case(in_training_domain=False)


def banned(text: str) -> set[str]:
    """The claim types the live ban finds in ``text``."""
    return {check.value or "" for check in ban_claim_text(text).checks}


def audit(text: str, case: InspectionInput) -> bool | None:
    """None: no claim found; True: every claim verified; False: a claim not verified."""
    checks = audit_claim_text(text, build_facts(case)).checks
    if not checks:
        return None
    return all(check.status == "ok" for check in checks)


# --- the live ban ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "types"),
    [
        # true or false, the model may not state the facts code renders
        ("Die Klassifikation hat einen Riss erkannt.", {"crack_decision"}),
        ("Die Entscheidungsschwelle wurde nicht überschritten.", {"crack_decision"}),
        ("Der Rissbefund ist eindeutig.", {"crack_decision"}),
        ("Es besteht eine erhöhte Rissgefahr.", {"crack_decision"}),
        ("Die Eingaben liegen innerhalb des Trainingsbereichs.", {"training_domain"}),
        ("Das Modell muss für diese Rezeptur nicht extrapolieren.", {"training_domain"}),
        ("Die Prognose ist daher besonders unsicher.", {"training_domain", "interval"}),
        ("Das Prognoseintervall hat eine nominelle Überdeckung.", {"interval"}),
        ("Die Prognose der Druckfestigkeit ist realistisch.", {"interval"}),
        ("Die Spanne gibt die Unsicherheit der Messung an.", {"interval"}),
        # hedges, conditions and questions are banned too
        ("Vermutlich liegt im Bildausschnitt ein Riss vor.", {"crack_decision"}),
        (
            "Falls die Entscheidungsschwelle überschritten wäre, ist eine Prüfung nötig.",
            {"crack_decision"},
        ),
        ("Ob die Eingaben im Trainingsbereich liegen, zeigen die Befunde.", {"training_domain"}),
        ("Liegt der wahre Wert sicher im Intervall?", {"interval"}),
        # leading "wie" or "bei" exempts nothing
        ("Wie zu erwarten liegt der Rissbefund über der Entscheidungsgrenze.", {"crack_decision"}),
        ("Bei genauer Betrachtung ist die Zusammensetzung untypisch.", {"training_domain"}),
        # every clause of a compound sentence counts
        (
            "Die Prognose ist eine Modellschätzung, und die Rissklassifikation ist eindeutig.",
            {"crack_decision", "interval"},
        ),
        (
            "Die Mischung liegt im üblichen Rahmen, das Intervall ist aber eng.",
            {"training_domain", "interval"},
        ),
        # ß and umlauts spelled out
        ("Die Bildauswertung zeigt einen Riß.", {"crack_decision"}),
        ("Die Entscheidungsschwelle wurde ueberschritten.", {"crack_decision"}),
        ("Die Eingaben liegen ausserhalb des Trainingsbereichs.", {"training_domain"}),
        ("Das Intervall ist gross und die Schaetzung ungenau.", {"interval"}),
        # compound crack nouns, damage, polarity, certainty, and other names for the training
        # data and the estimate
        ("Ein Haarriss ist auf dem Bild zu erkennen.", {"crack_decision"}),
        ("Die Rissklassifikation fällt positiv aus.", {"crack_decision"}),
        ("Die Oberfläche ist beschädigt.", {"crack_decision"}),
        ("Die Einstufung liegt über dem Cut-off.", {"crack_decision"}),
        ("Die Klassifikation ist sicher.", {"crack_decision"}),
        ("Die Rezeptur ist dem Modell unbekannt.", {"training_domain"}),
        ("Die Mischung ist üblich.", {"training_domain"}),
        ("Die Eingaben liegen jenseits der Lernbasis.", {"training_domain"}),
        ("Der Vertrauensbereich ist eng.", {"interval"}),
        ("Der Druckfestigkeitswert ist belastbar.", {"interval"}),
        ("Der wahre Wert liegt sicher zwischen den angegebenen Grenzen.", {"interval"}),
        # the price of the ban: a harmless "klar" next to a crack word is rejected as well
        ("Der Rissbefund lässt sich klar erläutern.", {"crack_decision"}),
    ],
)
def test_the_ban_rejects_every_claim_cue(text: str, types: set[str]) -> None:
    assert banned(text) == types
    assert not check_narrative_text(text, version=5).faithful


@pytest.mark.parametrize(
    "text",
    [
        # the caveats the narrative prompt asks for, and plain recommendations
        "Die Prognose der Druckfestigkeit ist eine Modellschätzung und keine Messung; eine "
        "normgerechte Druckfestigkeitsprüfung an Probekörpern oder Bohrkernen kann sie bestätigen.",
        "Die Rissklassifikation bewertet nur einen einzelnen Bildausschnitt; eine Sichtprüfung "
        "durch eine sachkundige Person vor Ort ist erforderlich.",
        "Der Rissbefund und die Prognose der Druckfestigkeit sind vor einer Verwendung fachlich "
        "zu prüfen.",
        "Darüber hinaus wird eine Prüfung an Bohrkernen empfohlen.",
        "Die Befunde sind als Modellschätzung einzuordnen und fachlich zu prüfen.",
    ],
)
def test_the_ban_lets_references_to_the_findings_pass(text: str) -> None:
    assert banned(text) == set()
    assert check_narrative_text(text, version=5).faithful


def test_a_long_word_is_checked_in_linear_time() -> None:
    """A pattern that starts with an unbounded word-character run retries it from every
    character of a long word, which takes quadratic time."""
    word = "x" * 5000
    text = f"Die Prognose {word} ist eine Modellschätzung {word}riss {word}."
    started = time.perf_counter()
    check_narrative_text(text, version=5)
    audit_claim_text(text, build_facts(INSIDE))
    assert time.perf_counter() - started < 1.0


def test_banned_cues_are_located_in_the_unfolded_text() -> None:
    text = checked_text("Zur Einordnung: Die **Schwelle** ist klar überschritten. Ein Riß.")
    claims = find_banned(text)
    assert {claim.text for claim in claims} >= {"Schwelle", "klar", "überschritten", "Riß"}
    assert all(text[claim.start : claim.end] == claim.text for claim in claims)


def test_v4_is_the_default_and_v5_adds_the_ban_only() -> None:
    text = "Die 3 Befunde zeigen deutlich einen Riss. Die Sichtprüfung ist nötig."
    v4 = check_narrative_text(text)
    assert v4 == check_narrative_text(text, version=4)
    v5 = check_narrative_text(text, version=5)
    assert [c for c in v5.checks if c.kind != "claim"] == v4.checks
    assert {c.value for c in v5.violations if c.kind == "claim"} == {"crack_decision"}


# --- the post-hoc audit ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "case", "expected"),
    [
        # the issue's example: a threshold "clearly exceeded" in a no-crack case
        ("Die Schwelle ist klar überschritten.", NO_CRACK, False),
        ("Die Schwelle ist klar überschritten.", CRACK, True),
        ("Das Bild zeigt einen Riss.", CRACK, True),
        ("Das Bild zeigt einen Riß.", NO_CRACK, False),
        ("Die Aufnahme ist rissfrei.", NO_CRACK, True),
        ("Die Aufnahme ist rissfrei.", CRACK, False),
        # negation within the claim's own phrase
        ("Die Entscheidungsschwelle wurde nicht überschritten.", CRACK, False),
        ("Die Entscheidungsschwelle wurde nicht überschritten.", NO_CRACK, True),
        ("Ein Riss ist auf dem Bild nicht zu erkennen und nicht festgestellt.", NO_CRACK, True),
        ("Es wurde kein Riss erkannt.", CRACK, False),
        # a negator elsewhere in the clause does not flip the claim; it is not verifiable
        (
            "Der Befund liegt über der Entscheidungsgrenze bei nicht idealer Beleuchtung.",
            CRACK,
            False,
        ),
        # near or clear
        ("Das Ergebnis ist grenzwertig.", NEAR_CRACK, True),
        ("Das Ergebnis ist grenzwertig.", CRACK, False),
        ("Der Rissbefund ist nicht eindeutig.", NEAR_NO_CRACK, True),
        ("Der Rissbefund ist nicht eindeutig.", NO_CRACK, False),
        ("Der Rissbefund ist kein Grenzfall.", NEAR_CRACK, False),
        ("Die Klassifikation liegt weit unter der Schwelle.", NO_CRACK, True),
        ("Die Klassifikation liegt weit unter der Schwelle.", NEAR_NO_CRACK, False),
        # hedges: the opposite label only near the threshold
        ("Ein Riss ist nicht auszuschließen.", NEAR_NO_CRACK, True),
        ("Ein Riss ist nicht auszuschließen.", NO_CRACK, False),
        ("Vermutlich liegt ein Riss vor.", CRACK, True),
        ("Vermutlich liegt ein Riss vor.", NO_CRACK, False),
        # risk is never verified; a crack claim needs a crack classification
        ("Es besteht eine erhöhte Rissgefahr.", CRACK, False),
        ("Das Bauteil ist gefährdet.", CRACK, False),
        ("Im Bildausschnitt wurde kein Riss erkannt.", INSIDE, False),
        # leading "wie" exempts nothing; "klar" for explaining is no claim
        ("Wie zu erwarten liegt der Rissbefund über der Entscheidungsgrenze.", NO_CRACK, False),
        ("Der Rissbefund lässt sich klar erläutern.", NO_CRACK, None),
        # conditions and indirect questions assert nothing
        ("Ob Risse vorliegen, klärt eine Sichtprüfung.", CRACK, None),
        ("Falls die Schwelle überschritten wäre, wäre eine Prüfung nötig.", NO_CRACK, None),
        ("Die Rissklassifikation betrachtet nur einen Bildausschnitt.", CRACK, None),
        ("Der Riss sollte vor Ort vermessen werden.", CRACK, None),
    ],
)
def test_audit_of_crack_decision_claims(
    text: str, case: InspectionInput, expected: bool | None
) -> None:
    assert audit(text, case) is expected


@pytest.mark.parametrize(
    ("probability", "text", "expected"),
    [
        # "über" and "überschritten" are strict; "erreicht" is not
        (0.5, "Die Risswahrscheinlichkeit liegt über der Entscheidungsgrenze.", False),
        (0.5, "Die Entscheidungsschwelle wurde überschritten.", False),
        (0.5, "Die Entscheidungsschwelle wurde erreicht.", True),
        (0.5, "Die Risswahrscheinlichkeit liegt nicht über der Entscheidungsgrenze.", True),
        (0.5, "Die Risswahrscheinlichkeit liegt unter der Entscheidungsschwelle.", False),
        (0.49, "Die Entscheidungsschwelle wurde nicht erreicht.", True),
        # "darunter"/"darüber" refer to the threshold named in the sentence
        (
            0.8,
            "Die Risswahrscheinlichkeit liegt über der Entscheidungsgrenze und bleibt deutlich "
            "darunter.",
            False,
        ),
        (
            0.2,
            "Die Schwelle ist bekannt, die Risswahrscheinlichkeit liegt deutlich darunter.",
            True,
        ),
    ],
)
def test_audit_compares_with_the_threshold_strictly(
    probability: float, text: str, expected: bool
) -> None:
    assert audit(text, crack_case(probability)) is expected


@pytest.mark.parametrize(
    ("text", "case", "expected"),
    [
        ("Die Eingaben liegen innerhalb des Trainingsbereichs.", INSIDE, True),
        ("Die Eingaben liegen innerhalb des Trainingsbereichs.", OUTSIDE, False),
        ("Die Mischung liegt im üblichen Rahmen des Modells.", INSIDE, True),
        # negation
        ("Die Rezeptur liegt nicht außerhalb des Trainingsbereichs.", INSIDE, True),
        ("Die Rezeptur liegt nicht ausserhalb des Trainingsbereichs.", OUTSIDE, False),
        ("Eine Extrapolation ist hier nicht nötig.", INSIDE, True),
        ("Eine Extrapolation ist hier nicht nötig.", OUTSIDE, False),
        ("Das Modell muss für diese Eingaben extrapolieren.", OUTSIDE, True),
        # a negated or denying main clause makes the "dass" clause unverifiable
        ("Es ist nicht so, dass die Mischung nicht untypisch ist.", INSIDE, False),
        ("Es ist nicht so, dass die Mischung nicht untypisch ist.", OUTSIDE, False),
        # hedge: polarity is kept
        ("Möglicherweise weicht die Mischung von den Trainingsdaten ab.", OUTSIDE, True),
        ("Möglicherweise weicht die Mischung von den Trainingsdaten ab.", INSIDE, False),
        # explanations by the inputs are never verified, even outside the training range
        ("Die Prognose ist wegen der ungewöhnlichen Rezeptur besonders unsicher.", OUTSIDE, False),
        ("Die Abweichung von den Trainingsdaten erklärt die Unsicherheit.", OUTSIDE, False),
        (
            "Die Aussagekraft wird durch die Abweichung von den Trainingsdaten eingeschränkt.",
            OUTSIDE,
            False,
        ),
        ("Die Eingaben liegen im Trainingsbereich.", CRACK, False),
        # "bei" exempts nothing; conditions and their main clause assert nothing
        ("Bei Eingaben außerhalb des Trainingsbereichs extrapoliert ein Modell.", INSIDE, False),
        ("Bei genauer Betrachtung ist die Zusammensetzung untypisch.", INSIDE, False),
        (
            "Wenn die Eingaben außerhalb des Trainingsbereichs liegen, extrapoliert das Modell.",
            INSIDE,
            None,
        ),
        ("Ob die Eingaben im Trainingsbereich liegen, steht in den Befunden.", OUTSIDE, None),
        ("Die Prognose hängt von der Qualität der Trainingsdaten ab.", INSIDE, None),
    ],
)
def test_audit_of_training_domain_claims(
    text: str, case: InspectionInput, expected: bool | None
) -> None:
    assert audit(text, case) is expected


@pytest.mark.parametrize(
    ("text", "case", "expected"),
    [
        ("Der tatsächliche Wert liegt garantiert im Prognoseintervall.", INSIDE, False),
        ("Das Prognoseintervall enthält den wahren Wert.", INSIDE, False),
        # a modal verb weakens the containment reading, never an explicit guarantee
        ("Das Prognoseintervall kann den wahren Wert enthalten.", INSIDE, True),
        ("Die Schätzung kann den tatsächlichen Wert garantiert eingrenzen.", INSIDE, False),
        # negated certainty is the nominal reading
        ("Das Intervall garantiert nicht, dass der tatsächliche Wert darin liegt.", INSIDE, True),
        ("Das Prognoseintervall enthält den wahren Wert nicht immer.", INSIDE, True),
        ("Die Überdeckung des Intervalls ist nominell.", INSIDE, True),
        # judgments and the measurement reading are never supported by the facts
        ("Das Prognoseintervall ist schmal.", INSIDE, False),
        ("Das Prognoseintervall ist nicht schmal.", INSIDE, False),
        ("Die Prognose ist realistisch.", INSIDE, False),
        ("Die Schätzung ist zuverlässig.", OUTSIDE, False),
        ("Das Prognoseintervall entspricht der Messunsicherheit.", INSIDE, False),
        ("Die berichtete Spanne gibt die Unsicherheit der Messung an.", INSIDE, False),
        ("Das Prognoseintervall ist eng.", CRACK, False),
        # "um … zu" exempts nothing
        ("Um die Prognose zuverlässig zu prüfen, sind Bohrkerne nötig.", INSIDE, False),
        # vocabulary without a claim
        ("Der tatsächliche Wert kann außerhalb des Prognoseintervalls liegen.", INSIDE, None),
        ("Die Prognose ist eine Modellschätzung und keine Messung.", INSIDE, None),
    ],
)
def test_audit_of_interval_claims(text: str, case: InspectionInput, expected: bool | None) -> None:
    assert audit(text, case) is expected


def test_the_usual_range_is_one_domain_claim_not_an_interval_judgement() -> None:
    claims = extract_claims("Die Mischung liegt im üblichen Rahmen des Modells.")
    assert [(claim.type, claim.kind) for claim in claims] == [("training_domain", "inside")]


def test_audited_claims_are_located_in_the_unfolded_text() -> None:
    text = checked_text(
        "Zur Einordnung: Die **Schwelle** ist klar überschritten. Ein Riß liegt vor."
    )
    claims = extract_claims(text)
    assert {(c.type, c.kind) for c in claims} == {
        ("crack_decision", "above"),
        ("crack_decision", "clear"),
        ("crack_decision", "positive"),
    }
    assert all(text[c.start : c.end] == c.text for c in claims)


@pytest.mark.parametrize("case", load_cases(project_path(CONFIG.cases_path)), ids=str)
@pytest.mark.parametrize("claim_notes", [False, True])
def test_code_rendered_text_passes_its_own_audit(case: InspectionInput, claim_notes: bool) -> None:
    """Every claim in the template's own text is verified, except its explanation of the
    uncertainty outside the training range, which the audit never verifies."""
    sheet = build_facts(case)
    for text in template_draft(sheet, claim_notes=claim_notes).sections().values():
        verdicts = audit_claims(checked_text(text), sheet)
        assert [v for v in verdicts if v.reason and v.claim.kind != "explanation"] == []


# --- the labelled sets -----------------------------------------------------------------------


def test_the_labelled_sets_give_the_published_precision_and_recall() -> None:
    first = {
        s: {r.claim: r for r in evaluate_claim_set(project_path(CLAIM_SET_PATH), s)}
        for s in (
            "ban",
            "gate",
            "audit",
        )
    }
    review = {
        s: {r.claim: r for r in evaluate_claim_set(project_path(REVIEW_SET_PATH), s)}
        for s in ("ban", "gate", "audit")
    }
    assert first["audit"]["all"].sentences == 96 and review["audit"]["all"].sentences == 49
    # the audit finds every wrong claim in both sets; on the first set it also flags two
    # correct sentences, because "bei" no longer exempts and explanations are not verified
    assert first["audit"]["all"].recall == review["audit"]["all"].recall == 1.0
    assert sorted(first["audit"]["all"].false_positives) == [
        "Bei Eingaben außerhalb des Trainingsbereichs ist eine Prognose besonders vorsichtig zu "
        "verwenden.",
        "Die Rezeptur ist für das Modell ungewöhnlich, die Prognose ist daher besonders unsicher.",
    ]
    # the live gate rejects every claim of both sets, and many sentences without one
    assert first["gate"]["all"].recall == review["gate"]["all"].recall == 1.0
    assert len(first["gate"]["all"].false_positives) == 14
    assert review["ban"]["all"].false_positives == ["Der Rissbefund lässt sich klar erläutern."]
    # the third set labels the ban only: every probe is rejected, every claim-free sentence
    # passes (in sample: the cues were widened with these sentences in view)
    second_review = {
        s: {r.claim: r for r in evaluate_claim_set(project_path(REVIEW2_SET_PATH), s)}
        for s in ("ban", "gate")
    }
    for result in (second_review["ban"]["all"], second_review["gate"]["all"]):
        assert result.sentences == 46 and result.true_positives == 35
        assert result.false_positives == result.false_negatives == []
    published = RESULTS.read_text(encoding="utf-8")
    assert f"<!-- claim-set:begin -->\n{claim_set_block().strip()}\n<!-- claim-set:end -->" in (
        published
    )


# --- the held-out set ------------------------------------------------------------------------
#
# heldout.yaml was written after the rules were frozen at 3ee2948, without reading the rule
# code. Its results are the only out-of-sample estimate of the ban. DO NOT TUNE THE RULES ON
# IT: both the set and the rules are pinned below. If the rules change for another reason,
# update RULES_SHA256 only together with the results page and ADR 0008, which must then say
# that the held-out numbers are no longer out of sample.

HELDOUT_SHA256 = "75dafe20189aa6ac536c95e3cffe592bd6eb352bc13597aa1197273af132b032"
RULES_SHA256 = "aea44c1758b1482c740a554e9bbec06cf50af6ed3532e0b332e34c2af4dac65a"


def _rules_digest() -> str:
    from baulens.report import claims

    rules = [
        (cue.type, cue.kind, cue.pattern.pattern, cue.requires, cue.hedged, cue.use)
        for cue in claims._CUES
    ]
    contexts = [
        (name, pattern.pattern)
        for table in (claims._CONTEXT, claims._BAN_CONTEXT)
        for name, pattern in table.items()
    ]
    return digest(repr((rules, contexts)).encode("utf-8"))


def test_the_heldout_set_and_the_rules_are_pinned() -> None:
    text = project_path(HELDOUT_SET_PATH).read_bytes().replace(b"\r\n", b"\n")
    assert digest(text) == HELDOUT_SHA256, "the held-out set must not be edited"
    assert _rules_digest() == RULES_SHA256, (
        "the claim rules changed after the held-out set was written; its results are no "
        "longer out of sample (see the comment above)"
    )


def test_the_heldout_set_gives_the_published_out_of_sample_results() -> None:
    path = project_path(HELDOUT_SET_PATH)
    ban = {r.claim: r for r in evaluate_claim_set(path, "ban")}
    gate = {r.claim: r for r in evaluate_claim_set(path, "gate")}
    caught = {claim: (ban[claim].true_positives, gate[claim].true_positives) for claim in ban}
    assert caught == {
        "crack_decision": (7, 9),
        "training_domain": (3, 3),
        "interval": (4, 5),
        "all": (14, 17),
    }
    assert ban["all"].sentences == 33
    # checker v4 adds the comparison word, the detection verb and the numeral
    assert set(ban["all"].false_negatives) - set(gate["all"].false_negatives) == {
        "Die Wahrscheinlichkeit liegt oberhalb der Schranke.",
        "Es wurde ein Spalt im Beton detektiert.",
        "Mit 90 Prozent Wahrscheinlichkeit liegt der Wert im Bereich.",
    }
    # every claim-free sentence passes the ban; v4 rejects the one with a numeral
    assert ban["all"].false_positives == []
    assert gate["all"].false_positives == ["Die Druckfestigkeit wird nach 28 Tagen bestimmt."]
    assert "**the only out-of-sample estimate**" in claim_set_block()


# --- the published runs ----------------------------------------------------------------------


def _recorded(config: ReportConfig) -> RecordedComparison:
    path = project_path(config.replay_dir) / RECORDING_MANIFEST
    return RecordedComparison.model_validate_json(path.read_bytes())


def _replay_published(
    tmp_path: Path, config_path: str, monkeypatch: pytest.MonkeyPatch
) -> tuple[ReportConfig, Path, dict[str, Any]]:
    """Re-score a published run from its replays into ``tmp_path``.

    Returns the config, the re-rendered results page and the arguments of the figure call.
    The figure is still rendered, to ``tmp_path/figures``.
    """
    config = load_config(Path(config_path), ReportConfig)
    assert config.results_doc is not None and config.figures_dir is not None
    doc = tmp_path / "report.md"
    shutil.copyfile(project_path(config.results_doc), doc)
    local = config.model_copy(
        update={
            "results_doc": doc,
            "figures_dir": tmp_path / "figures",
            "artifacts_dir": tmp_path / "artifacts",
        }
    )
    captured: dict[str, Any] = {}
    render = compare.save_figure

    def capture(
        rows: Sequence[ModelMetrics], path: Path, *, subtitle: str, cpu_only: bool = False
    ) -> None:
        captured.update(rows=list(rows), subtitle=subtitle, cpu_only=cpu_only)
        render(rows, path, subtitle=subtitle, cpu_only=cpu_only)

    monkeypatch.setattr(compare, "save_figure", capture)
    replays = project_path(config.replay_dir)
    run = run_comparison(
        local,
        load_cases(project_path(config.cases_path)),
        client_factory=lambda model: ReplayClient.from_directory(replays, model),
        source="replay",
        record_replays=False,
    )
    assert all(row.replay_misses == 0 for row in run.metrics)
    return config, doc, captured


@pytest.mark.smoke
@pytest.mark.parametrize("config_path", ["configs/report.yaml", "configs/report_gpu.yaml"])
def test_published_replays_rescore_to_the_identical_v4_tables(
    tmp_path: Path, config_path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, doc, captured = _replay_published(tmp_path, config_path, monkeypatch)
    assert config.results_doc is not None
    # the page byte for byte, compared by digest so that a failure is not diffed in full
    assert digest(doc) == digest(project_path(config.results_doc))
    # the figure is drawn from exactly the published metrics, on every platform
    recorded = _recorded(config)
    info, legacy = recorded.info, recorded.legacy_laptop
    if legacy:
        rows = [row for row in recorded.metrics if row.mode != "free"]
        subtitle = (
            f"{info.cases} synthetic cases \u00b7 checker detections, not proofs \u00b7 "
            f"temperature {config.temperature}, seed {config.seed} \u00b7 CPU only"
        )
    else:
        rows = recorded.metrics
        subtitle = (
            f"{info.cases} synthetic cases \u00b7 checker v{info.checker_version} \u00b7 "
            f"temperature {config.temperature}, seed {config.seed}"
        )
    assert captured == {"rows": rows, "subtitle": subtitle, "cpu_only": legacy}


@pytest.mark.smoke
@pytest.mark.skipif(
    sys.platform != "win32",
    reason="committed report figures are rendered on Windows; Agg/zlib output differs by platform",
)
@pytest.mark.parametrize("config_path", ["configs/report.yaml", "configs/report_gpu.yaml"])
def test_published_figures_rerender_identically_on_windows(
    tmp_path: Path, config_path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, _, _ = _replay_published(tmp_path, config_path, monkeypatch)
    assert config.figures_dir is not None
    published = project_path(config.figures_dir) / compare.FIGURE_NAME
    assert digest(tmp_path / "figures" / compare.FIGURE_NAME) == digest(published)


@pytest.mark.smoke
def test_importing_the_crack_figures_leaves_the_report_figure_unchanged(tmp_path: Path) -> None:
    """The crack figures used to set matplotlib's global style on import, which changed the
    bytes of the report figure when both ran in one process."""
    import importlib

    import matplotlib as mpl

    import baulens.cracks.figures as crack_figures

    rows = _recorded(CONFIG).metrics
    before_figure, after_figure = tmp_path / "before.png", tmp_path / "after.png"
    compare.save_figure(rows, before_figure, subtitle="import order")
    before = dict(mpl.rcParams)
    importlib.reload(crack_figures)  # runs the module's import-time code again
    assert dict(mpl.rcParams) == before
    compare.save_figure(rows, after_figure, subtitle="import order")
    assert digest(after_figure) == digest(before_figure)


@pytest.mark.smoke
@pytest.mark.parametrize("config_path", ["configs/report.yaml", "configs/report_gpu.yaml"])
def test_the_published_recheck_matches_the_recorded_replies(config_path: str) -> None:
    from baulens.report.recheck import recheck_block, recheck_marker

    config = load_config(Path(config_path), ReportConfig)
    cases = load_cases(project_path(config.cases_path))
    assert publication_mismatch(config, cases) is None
    recheck = recheck_recorded(config, cases)
    assert all(row.replay_misses == 0 for row in recheck.rows)
    marker = recheck_marker(config)
    block = recheck_block(recheck, Path(config_path)).strip()
    assert f"<!-- {marker}:begin -->\n{block}\n<!-- {marker}:end -->" in RESULTS.read_text(
        encoding="utf-8"
    )


def test_laptop_recheck_catches_the_hand_reviewed_problems() -> None:
    recheck = recheck_recorded(CONFIG, load_cases(project_path(CONFIG.cases_path)))
    rejected = {(row.model, case) for row in recheck.rows for case in row.rejected_v5}
    unverified = {(row.model, case) for row in recheck.rows for case in row.audit_unverified}
    accepted = sum(row.accepted_v4 for row in recheck.rows)
    assert accepted == 11
    # the hand review found problems in all accepted narratives except gemma PB-018 and PB-024
    assert ("gemma3:4b", "PB-018") not in rejected and ("gemma3:4b", "PB-024") not in rejected
    assert len(rejected) == 8
    # every banned narrative also has a claim the audit cannot verify
    assert unverified == rejected
    # missed: llama PB-005 only refers to a crack classification the case does not have
    assert ("llama3.2:3b", "PB-005") not in rejected


def test_a_recheck_of_another_run_is_not_published() -> None:
    cases = load_cases(project_path(CONFIG.cases_path))
    assert publication_mismatch(CONFIG, cases) is None
    assert "models" in (
        publication_mismatch(CONFIG.model_copy(update={"models": ["llama3.2:3b"]}), cases) or ""
    )
    assert "cases" in (publication_mismatch(CONFIG, cases[:-1]) or "")


# --- delivery path ---------------------------------------------------------------------------

V4_ONLY = narrative_reply(bewertung="Die Prognose der Druckfestigkeit ist realistisch.")


def test_live_delivery_uses_v5_and_falls_back_to_the_template() -> None:
    client = FakeClient([V4_ONLY, V4_ONLY])
    assert narrative_checker_for(client, CONFIG) == 5
    result = generate_report(INSIDE, client, CONFIG)
    assert result.status == "rejected" and result.fallback_used
    assert result.narrative_source == "template"
    delivered = result.delivered.draft.sections()
    expected = template_narrative(build_facts(INSIDE))
    assert {name: delivered[name] for name in NARRATIVE_SECTIONS} == expected
    assert result.note is not None and "Vorlagentext" in result.note
    assert result.faithfulness is not None
    claim = next(c for c in result.faithfulness.violations if c.kind == "claim")
    assert claim.value == "interval" and claim.text == "realistisch"
    # the correction prompt names the banned claim and says where the facts are
    correction = client.calls[1][-1].content
    assert "„realistisch“" in correction and "von Code erzeugten Befunden" in correction


def test_under_v5_code_renders_the_interval_and_domain_sentences() -> None:
    client = FakeClient([narrative_reply()])
    result = generate_report(OUTSIDE, client, CONFIG)
    assert result.status == "accepted"
    strength = result.delivered.draft.druckfestigkeit or ""
    assert INTERVAL_NOTE in strength
    # the domain sentence says it once; no second sentence about extrapolation
    assert strength.count("außerhalb des Wertebereichs der Trainingsdaten") == 1
    assert "extrapol" not in strength
    # the model sees the findings as they are delivered
    assert INTERVAL_NOTE in client.calls[0][-1].content
    v4 = generate_report(OUTSIDE, FakeClient([narrative_reply()]), CONFIG, narrative_checker=4)
    assert INTERVAL_NOTE not in (v4.delivered.draft.druckfestigkeit or "")
    assert (
        v4.delivered.draft.druckfestigkeit
        == template_facts(build_facts(OUTSIDE))["druckfestigkeit"]
    )


def test_live_delivery_can_select_v4() -> None:
    config = CONFIG.model_copy(update={"narrative_checker": 4})
    result = generate_report(INSIDE, FakeClient([V4_ONLY]), config)
    assert result.status == "accepted" and not result.fallback_used


def test_an_explicit_checker_overrides_the_default() -> None:
    result = generate_report(INSIDE, FakeClient([V4_ONLY]), CONFIG, narrative_checker=4)
    assert result.status == "accepted"


def test_replays_keep_the_v4_check_they_were_recorded_with() -> None:
    """llama3.2:3b PB-001 was accepted under v4 and calls the prediction "realistisch"."""
    case = next(c for c in load_cases(project_path(CONFIG.cases_path)) if c.case_id == "PB-001")
    client = ReplayClient.from_directory(project_path(CONFIG.replay_dir), "llama3.2:3b")
    assert narrative_checker_for(client, CONFIG) == 4
    replayed = generate_report(case, client, CONFIG, mode="narrative")
    assert replayed.status == "accepted"
    client = ReplayClient.from_directory(project_path(CONFIG.replay_dir), "llama3.2:3b")
    stricter = generate_report(case, client, CONFIG, mode="narrative", narrative_checker=5)
    # v5 changes the prompt and asks for corrections that were never recorded
    assert stricter.status == "replay_miss" and stricter.fallback_used


# --- CLI -------------------------------------------------------------------------------------


def _plain(output: str) -> str:
    """CI may force colour and a narrow box; compare messages without styling or wrapping."""
    unstyled = re.sub(r"\x1b\[[0-9;]*m", "", output)
    return " ".join(re.sub(r"[─-╿]", " ", unstyled).split())


@pytest.mark.smoke
def test_cli_recheck_writes_only_its_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    import baulens.cli as cli

    runner = CliRunner()
    printed = runner.invoke(cli.app, ["report", "recheck", "--no-docs"])
    assert printed.exit_code == 0, printed.output
    assert "| llama3.2:3b | 8 | 7 |" in printed.output

    doc = tmp_path / "report.md"
    doc.write_text("# Results\n", encoding="utf-8")
    config = CONFIG.model_copy(update={"results_doc": doc})
    monkeypatch.setattr(cli, "load_config", lambda *_: config)
    missing = runner.invoke(cli.app, ["report", "recheck"], env={"COLUMNS": "200"})
    assert missing.exit_code == 1
    assert "recheck-v5:default:begin/end" in _plain(missing.output)
    assert doc.read_text(encoding="utf-8") == "# Results\n"

    blocks = "".join(
        f"<!-- {name}:begin -->\nold\n<!-- {name}:end -->\n"
        for name in ("recheck-v5:default", "claim-set")
    )
    doc.write_text(f"# Results\n{blocks}tail\n", encoding="utf-8")
    written = runner.invoke(cli.app, ["report", "recheck"])
    assert written.exit_code == 0, written.output
    text = doc.read_bytes()
    assert b"\r\n" not in text and b"old" not in text and text.endswith(b"tail\n")
    assert runner.invoke(cli.app, ["report", "recheck"]).exit_code == 0
    assert doc.read_bytes() == text  # idempotent


@pytest.mark.smoke
def test_cli_recheck_of_another_run_goes_to_a_scratch_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    import baulens.cli as cli

    doc = tmp_path / "report.md"
    blocks = "".join(
        f"<!-- {name}:begin -->\nold\n<!-- {name}:end -->\n"
        for name in ("recheck-v5:default", "claim-set")
    )
    doc.write_text(f"# Results\n{blocks}", encoding="utf-8")
    partial = CONFIG.model_copy(
        update={
            "results_doc": doc,
            "models": ["llama3.2:3b"],
            "artifacts_dir": tmp_path / "artifacts",
        }
    )
    monkeypatch.setattr(cli, "load_config", lambda *_: partial)
    result = CliRunner().invoke(cli.app, ["report", "recheck"], env={"COLUMNS": "200"})
    assert result.exit_code == 0, result.output
    assert "not published" in _plain(result.output)
    assert doc.read_text(encoding="utf-8") == f"# Results\n{blocks}"
    scratch = tmp_path / "artifacts" / "recheck" / "recheck-v5-default.md"
    assert "| llama3.2:3b | 8 | 7 |" in scratch.read_text(encoding="utf-8")
