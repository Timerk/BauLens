"""Narrative checker v5: claim check per claim type, labelled set, versions, delivery path."""

import shutil
from pathlib import Path

import matplotlib
import pytest
from report_helpers import crack_case, narrative_reply, strength_case

from baulens.config import ReportConfig, load_config
from baulens.paths import project_path
from baulens.report.cases import load_cases
from baulens.report.claims import extract_claims
from baulens.report.clients import FakeClient
from baulens.report.compare import run_comparison
from baulens.report.facts import build_facts
from baulens.report.generate import generate_report, narrative_checker_for
from baulens.report.labelled import evaluate_claim_set
from baulens.report.narrative import (
    check_claim_text,
    check_narrative,
    check_narrative_text,
    checked_text,
)
from baulens.report.recheck import CLAIM_SET_PATH, claim_set_block, recheck_recorded
from baulens.report.replay import ReplayClient
from baulens.report.schemas import NARRATIVE_SECTIONS
from baulens.report.template import template_draft, template_narrative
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


def outcome(text: str, case: InspectionInput) -> bool | None:
    """None: no claim found; True: every claim verified; False: an unverified claim."""
    checks = check_claim_text(text, build_facts(case)).checks
    if not checks:
        return None
    return all(check.status == "ok" for check in checks)


@pytest.mark.parametrize(
    ("text", "case", "expected"),
    [
        # the issue's example: a threshold "clearly exceeded" in a no-crack case
        ("Die Schwelle ist klar überschritten.", NO_CRACK, False),
        ("Die Schwelle ist klar überschritten.", CRACK, True),
        ("Das Bild zeigt einen Riss.", CRACK, True),
        ("Das Bild zeigt einen Riss.", NO_CRACK, False),
        ("Die Aufnahme ist rissfrei.", NO_CRACK, True),
        ("Die Aufnahme ist rissfrei.", CRACK, False),
        # negation
        ("Die Entscheidungsschwelle wurde nicht überschritten.", CRACK, False),
        ("Die Entscheidungsschwelle wurde nicht überschritten.", NO_CRACK, True),
        ("Ein Riss ist auf dem Bild nicht zu erkennen und nicht festgestellt.", NO_CRACK, True),
        ("Es wurde kein Riss erkannt.", CRACK, False),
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
        # vocabulary without a claim
        ("Ob Risse vorliegen, klärt eine Sichtprüfung.", CRACK, None),
        ("Falls die Schwelle überschritten wäre, wäre eine Prüfung nötig.", NO_CRACK, None),
        ("Die Rissklassifikation betrachtet nur einen Bildausschnitt.", CRACK, None),
        ("Der Riss sollte vor Ort vermessen werden.", CRACK, None),
    ],
)
def test_crack_decision_claims(text: str, case: InspectionInput, expected: bool | None) -> None:
    assert outcome(text, case) is expected


@pytest.mark.parametrize(
    ("text", "case", "expected"),
    [
        ("Die Eingaben liegen innerhalb des Trainingsbereichs.", INSIDE, True),
        ("Die Eingaben liegen innerhalb des Trainingsbereichs.", OUTSIDE, False),
        # negation
        ("Die Rezeptur liegt nicht außerhalb des Trainingsbereichs.", INSIDE, True),
        ("Die Rezeptur liegt nicht außerhalb des Trainingsbereichs.", OUTSIDE, False),
        ("Eine Extrapolation ist hier nicht nötig.", INSIDE, True),
        ("Eine Extrapolation ist hier nicht nötig.", OUTSIDE, False),
        ("Das Modell muss für diese Eingaben extrapolieren.", OUTSIDE, True),
        # hedge: polarity is kept
        ("Möglicherweise weicht die Mischung von den Trainingsdaten ab.", OUTSIDE, True),
        ("Möglicherweise weicht die Mischung von den Trainingsdaten ab.", INSIDE, False),
        # the template's own wording for inputs outside the training range
        ("Die Prognose ist wegen der ungewöhnlichen Rezeptur besonders unsicher.", OUTSIDE, True),
        ("Die Prognose ist wegen der ungewöhnlichen Rezeptur besonders unsicher.", INSIDE, False),
        ("Die Eingaben liegen im Trainingsbereich.", CRACK, False),
        # vocabulary without a claim
        ("Ob die Eingaben im Trainingsbereich liegen, steht in den Befunden.", OUTSIDE, None),
        ("Die Prognose hängt von der Qualität der Trainingsdaten ab.", INSIDE, None),
        ("Bei Eingaben außerhalb des Trainingsbereichs extrapoliert ein Modell.", INSIDE, None),
    ],
)
def test_training_domain_claims(text: str, case: InspectionInput, expected: bool | None) -> None:
    assert outcome(text, case) is expected


@pytest.mark.parametrize(
    ("text", "case", "expected"),
    [
        ("Der tatsächliche Wert liegt garantiert im Prognoseintervall.", INSIDE, False),
        ("Das Prognoseintervall enthält den wahren Wert.", INSIDE, False),
        # negation and hedge turn certainty into the nominal reading
        ("Das Intervall garantiert nicht, dass der tatsächliche Wert darin liegt.", INSIDE, True),
        ("Das Prognoseintervall enthält den wahren Wert nicht immer.", INSIDE, True),
        ("Das Prognoseintervall kann den wahren Wert enthalten.", INSIDE, True),
        ("Die Überdeckung des Intervalls ist nominell.", INSIDE, True),
        # judgments and the measurement reading are never supported by the facts
        ("Das Prognoseintervall ist schmal.", INSIDE, False),
        ("Das Prognoseintervall ist nicht schmal.", INSIDE, False),
        ("Die Prognose ist realistisch.", INSIDE, False),
        ("Die Schätzung ist zuverlässig.", OUTSIDE, False),
        ("Das Prognoseintervall entspricht der Messunsicherheit.", INSIDE, False),
        ("Das Prognoseintervall ist eng.", CRACK, False),
        # vocabulary without a claim
        ("Der tatsächliche Wert kann außerhalb des Prognoseintervalls liegen.", INSIDE, None),
        ("Die Prognose ist eine Modellschätzung und keine Messung.", INSIDE, None),
        ("Um die Prognose zuverlässig zu prüfen, sind Bohrkerne nötig.", INSIDE, None),
    ],
)
def test_interval_claims(text: str, case: InspectionInput, expected: bool | None) -> None:
    assert outcome(text, case) is expected


def test_claims_are_located_in_the_checked_text() -> None:
    text = "Zur Einordnung: Die **Schwelle** ist klar überschritten."
    shown = checked_text(text)
    claims = extract_claims(shown)
    assert {(c.type, c.kind) for c in claims} == {
        ("crack_decision", "positive"),
        ("crack_decision", "clear"),
    }
    assert all(shown[c.start : c.end] == c.text for c in claims)


def test_the_labelled_set_gives_the_published_precision_and_recall() -> None:
    rows = {row.claim: row for row in evaluate_claim_set(project_path(CLAIM_SET_PATH))}
    assert rows["all"].sentences == 96
    assert rows["all"].true_positives + len(rows["all"].false_negatives) == 43
    for row in rows.values():
        assert (row.precision, row.recall) == (1.0, 1.0), (row.false_positives, row.false_negatives)
    published = RESULTS.read_text(encoding="utf-8")
    assert f"<!-- claim-set:begin -->\n{claim_set_block().strip()}\n<!-- claim-set:end -->" in (
        published
    )


def test_v4_is_the_default_and_v5_adds_claims_only() -> None:
    sheet = build_facts(NO_CRACK)
    text = "Die 3 Befunde zeigen deutlich einen Riss. Die Sichtprüfung ist nötig."
    v4 = check_narrative_text(text)
    assert v4 == check_narrative_text(text, version=4, sheet=sheet)
    v5 = check_narrative_text(text, version=5, sheet=sheet)
    assert [c for c in v5.checks if c.kind != "claim"] == v4.checks
    assert {c.value for c in v5.violations if c.kind == "claim"} == {"crack_decision"}
    with pytest.raises(ValueError, match="fact sheet"):
        check_narrative_text(text, version=5)


@pytest.mark.parametrize("case", load_cases(project_path(CONFIG.cases_path)), ids=str)
def test_code_rendered_text_verifies_against_its_own_facts(case: InspectionInput) -> None:
    sheet = build_facts(case)
    checked = check_narrative(template_draft(sheet).sections(), version=5, sheet=sheet)
    assert not [c for c in checked.violations if c.kind == "claim"]


@pytest.mark.smoke
@pytest.mark.parametrize("config_path", ["configs/report.yaml", "configs/report_gpu.yaml"])
def test_published_replays_rescore_to_the_identical_v4_tables(
    tmp_path: Path, config_path: str
) -> None:
    config = load_config(Path(config_path), ReportConfig)
    assert config.results_doc is not None and config.figures_dir is not None
    published_doc = project_path(config.results_doc)
    published_figure = project_path(config.figures_dir) / "model_comparison.png"
    doc = tmp_path / "report.md"
    shutil.copyfile(published_doc, doc)
    local = config.model_copy(
        update={
            "results_doc": doc,
            "figures_dir": tmp_path / "figures",
            "artifacts_dir": tmp_path / "artifacts",
        }
    )
    replays = project_path(config.replay_dir)
    # The published figures come from a fresh process; other modules (crack figures) change
    # matplotlib's global style on import, so render with the file defaults.
    with matplotlib.rc_context():
        matplotlib.rc_file_defaults()
        run = run_comparison(
            local,
            load_cases(project_path(config.cases_path)),
            client_factory=lambda model: ReplayClient.from_directory(replays, model),
            source="replay",
            record_replays=False,
        )
    assert all(row.replay_misses == 0 for row in run.metrics)
    assert doc.read_bytes() == published_doc.read_bytes()
    assert (tmp_path / "figures" / "model_comparison.png").read_bytes() == (
        published_figure.read_bytes()
    )


@pytest.mark.smoke
@pytest.mark.parametrize("config_path", ["configs/report.yaml", "configs/report_gpu.yaml"])
def test_the_published_recheck_matches_the_recorded_replies(config_path: str) -> None:
    from baulens.report.recheck import recheck_block, recheck_marker

    config = load_config(Path(config_path), ReportConfig)
    recheck = recheck_recorded(config, load_cases(project_path(config.cases_path)))
    assert all(row.replay_misses == 0 for row in recheck.rows)
    marker = recheck_marker(config)
    block = recheck_block(recheck, Path(config_path)).strip()
    assert f"<!-- {marker}:begin -->\n{block}\n<!-- {marker}:end -->" in RESULTS.read_text(
        encoding="utf-8"
    )


def test_laptop_recheck_catches_the_hand_reviewed_problems() -> None:
    recheck = recheck_recorded(CONFIG, load_cases(project_path(CONFIG.cases_path)))
    rejected = {(row.model, case) for row in recheck.rows for case in row.rejected_v5}
    accepted = sum(row.accepted_v4 for row in recheck.rows)
    assert accepted == 11
    # the hand review found problems in all accepted narratives except gemma PB-018 and PB-024
    assert ("gemma3:4b", "PB-018") not in rejected and ("gemma3:4b", "PB-024") not in rejected
    assert len(rejected) == 8
    # missed: llama PB-005 only refers to a crack classification the case does not have
    assert ("llama3.2:3b", "PB-005") not in rejected


# --- delivery path ------------------------------------------------------------------------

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
    # the correction prompt names the unverified claim
    correction = client.calls[1][-1].content
    assert "„realistisch“" in correction and "nicht gedeckt" in correction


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
    # v5 asks for a correction that was never recorded; the template is delivered
    assert stricter.status == "replay_miss" and stricter.fallback_used


@pytest.mark.smoke
def test_cli_recheck_writes_only_its_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import re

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
    # CI may force colour and a narrow box; compare the message without styling or wrapping.
    unstyled = re.sub(r"\x1b\[[0-9;]*m", "", missing.output)
    plain = " ".join(re.sub(r"[─-╿]", " ", unstyled).split())
    assert "recheck-v5:default:begin/end" in plain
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
