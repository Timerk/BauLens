"""Inspection report: combine the current results, pick a narrative source, show the report.

The report has two parts, shown separately: the **findings** rendered by code from the input
(every number), and a short **narrative** (assessment, limitations, recommendation) from the
template or, experimentally, from a language model. All labels come from fields the API sets
in code, never from report text.

Report text, notes and provenance never pass through Streamlit Markdown: they are
HTML-escaped and rendered with ``st.html`` (JavaScript disabled, DOMPurify-sanitised), and
the only markup added is the code-owned ``<mark>`` highlighting of checked numbers.
"""

import html
import json
from datetime import date
from typing import Any

import streamlit as st

from baulens_dashboard.client import (
    ApiClient,
    ApiError,
    ComponentStatus,
    NumberVerdict,
    RecordedCase,
    Report,
    ReportSection,
)
from baulens_dashboard.labels import (
    NARRATIVE_CHECK,
    REPLAY_LABEL,
    SOURCES,
    STATUS,
    VERDICTS,
    number,
)


def inspection_input(case_id: str) -> dict[str, Any] | None:
    """The ``InspectionInput`` built from the results currently shown in the other tabs."""
    case: dict[str, Any] = {"case_id": case_id}
    if "strength" in st.session_state:
        case["mix"] = st.session_state["mix"]
        case["strength"] = st.session_state["strength"]
    if "crack" in st.session_state:
        analysis = st.session_state["crack"]
        element = (st.session_state.get("crack_element") or "").strip() or None
        case["image"] = analysis["image"] | {"element": element}
        case["crack"] = analysis["prediction"]
    return case if len(case) > 1 else None


def highlighted(text: str, section: str, checks: list[NumberVerdict]) -> str:
    """Escaped HTML for one section, with checked numbers marked as verified or violating.

    The result is meant for ``st.html``, which does not interpret Markdown.
    """
    spans = sorted((c for c in checks if c["section"] == section), key=lambda c: c["start"])
    parts: list[str] = []
    cursor = 0
    for check in spans:
        if check["start"] < cursor or check["end"] > len(text):
            continue
        if text[check["start"] : check["end"]] != check["text"]:
            continue  # offsets that do not describe this text are not drawn
        css = "bl-ok" if check["status"] == "ok" else "bl-bad"
        label = VERDICTS.get(check["status"], check["status"])
        title = html.escape(f"{label}: {check['reason']}", quote=True)
        parts.append(html.escape(text[cursor : check["start"]]))
        parts.append(
            f'<mark class="{css}" title="{title}">'
            f"{html.escape(text[check['start'] : check['end']])}</mark>"
        )
        cursor = check["end"]
    parts.append(html.escape(text[cursor:]))
    joined = "".join(parts).replace("\r\n", "\n").replace("\r", "\n")
    return joined.replace("\n", "<br>")


def _sources(llm_mode: str) -> list[str]:
    return ["template", "replay"] if llm_mode == "replay" else ["template", "replay", "live"]


def render(client: ApiClient, status: ComponentStatus | None, llm_mode: str) -> None:
    left, right = st.columns([5, 6], gap="large")
    with left:
        st.markdown("##### Eingaben")
        case_id = st.text_input(
            "Vorgangsnummer", value=f"PB-{date.today():%Y%m%d}", max_chars=64
        ).strip()
        case = inspection_input(case_id)
        st.markdown(
            f"- Festigkeitsprognose: {'übernommen' if 'strength' in st.session_state else '—'}\n"
            f"- Rissbefund: {'übernommen' if 'crack' in st.session_state else '—'}"
        )
        source = st.radio(
            "Text für Bewertung, Einschränkungen und Empfehlung",
            _sources(llm_mode),
            format_func=lambda key: SOURCES[key],
            horizontal=False,
            help="Die Befunde mit allen Zahlen erzeugt immer der Code aus den Eingaben.",
        )
        if llm_mode == "replay":
            st.caption("Live-Generierung ist in dieser Demo deaktiviert.")
        recorded: RecordedCase | None = None
        model: str | None = None
        if source == "replay":
            st.warning(REPLAY_LABEL, icon=":material/history:")
            recorded = _recorded_case(client, status)
            if recorded is not None and recorded["models"]:
                model = st.selectbox("Aufgezeichnetes Modell", recorded["models"], key="model")
        elif source == "live":
            st.caption(
                "Experimentell: Ein lokales 3-4B-Modell braucht auf einer CPU 30–70 s; "
                "besteht sein Text die Prüfung nicht, wird der Vorlagentext ausgeliefert."
            )
        # A replay can only serve a recorded case; the user's own results are never sent.
        payload = (
            (recorded["case"] if recorded is not None else None) if source == "replay" else case
        )
        key = json.dumps([payload, source, model], sort_keys=True, default=str)
        if st.session_state.get("report_key") != key:
            # A report is only shown for the exact inputs it was generated from.
            st.session_state.pop("report", None)
            st.session_state.pop("report_key", None)
        ready = status is not None and status["ready"]
        if not ready:
            detail = status["detail"] if status is not None else "keine Verbindung"
            st.info(f"Das Berichtsmodul ist nicht verfügbar: {detail}", icon=":material/block:")
        elif payload is None and source == "replay":
            st.caption("Für Replay einen aufgezeichneten Fall wählen.")
        elif payload is None:
            st.caption("Zuerst eine Festigkeitsprognose oder einen Rissbefund erstellen.")
        create = st.button(
            "Bericht erstellen", type="primary", disabled=not ready or payload is None
        )
        if payload is not None:
            with st.expander("Übergebene Daten (InspectionInput)"):
                st.json(payload)
    if create and payload is not None:
        with right, st.spinner("Bericht wird erstellt …"):
            try:
                st.session_state["report"] = client.report(payload, source, model)
                st.session_state["report_key"] = key
            except ApiError as error:
                right.error(f"Bericht fehlgeschlagen: {error.detail}")
    with right:
        _result()


def _recorded_case(client: ApiClient, status: ComponentStatus | None) -> RecordedCase | None:
    if status is None or not status["ready"]:
        return None
    try:
        cases = client.recorded_cases()
    except ApiError as error:
        st.error(f"Aufzeichnungen nicht abrufbar: {error.detail}")
        return None
    if not cases:
        st.caption("Keine Aufzeichnungen vorhanden.")
        return None
    st.caption(
        "Replays gibt es nur für die aufgezeichneten Testfälle; die eigenen Ergebnisse werden "
        "dafür nicht verwendet."
    )
    index = st.selectbox(
        "Aufgezeichneter Fall",
        range(len(cases)),
        format_func=lambda i: str(cases[i]["case"]["case_id"]),
    )
    return cases[index]


def narrative_badge(report: Report) -> str:
    """Source badge for the narrative, from code-set fields only."""
    if report["replayed"]:
        return ":orange-badge[:material/history: Replay · LLM experimentell]"
    if report["experimental"]:
        return ":orange-badge[:material/science: LLM experimentell]"
    return ":gray-badge[:material/description: Vorlage]"


def section_html(section: ReportSection, checks: list[NumberVerdict]) -> str:
    title = html.escape(section["title"])
    body = highlighted(section["text"], section["name"], checks)
    return f'<div class="bl-report"><strong>{title}</strong><br>{body}</div>'


def plain_html(text: str, css: str = "bl-small") -> str:
    """Escaped plain text for ``st.html`` (used for notes, provenance and the disclaimer)."""
    return f'<div class="{css}">{highlighted(text, "", [])}</div>'


def _section_block(section: ReportSection, checks: list[NumberVerdict]) -> None:
    st.html(section_html(section, checks))


def _result() -> None:
    st.markdown("##### Prüfberichtsentwurf")
    report: Report | None = st.session_state.get("report")
    if report is None:
        st.caption("Noch kein Bericht erstellt.")
        return
    if report["replayed"]:
        st.warning(REPLAY_LABEL, icon=":material/history:")
    elif report["requested_source"] != "template" and report["fallback_used"]:
        st.info(
            "Der Modelltext wurde nicht ausgeliefert; der Bericht enthält den Vorlagentext.",
            icon=":material/shield:",
        )
    latency = "aufgezeichnete Laufzeit" if report["requested_source"] == "replay" else "Laufzeit"
    badges = [
        f":green-badge[{STATUS.get(report['status'], report['status'])}]"
        if report["status"] in {"accepted", "template"}
        else f":orange-badge[{STATUS.get(report['status'], report['status'])}]",
        f":gray-badge[Prüfung des Narrativs: {NARRATIVE_CHECK[report['narrative_check']]}]",
    ]
    if report["model"]:
        badges.append(f":gray-badge[{report['model']}]")
    if report["requested_source"] != "template":
        badges.append(f":gray-badge[{latency} {number(report['latency_s'])} s]")
    st.markdown(" ".join(badges))

    facts = [s for s in report["sections"] if s["origin"] == "code"]
    narrative = [s for s in report["sections"] if s["origin"] != "code"]
    with st.container(border=True):
        st.markdown(":blue-badge[:material/fact_check: Befunde · von Code aus den Eingaben]")
        for section in facts:
            _section_block(section, report["checks"])
    st.markdown(narrative_badge(report))
    for section in narrative:
        _section_block(section, report["checks"])
    st.html(plain_html(report["disclaimer"]))
    st.html(plain_html(f"Herkunft: {report['provenance']}"))
    if report["note"]:
        st.html(plain_html(report["note"]))
    _checks(report)
    st.download_button(
        "Als Markdown herunterladen",
        report["markdown"],
        file_name=f"{report['case_id']}.md",
        mime="text/markdown",
    )


def _checks(report: Report) -> None:
    checks = report["checks"]
    verified = sum(check["status"] == "ok" for check in checks)
    with st.expander(f"Prüfung: {verified} von {len(checks)} Angaben belegt"):
        st.dataframe(
            [
                {
                    "Angabe": check["text"],
                    "Abschnitt": check["section"],
                    "Ergebnis": VERDICTS.get(check["status"], check["status"]),
                    "Belegt durch": ", ".join(check["matched_fields"]) or "—",
                }
                for check in checks
            ],
            hide_index=True,
            width="stretch",
        )
    rejected = report["rejected_violations"]
    if rejected:
        with st.expander(f"Verworfener Modelltext: {len(rejected)} Beanstandungen"):
            st.dataframe(
                [
                    {
                        "Abschnitt": item["section"],
                        "Textstelle": item["text"],
                        "Ergebnis": VERDICTS.get(item["status"], item["status"]),
                        "Grund": item["reason"],
                    }
                    for item in rejected
                ],
                hide_index=True,
                width="stretch",
            )
