"""Output contracts of the report generator: the draft, the checks and the run result."""

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

SectionName = Literal[
    "zusammenfassung",
    "druckfestigkeit",
    "rissbefund",
    "bewertung",
    "einschraenkungen",
    "empfehlung",
]
SECTION_ORDER: tuple[SectionName, ...] = (
    "zusammenfassung",
    "druckfestigkeit",
    "rissbefund",
    "bewertung",
    "einschraenkungen",
    "empfehlung",
)
SECTION_TITLES: dict[SectionName, str] = {
    "zusammenfassung": "Zusammenfassung",
    "druckfestigkeit": "Druckfestigkeit",
    "rissbefund": "Rissbefund",
    "bewertung": "Bewertung",
    "einschraenkungen": "Einschränkungen",
    "empfehlung": "Empfehlung",
}
FACT_SECTIONS: tuple[SectionName, ...] = ("zusammenfassung", "druckfestigkeit", "rissbefund")
"""Narrative mode: rendered by code from the input ("Befunde")."""
NARRATIVE_SECTIONS: tuple[SectionName, ...] = ("bewertung", "einschraenkungen", "empfehlung")
"""Narrative mode: written by the model (or the template fallback), checked to contain no
numbers and no findings."""
MAX_NARRATIVE_CHARS = 900
MAX_SECTION_CHARS = 2000
"""Longest section a model may write (free text); enforced when its reply is parsed."""
MAX_RENDERED_CHARS = 200_000
"""Longest section the report accepts: code-rendered findings for extreme but valid inputs
(for example 1.8e308 MPa, or 5e-324 kg/m³ with all its decimals) need far more than a
model's limit."""

DISCLAIMER = (
    "Hinweis: Dieser Prüfberichtsentwurf wurde automatisiert erstellt und enthält "
    "Modellschätzungen. Er ist kein Prüfbericht und muss vor jeder Verwendung von einer "
    "fachkundigen Ingenieurin oder einem fachkundigen Ingenieur geprüft werden. Er ersetzt "
    "weder eine normgerechte Druckfestigkeitsprüfung noch eine Begutachtung vor Ort."
)
"""Inserted by code, never generated. Deliberately free of numbers."""

Source = Literal["live", "replay", "fake", "template"]
NarrativeSource = Literal["template", "llm_experimental"]
"""Who wrote the delivered assessment, limitations and recommendations."""
Status = Literal["accepted", "rejected", "invalid", "error", "replay_miss", "template"]
Mode = Literal["free", "narrative"]
CheckStatus = Literal["ok", "invented", "misattributed", "inexact", "unbound", "restated"]
ViolationKind = Literal["invented", "misattributed", "inexact", "unbound", "restated"]
VIOLATION_KINDS: tuple[ViolationKind, ...] = (
    "invented",
    "misattributed",
    "inexact",
    "unbound",
    "restated",
)


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ReportDraft(_Model):
    """The part of the report written by the model (or by the template)."""

    zusammenfassung: str = Field(min_length=1, max_length=MAX_RENDERED_CHARS)
    druckfestigkeit: str | None = Field(default=None, min_length=1, max_length=MAX_RENDERED_CHARS)
    rissbefund: str | None = Field(default=None, min_length=1, max_length=MAX_RENDERED_CHARS)
    bewertung: str | None = Field(default=None, min_length=1, max_length=MAX_RENDERED_CHARS)
    einschraenkungen: str = Field(min_length=1, max_length=MAX_RENDERED_CHARS)
    empfehlung: str = Field(min_length=1, max_length=MAX_RENDERED_CHARS)

    def sections(self) -> dict[SectionName, str]:
        """Non-empty sections in report order."""
        values: dict[SectionName, str | None] = {
            name: getattr(self, name) for name in SECTION_ORDER
        }
        return {name: text for name, text in values.items() if text is not None}


class InspectionReport(_Model):
    """German inspection report draft ("Prüfberichtsentwurf")."""

    case_id: str
    draft: ReportDraft
    disclaimer: str = DISCLAIMER
    generator: str = Field(description="Model name, or 'template' for the deterministic text")
    prompt_version: str | None = None
    provenance: str = Field(
        default="Vorlagenbericht ohne Sprachmodell",
        description="Shown with the report: live model output, recorded replay or template",
    )

    def to_markdown(self) -> str:
        """Markdown for display. Every text is escaped, so no input metadata or model text
        can add a heading, a table, HTML or a comment; provenance and disclaimer come first,
        before any model-written text."""
        lines = [
            f"# Prüfberichtsentwurf {escape_markdown(self.case_id)}",
            "",
            f"_Herkunft: {escape_markdown(self.provenance)}_",
            "",
            f"> {escape_markdown(self.disclaimer)}",
            "",
        ]
        for name, text in self.draft.sections().items():
            lines += [f"## {SECTION_TITLES[name]}", "", escape_markdown(text), ""]
        return "\n".join(lines)


_MARKDOWN_SPECIAL = re.compile(r"([\\`*_{}\[\]<>#|~&])")
# Only meaningful at the start of a line, and every escaped text is a single line.
_BLOCK_START = re.compile(r"^([-+=]|\d+(?=[.)]))")


def escape_markdown(text: str) -> str:
    """One line of literal text: whitespace runs (including newlines) become one space and
    every character with a Markdown or HTML meaning is backslash-escaped; a leading list,
    setext or numbered-list marker is escaped too."""
    escaped = _MARKDOWN_SPECIAL.sub(r"\\\1", " ".join(text.split()))
    match = _BLOCK_START.match(escaped)
    if match is None:
        return escaped
    if match.group(1)[0].isdigit():
        end = match.end()
        return escaped[:end] + "\\" + escaped[end:]  # "1. …" would start a list
    return "\\" + escaped


class NumberCheck(_Model):
    """Verdict on one numeric token in the generated text."""

    section: str
    start: int
    end: int
    text: str
    kind: Literal["number", "numeral", "date", "time", "reference", "brace", "finding", "claim"]
    value: str | None = None
    unit: str | None = None
    status: CheckStatus
    matched_fields: list[str] = Field(default_factory=list)
    reason: str


class MaskedText(_Model):
    """A span excluded from number extraction, listed so the exclusion stays auditable."""

    section: str
    start: int
    end: int
    text: str
    kind: Literal["identifier", "standard"]


class FaithfulnessResult(_Model):
    checks: list[NumberCheck]
    masked: list[MaskedText] = Field(default_factory=list)

    @property
    def violations(self) -> list[NumberCheck]:
        return [check for check in self.checks if check.status != "ok"]

    @property
    def faithful(self) -> bool:
        return not self.violations

    def violation_counts(self) -> dict[ViolationKind, int]:
        counts = dict.fromkeys(VIOLATION_KINDS, 0)
        for check in self.violations:
            if check.status != "ok":
                counts[check.status] += 1
        return counts

    def matched_fields(self) -> set[str]:
        return {
            field for check in self.checks if check.status == "ok" for field in check.matched_fields
        }


class CompletenessItem(_Model):
    name: str
    satisfied: bool
    detail: str


class CompletenessResult(_Model):
    items: list[CompletenessItem]

    @property
    def score(self) -> float:
        return sum(item.satisfied for item in self.items) / len(self.items) if self.items else 1.0

    @property
    def missing(self) -> list[str]:
        return [item.name for item in self.items if not item.satisfied]


class LLMResponse(_Model):
    """One model reply with Ollama's timing counters (nanoseconds) when available."""

    text: str
    model: str
    source: Source
    done_reason: str | None = None
    latency_s: float = Field(ge=0)
    eval_count: int | None = None
    eval_duration_ns: int | None = None
    prompt_eval_count: int | None = None
    prompt_eval_duration_ns: int | None = None
    load_duration_ns: int | None = None
    total_duration_ns: int | None = None


AttemptKind = Literal["initial", "schema_retry", "correction"]


class Attempt(_Model):
    kind: AttemptKind
    response: LLMResponse
    schema_error: str | None = None
    violations: int | None = None
    raw_draft: dict[str, str] | None = Field(
        default=None,
        description="The sections as the model returned them, before code findings were added",
    )


class ReportResult(_Model):
    """Outcome of one guarded generation.

    ``delivered`` is what a caller may show: the model's report when it passed the
    faithfulness check, otherwise the deterministic template report. ``candidate`` keeps the
    last schema-valid model output for inspection, including rejected ones.
    """

    case_id: str
    input_sha256: str
    source: Source
    model: str | None
    mode: Mode | None = None
    prompt_version: str
    status: Status
    delivered: InspectionReport
    candidate: InspectionReport | None = None
    initial_faithfulness: FaithfulnessResult | None = None
    faithfulness: FaithfulnessResult | None = None
    completeness: CompletenessResult | None = None
    attempts: list[Attempt] = Field(default_factory=list)
    latency_s: float = Field(default=0.0, description="Sum over completed model calls")
    failed_call_s: float = Field(default=0.0, description="Wall time of calls that failed")
    fallback_used: bool = False
    narrative_source: NarrativeSource = Field(
        default="template",
        description="'template', or 'llm_experimental' when a checked model text is delivered",
    )
    note: str | None = None
