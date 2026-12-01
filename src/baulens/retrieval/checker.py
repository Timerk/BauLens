"""Fail-closed check of a model answer against the chunks it cites.

Two versions exist. **v1** produced the recorded replies and the published test results and
stays available unchanged, so the recordings replay exactly. **v2** fixes gaps found in the
review of those results; it is reported only as a post-hoc re-check of the recorded final
replies (see :func:`baulens.retrieval.answer_eval.recheck`).

An answer passes v1 only if

* it cites at least one chunk in ``quellen``, and every cited ID is one of the retrieved
  chunks;
* every number in it (German format, parsed by :mod:`baulens.report.numbers`) has the same
  value as a number in a *cited* chunk, and a number in English decimal format (``61.9``)
  never passes;
* every other numeral token (number words such as "neun", Roman numerals, superscripts),
  date, clock time and standard reference ("DIN EN 450", "EN 206") appears in a cited
  chunk, as text or, for number words, as the same value.

v2 additionally requires

* a number to match a cited number *with its unit* ("2,5 cm" does not match "2,5 mm",
  "N/mm³" not "N/mm²"; "N/mm²" and "MPa" are the same unit); a number without a unit in the
  answer, or one whose cited occurrence has no unit, matches on value;
* dates, clock times and standard designations to appear as whole tokens ("1.01.2020" does
  not match inside "11.01.2020", "DIN EN 206" not inside "DIN EN 206-1");
* digit strings to be well formed: a run such as ``1.000.5`` is rejected instead of being
  read as 1000 and 5;
* every chunk ID written into the answer text (``[mauerwerk#20]``) to be a retrieved chunk,
  matched as a whole token. Inline IDs and footnote markers such as ``[1]`` are removed
  before numbers are extracted, so they are neither claims nor violations.

What neither version verifies: that the prose around the numbers is true, that a number is
used for the right quantity (a value copied from the wrong sentence of a cited chunk
passes), or that the answer addresses the question. The hand review in the results covers
that.
"""

import re
from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict

from baulens.report.numbers import NumberToken, extract
from baulens.report.numerals import normalize_typography, parse_cardinal
from baulens.retrieval.chunking import Chunk

CheckerVersion = Literal[1, 2]
LATEST_CHECKER: CheckerVersion = 2
ViolationKind = Literal[
    "no_citation",
    "unretrieved_citation",
    "empty_answer",
    "unsupported_number",
    "foreign_number",
    "malformed_number",
]

_INLINE_ID = re.compile(r"(?<![\w-])([^\W_][\w-]*#\d+)(?![\w])")
_FOOTNOTE = re.compile(r"\[\s*\d{1,3}(?:\s*[,;]\s*\d{1,3})*\s*\]")
_DIGIT_RUN = re.compile(r"[0-9](?:[0-9]|[.,](?=[0-9]))*")
_WELL_FORMED = re.compile(
    r"^(?:[0-9]{1,3}(?:\.[0-9]{3})+(?:,[0-9]+)?"  # 1.000 / 1.000,5
    r"|[0-9]+,[0-9]+"  # 2,5
    r"|[0-9]+\.[0-9]+"  # 61.9 (English, rejected separately as foreign)
    r"|[0-9]{1,3}(?:,[0-9]{3})+\.[0-9]+"  # 1,040.5 (English)
    r"|[0-9]+)$"
)
_KNOWN_UNITS = frozenset({"MPa", "kg/m³", "%", "px", "d"})


class Violation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: ViolationKind
    text: str


class AnswerCheck(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    violations: list[Violation]
    numbers_checked: int
    version: int = 1

    @property
    def passed(self) -> bool:
        return not self.violations


def _normal(text: str) -> str:
    return " ".join(normalize_typography(text).casefold().split())


def _contains(haystack: str, needle: str) -> bool:
    """v1 token match: "CEM II" does not match inside "CEM III" and "DIN EN 450" not inside
    "DIN EN 4500". A needle that starts with a symbol (the "³" of "C³") may follow a letter."""
    before = r"(?<![\w])" if needle[:1].isalpha() else ""
    after = r"(?![\w])" if needle[-1:].isalnum() else ""
    return re.search(before + re.escape(needle) + after, haystack) is not None


def _contains_whole(haystack: str, needle: str) -> bool:
    """v2 token match. Additionally a needle starting with a digit may not continue a number
    ("1.01.2020" not inside "11.01.2020"), and one ending in a letter or digit may not be
    continued by a hyphen, slash or decimal part ("DIN EN 206" not inside "DIN EN 206-1")."""
    if needle[:1].isalpha():
        before = r"(?<![\w])"
    elif needle[:1].isascii() and needle[:1].isdigit():
        before = r"(?<![\w.,])"
    else:
        before = ""
    last = needle[-1:]
    if last.isascii() and last.isalnum():
        after = r"(?![\w\-/]|[.,][0-9])"
    else:
        after = r"(?![\w])" if last.isalnum() else ""
    return re.search(before + re.escape(needle) + after, haystack) is not None


def _values(text: str) -> set[Decimal]:
    extraction = extract(normalize_typography(text))
    values = {token.value for token in extraction.numbers if not token.foreign}
    for special in extraction.specials:
        if special.kind == "numeral":
            cardinal = parse_cardinal(special.text.lower())
            if cardinal is not None:
                values.add(Decimal(cardinal))
    return values


def _unit_key(token: NumberToken) -> str | None:
    if token.unit in _KNOWN_UNITS:
        return token.unit
    if token.unit == "other":
        return token.unit_text.rstrip(".")
    return None


def _quantities(text: str) -> dict[Decimal, set[str | None]]:
    """Units seen with each value in ``text``; ``None`` for a bare number or numeral."""
    extraction = extract(normalize_typography(text))
    found: dict[Decimal, set[str | None]] = {}
    for token in extraction.numbers:
        if not token.foreign:
            found.setdefault(token.value, set()).add(_unit_key(token))
    for special in extraction.specials:
        if special.kind == "numeral":
            cardinal = parse_cardinal(special.text.lower())
            if cardinal is not None:
                found.setdefault(Decimal(cardinal), set()).add(None)
    return found


def _citations(
    citations: Sequence[str], retrieved: Mapping[str, Chunk], violations: list[Violation]
) -> list[Chunk]:
    if not citations:
        violations.append(Violation(kind="no_citation", text=""))
    cited = []
    for chunk_id in dict.fromkeys(citations):
        chunk = retrieved.get(chunk_id)
        if chunk is None:
            violations.append(Violation(kind="unretrieved_citation", text=chunk_id))
        else:
            cited.append(chunk)
    return cited


def check_answer(
    answer: str,
    citations: Sequence[str],
    retrieved: Mapping[str, Chunk],
    *,
    version: CheckerVersion = 1,
) -> AnswerCheck:
    if version == 2:
        return _check_v2(answer, citations, retrieved)
    return _check_v1(answer, citations, retrieved)


def _check_v1(answer: str, citations: Sequence[str], retrieved: Mapping[str, Chunk]) -> AnswerCheck:
    violations: list[Violation] = []
    if not answer.strip():
        violations.append(Violation(kind="empty_answer", text=""))
    cited = _citations(citations, retrieved, violations)
    source_text = "\n".join(f"{chunk.heading}\n{chunk.text}" for chunk in cited)
    source_values = _values(source_text)
    source_normal = _normal(source_text)

    # Chunk IDs written into the answer text are references, not claims.
    claim = answer
    for chunk_id in sorted(retrieved, key=len, reverse=True):
        claim = claim.replace(chunk_id, " ")
    extraction = extract(normalize_typography(claim))
    checked = 0
    for token in extraction.numbers:
        checked += 1
        if token.foreign:
            violations.append(Violation(kind="foreign_number", text=token.text))
        elif token.value not in source_values:
            violations.append(Violation(kind="unsupported_number", text=token.text))
    for special in extraction.specials:
        checked += 1
        if _contains(source_normal, _normal(special.text)):
            continue
        cardinal = parse_cardinal(special.text.lower()) if special.kind == "numeral" else None
        if cardinal is not None and Decimal(cardinal) in source_values:
            continue
        violations.append(Violation(kind="unsupported_number", text=special.text))
    for masked in extraction.masked:
        if masked.kind == "standard":
            checked += 1
            if not _contains(source_normal, _normal(masked.text)):
                violations.append(Violation(kind="unsupported_number", text=masked.text))
    return AnswerCheck(violations=violations, numbers_checked=checked, version=1)


def _check_v2(answer: str, citations: Sequence[str], retrieved: Mapping[str, Chunk]) -> AnswerCheck:
    violations: list[Violation] = []
    if not answer.strip():
        violations.append(Violation(kind="empty_answer", text=""))
    cited = _citations(citations, retrieved, violations)
    source_text = "\n".join(f"{chunk.heading}\n{chunk.text}" for chunk in cited)
    source = _quantities(source_text)
    source_normal = _normal(source_text)

    # Inline chunk IDs must be retrieved; they and footnote markers are not claims.
    known = {chunk_id.casefold() for chunk_id in retrieved}
    for match in _INLINE_ID.finditer(answer):
        if match.group(1).casefold() not in known:
            violations.append(Violation(kind="unretrieved_citation", text=match.group(1)))
    claim = _FOOTNOTE.sub(" ", _INLINE_ID.sub(" ", answer))
    extraction = extract(normalize_typography(claim))
    checked = 0
    malformed: list[tuple[int, int]] = []
    for run in _DIGIT_RUN.finditer(extraction.masked_text):
        if not _WELL_FORMED.match(run.group()):
            checked += 1
            malformed.append(run.span())
            violations.append(Violation(kind="malformed_number", text=run.group()))
    for token in extraction.numbers:
        checked += 1
        if any(start <= token.start and token.end <= end for start, end in malformed):
            continue  # already reported as part of a malformed run
        if token.foreign:
            violations.append(Violation(kind="foreign_number", text=token.text))
            continue
        units = source.get(token.value)
        unit = _unit_key(token)
        if units is None or (unit is not None and unit not in units and None not in units):
            violations.append(Violation(kind="unsupported_number", text=token.text))
    for special in extraction.specials:
        checked += 1
        if _contains_whole(source_normal, _normal(special.text)):
            continue
        cardinal = parse_cardinal(special.text.lower()) if special.kind == "numeral" else None
        if cardinal is not None and Decimal(cardinal) in source:
            continue
        violations.append(Violation(kind="unsupported_number", text=special.text))
    for masked in extraction.masked:
        if masked.kind == "standard":
            checked += 1
            if not _contains_whole(source_normal, _normal(masked.text)):
                violations.append(Violation(kind="unsupported_number", text=masked.text))
    return AnswerCheck(violations=violations, numbers_checked=checked, version=2)


_DESCRIPTIONS: dict[ViolationKind, str] = {
    "no_citation": "Die Antwort nennt keine Quelle.",
    "unretrieved_citation": "Die Quelle {text} gehört nicht zu den gelieferten Auszügen.",
    "empty_answer": "Die Antwort ist leer, obwohl die Frage als beantwortbar markiert ist.",
    "unsupported_number": "„{text}“ steht in keinem der zitierten Auszüge.",
    "foreign_number": "„{text}“ ist kein deutsches Zahlenformat (Dezimalkomma verwenden).",
    "malformed_number": "„{text}“ ist keine gültige Zahl.",
}


def describe(check: AnswerCheck) -> list[str]:
    return [_DESCRIPTIONS[v.kind].format(text=v.text) for v in check.violations]
