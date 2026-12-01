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

v2 first normalises both the answer and the cited text: Unicode compatibility forms (NFKC,
so "℃" becomes "°C" and "N/mm2" equals "N/mm²"), typographic dashes and spaces, runs of
spaces, "Grad Celsius" as "°C", and a few spelled-out units as their symbols ("Newton pro
Quadratmillimeter" as "N/mm²", "Millimeter" as "mm"). It then requires

* a number with a unit to match a cited occurrence of the same value *with the same unit*
  ("2,5 cm" does not match "2,5 mm", "N/mm³" not "N/mm²", "4 N" not "4 kN" even if a bare
  "4" appears elsewhere). "N/mm²" and "MPa" are one unit; "kN", "%" and "°C" are distinct. A
  unit written once after a list or range ("32,5, 42,5 und 52,5 MPa") applies to every
  member. A number without a unit in the answer matches on value;
* dates and clock times to appear as whole tokens ("1.01.2020" does not match inside
  "11.01.2020");
* standard designations (prefixes in any case, so "iso 9001" is one) to match in full:
  number, parts, national annexes (``/NA``), edition and amendments (``+A2:2021``).
  "DIN EN 206" is unsupported by "DIN EN 206-1" or "DIN EN 206:2014", and "EN 206:2013" by
  "EN 206:2013+A2:2021". A national adoption prefix is optional ("EN 206" and "DIN EN 206"
  are the same designation);
* concrete strength classes (``C30/37``, ``LC25/28``) to appear as the same class, not as two
  numbers from different classes;
* digit strings to be well formed: ``1.000.5`` and ``1000,,5`` are rejected instead of being
  read as two numbers;
* every chunk-ID-like token in the answer text (``mauerwerk#20``, ``beton#1-extra``,
  ``BETON#1``, ``beton#1/foo``) to be exactly a retrieved chunk ID, in the same case; an ID
  ends only at a closing bracket, whitespace, comma or semicolon. Chunk IDs and footnote
  markers such as ``[1]`` are removed before numbers are extracted, so they are neither claims
  nor violations. A bracketed number counts as a footnote only directly after a word or
  punctuation, not after a word that introduces a value ("beträgt [999]"), not after ":" or
  "=" and not before a unit; any other bracketed number is read as a plain number ("[4] MPa"
  as "4 MPa").

Known limits of v2: it is a rule-based check of the notations above. Numbers written in other
ways (units it does not know, other spelled-out forms, values split across sentences) and
claims without numbers are not checked, and it makes no claim of robustness against answers
written to evade it.

What neither version verifies: that the prose around the numbers is true, that a number is
used for the right quantity (a value copied from the wrong sentence of a cited chunk
passes), or that the answer addresses the question. The hand review in the results covers
that.
"""

import re
import unicodedata
from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict

from baulens.report.numbers import NumberToken, classify_unit, extract, normalize_reference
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

_ID_TOKEN = re.compile(r"(?<![\w#-])[^\W_][\w-]*#[^\s\]),;]*")
_ID_EXACT = re.compile(r"[^\W_][\w-]*#[0-9]+")
_FOOTNOTE = re.compile(r"\[\s*\d{1,3}(?:\s*[,;]\s*\d{1,3})*\s*\]")
_VALUE_WORDS = frozenset(
    {"beträgt", "betragen", "betrug", "liegt", "liegen", "lag", "von", "bei", "um", "auf"}
    | {"über", "unter", "bis", "etwa", "ca.", "rund", "mindestens", "höchstens", "maximal"}
    | {"minimal", "zwischen", "und", "oder", "sind", "ist", "=", "nur", "nach", "mit"}
)
_DESIGNATION = re.compile(
    r"(?<![\w])(?:(?:DIN|EN|ISO|IEC|ÖNORM|SN)\s+)+[0-9]{1,5}(?:-[0-9]{1,3})*"
    r"(?:/[A-Za-z0-9]+)*(?::[0-9]{4}(?:-[0-9]{2})?)?"
    r"(?:\+A[0-9]{1,2}(?::[0-9]{4}(?:-[0-9]{2})?)?)*(?![\w+-])",
    re.IGNORECASE,
)
# 6: concrete strength classes (C30/37, LC25/28) are compared as one token.
_STRENGTH_CLASS = re.compile(r"(?<![\w/])(L?C) ?([0-9]{1,3})/([0-9]{1,3})(?![\w/])")
_NATIONAL_PREFIX = re.compile(r"^(?:DIN|ÖNORM|SN) (?=(?:EN|ISO|IEC) )")
_EXPONENT = re.compile(r"(?<![\w])(km|mm|cm|dm|µm|μm|m)([23])(?![\w])")
_CELSIUS = re.compile(r"(?:Grad\s+Celsius|°\s+C\b)", re.IGNORECASE)
# Spelled-out units, written as their symbols before comparison.
_UNIT_WORDS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(r"(?<![\w])" + words + r"(?![\w])", re.IGNORECASE), symbol)
    for words, symbol in (
        (r"Newton\s+(?:pro|je)\s+Quadratmillimeter", "N/mm²"),
        (r"Kilogramm\s+(?:pro|je)\s+Kubikmeter", "kg/m³"),
        (r"Megapascal", "MPa"),
        (r"Kilonewton", "kN"),
        (r"Millimetern?", "mm"),
        (r"Zentimetern?", "cm"),
    )
)
_SPACE_RUN = re.compile(r"[^\S\n]+")
_CARET_EXPONENT = re.compile(r"(?<=[A-Za-zµμ])\^([23])(?![0-9])")
_LIST_GAP = re.compile(r"^\s*(?:,|und|oder|bzw\.|sowie)\s*$")
_DIGIT_RUN = re.compile(r"[0-9]+(?:[.,]+[0-9]+)*")  # digits with any separators between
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


def _prepare(text: str) -> str:
    """v2 normalisation shared by answer and cited text (lengths may change)."""
    text = normalize_typography(unicodedata.normalize("NFKC", text))
    text = _SPACE_RUN.sub(" ", text)
    text = _CARET_EXPONENT.sub(lambda m: "²" if m[1] == "2" else "³", text)
    text = _EXPONENT.sub(lambda m: m[1] + ("²" if m[2] == "2" else "³"), text)
    text = _CELSIUS.sub("°C", text)
    for pattern, symbol in _UNIT_WORDS:
        text = pattern.sub(symbol, text)
    return _SPACE_RUN.sub(" ", text)


def _designation(text: str) -> str:
    return _NATIONAL_PREFIX.sub("", normalize_reference(text))


def _strength_class(match: re.Match[str]) -> str:
    return f"{match[1].upper()}{match[2]}/{match[3]}"


def _blank(text: str, spans: Sequence[tuple[int, int]]) -> str:
    for start, end in spans:
        text = text[:start] + " " * (end - start) + text[end:]
    return text


def _unwrap_numbers(text: str) -> str:
    """ "[4] MPa" is read as "4 MPa": a bracketed number that is not a footnote is a value."""
    return re.sub(
        r"\[\s*([0-9]{1,3}(?:\s*[,;]\s*[0-9]{1,3})*)\s*\]",
        lambda m: m[1],
        text,
    )


def _footnote_spans(text: str) -> list[tuple[int, int]]:
    """Bracketed numbers in footnote position; others stay in the text as numbers."""
    spans = []
    for match in _FOOTNOTE.finditer(text):
        before = text[: match.start()].rstrip()
        if not before or before[-1] in "[(:=":
            continue
        previous = before.split()[-1].casefold().strip("„“\"'()")
        if previous in _VALUE_WORDS:
            continue
        following = re.match(r"\s*([^\s\d,;:.!?()\[\]]+)", text[match.end() :])
        if following and classify_unit(following[1]) is not None:
            continue
        spans.append(match.span())
    return spans


def _with_list_units(text: str, tokens: Sequence[NumberToken]) -> list[str | None]:
    """Unit key per token; a list or range member without a unit takes the next one's."""
    units = [_unit_key(token) for token in tokens]
    for index in range(len(tokens) - 2, -1, -1):
        gap = text[tokens[index].unit_end : tokens[index + 1].start]
        if units[index] is None and units[index + 1] is not None and _LIST_GAP.match(gap):
            units[index] = units[index + 1]
    return units


def _unit_quantities(text: str) -> dict[Decimal, set[str | None]]:
    """Units seen with each value in prepared ``text``; ``None`` for a bare number."""
    extraction = extract(text)
    found: dict[Decimal, set[str | None]] = {}
    tokens = [token for token in extraction.numbers if not token.foreign]
    for token, unit in zip(tokens, _with_list_units(extraction.masked_text, tokens), strict=True):
        found.setdefault(token.value, set()).add(unit)
    for special in extraction.specials:
        if special.kind == "numeral":
            cardinal = parse_cardinal(special.text.lower())
            if cardinal is not None:
                found.setdefault(Decimal(cardinal), set()).add(None)
    return found


def _check_v2(answer: str, citations: Sequence[str], retrieved: Mapping[str, Chunk]) -> AnswerCheck:
    violations: list[Violation] = []
    if not answer.strip():
        violations.append(Violation(kind="empty_answer", text=""))
    cited = _citations(citations, retrieved, violations)
    source_text = _prepare("\n".join(f"{chunk.heading}\n{chunk.text}" for chunk in cited))
    source_designations = {_designation(m.group()) for m in _DESIGNATION.finditer(source_text)}
    source_text = _blank(source_text, [m.span() for m in _DESIGNATION.finditer(source_text)])
    source = _unit_quantities(source_text)
    source_normal = _normal(source_text)

    claim = _prepare(answer)
    checked = 0
    # Chunk-ID-like tokens must be exactly a retrieved ID; then they are not claims.
    ids = list(_ID_TOKEN.finditer(claim))
    for match in ids:
        written = match.group()
        if not _ID_EXACT.fullmatch(written) or written not in retrieved:
            violations.append(Violation(kind="unretrieved_citation", text=written))
    claim = _blank(claim, [m.span() for m in ids])
    # Standard designations are compared in full, then removed before numbers are read.
    designations = list(_DESIGNATION.finditer(claim))
    for match in designations:
        checked += 1
        if _designation(match.group()) not in source_designations:
            violations.append(Violation(kind="unsupported_number", text=match.group()))
    claim = _blank(claim, [m.span() for m in designations])
    # Strength classes are compared as whole classes, then removed before numbers are read.
    source_classes = {_strength_class(m) for m in _STRENGTH_CLASS.finditer(source_text)}
    classes = list(_STRENGTH_CLASS.finditer(claim))
    for match in classes:
        checked += 1
        if _strength_class(match) not in source_classes:
            violations.append(Violation(kind="unsupported_number", text=match.group()))
    claim = _blank(claim, [m.span() for m in classes])
    claim = _unwrap_numbers(_blank(claim, _footnote_spans(claim)))

    extraction = extract(claim)
    malformed: list[tuple[int, int]] = []
    for run in _DIGIT_RUN.finditer(extraction.masked_text):
        if not _WELL_FORMED.match(run.group()):  # also rejects repeated separators
            checked += 1
            malformed.append(run.span())
            violations.append(Violation(kind="malformed_number", text=run.group()))
    tokens = list(extraction.numbers)
    units = _with_list_units(extraction.masked_text, tokens)
    for token, unit in zip(tokens, units, strict=True):
        checked += 1
        if any(start <= token.start < end or start < token.end <= end for start, end in malformed):
            continue  # already reported as part of a malformed number
        if token.foreign:
            violations.append(Violation(kind="foreign_number", text=token.text))
            continue
        seen = source.get(token.value)
        if seen is None or (unit is not None and unit not in seen):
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
        if masked.kind == "standard":  # not expected after the designation pass
            checked += 1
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
