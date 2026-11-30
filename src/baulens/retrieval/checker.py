"""Fail-closed check of a model answer against the chunks it cites.

An answer passes only if

* it cites at least one chunk, and every cited ID is one of the retrieved chunks;
* every number in it (German format, parsed by :mod:`baulens.report.numbers`) has the same
  value as a number in a *cited* chunk, a number in English decimal format (``61.9``) never
  passes;
* every other numeral token (number words such as "neun", Roman numerals, superscripts),
  date, clock time and standard reference ("DIN EN 450", "EN 206") appears in a cited
  chunk, as text or, for number words, as the same value.

What it does not verify: that the prose around the numbers is true, that a number is used
for the right quantity (a value copied from the wrong sentence of a cited chunk passes),
or that the answer addresses the question. The hand review in the results covers that.
"""

import re
from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict

from baulens.report.numbers import extract
from baulens.report.numerals import normalize_typography, parse_cardinal
from baulens.retrieval.chunking import Chunk

CHECKER_VERSION = 1
ViolationKind = Literal[
    "no_citation", "unretrieved_citation", "empty_answer", "unsupported_number", "foreign_number"
]


class Violation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: ViolationKind
    text: str


class AnswerCheck(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    violations: list[Violation]
    numbers_checked: int

    @property
    def passed(self) -> bool:
        return not self.violations


def _normal(text: str) -> str:
    return " ".join(normalize_typography(text).casefold().split())


def _contains(haystack: str, needle: str) -> bool:
    """``needle`` occurs as whole tokens: "CEM II" does not match inside "CEM III" and
    "DIN EN 450" not inside "DIN EN 4500". A needle that starts with a symbol (the "³" of
    "C³") may follow a letter."""
    before = r"(?<![\w])" if needle[:1].isalpha() else ""
    after = r"(?![\w])" if needle[-1:].isalnum() else ""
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


def check_answer(
    answer: str, citations: Sequence[str], retrieved: Mapping[str, Chunk]
) -> AnswerCheck:
    violations: list[Violation] = []
    if not answer.strip():
        violations.append(Violation(kind="empty_answer", text=""))
    if not citations:
        violations.append(Violation(kind="no_citation", text=""))
    cited = []
    for chunk_id in dict.fromkeys(citations):
        chunk = retrieved.get(chunk_id)
        if chunk is None:
            violations.append(Violation(kind="unretrieved_citation", text=chunk_id))
        else:
            cited.append(chunk)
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
    return AnswerCheck(violations=violations, numbers_checked=checked)


_DESCRIPTIONS: dict[ViolationKind, str] = {
    "no_citation": "Die Antwort nennt keine Quelle.",
    "unretrieved_citation": "Die Quelle {text} gehört nicht zu den gelieferten Auszügen.",
    "empty_answer": "Die Antwort ist leer, obwohl die Frage als beantwortbar markiert ist.",
    "unsupported_number": "„{text}“ steht in keinem der zitierten Auszüge.",
    "foreign_number": "„{text}“ ist kein deutsches Zahlenformat (Dezimalkomma verwenden).",
}


def describe(check: AnswerCheck) -> list[str]:
    return [_DESCRIPTIONS[v.kind].format(text=v.text) for v in check.violations]
