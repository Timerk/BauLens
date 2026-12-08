"""Narrative mode check: the model's text must contain no numbers and no findings.

In narrative mode code renders every fact ("Befunde"); the model writes only an assessment,
limitations and recommendations. Those texts are checked, failing closed:

1. The text is checked as it would be displayed: invisible and format characters (zero-width
   characters, soft hyphens, the combining grapheme joiner, variation selectors) are removed,
   the text is NFKC-normalised (composing decomposed umlauts, mapping fullwidth and
   compatibility characters), Unicode hyphens, minus signs and spaces are mapped, and
   Markdown or HTML markup is both a violation and stripped, so ``z**wei**`` is read as
   ``zwei``.
2. **Zero numerals** of any kind (:mod:`baulens.report.numerals`): digits of any script,
   numeric symbols, Roman numerals, number words, ordinals, fractions, multipliers and
   numeric compounds ("zwölfprozentig", "Fünfzehntel", "dreistufig").
3. **No braces** (no placeholders or template syntax).
4. **No restated findings or comparisons** (:data:`FINDINGS`): crack decisions, threshold
   comparisons, training-domain statements, statistical terms, units and pass/fail verdicts
   belong to the code-rendered findings only.

This check is **best effort** for the experimental LLM narrative; it does not claim to
recognise every notation of a number or every phrasing of a finding. Known limits: findings
phrased with synonyms outside :data:`FINDINGS` ("Rissgefahr"), numbers in other languages'
words, and words outside the German number vocabulary. The default report contains no
model-written text at all.

Versions: **v4** is rules 1 to 4 above, the check of the published comparison and its recorded
replies. **v5** adds the claim ban of :mod:`baulens.report.claims` (ADR 0008): the prose may
make no crack-decision, training-domain or prediction-interval claim at all, true or false;
code renders those facts in the findings. A claim phrased outside the ban's patterns still
passes. v5 is the default for new live narratives (``ReportConfig.narrative_checker``);
replays and ``report compare`` keep v4. Whether the rest of the prose is true or sensible is
not checked. :func:`audit_claim_text` verifies claims against the facts instead of banning
them; it describes recorded narratives post hoc and gates nothing.
"""

import re
import unicodedata
from collections.abc import Mapping

from baulens.config import NarrativeCheckerVersion
from baulens.report.claims import ClaimVerdict, audit_claims, banned_claims
from baulens.report.facts import FactSheet
from baulens.report.numerals import find_numerals, normalize_typography
from baulens.report.schemas import FaithfulnessResult, NumberCheck, SectionName

COMPARISON_NARRATIVE_CHECKER: NarrativeCheckerVersion = 4
"""The narrative check of the published comparison; its recorded replies are scored with it."""
LATEST_NARRATIVE_CHECKER: NarrativeCheckerVersion = 5

FINDINGS: tuple[tuple[str, str], ...] = (
    ("Rissbefund", r"\b(riss|risse|risses|rissen)\b|rissfrei\w*|rissbehaftet\w*|gerissen\w*"),
    ("Rissbefund", r"rissbildung\w*|rissbreite\w*|risstiefe\w*|rissverlauf\w*|rissöffnung\w*"),
    ("Befund", r"\b(erkannt|festgestellt|detektiert|nachgewiesen)\b"),
    ("Schwellenvergleich", r"schwelle\w*|grenzwert\w*"),
    (
        "Vergleich",
        r"überschritten|unterschritten|überschreit\w*|unterschreit\w*|\berreicht\w*"
        r"|\bnahe\s+(an|bei)\b|knapp\s+(über|unter)\b|oberhalb|unterhalb"
        r"|\b(höher|niedriger|größer|kleiner|geringer|stärker|schwächer)\s+als\b",
    ),
    (
        "Trainingsbereich",
        r"trainingsbereich\w*|trainingsdaten\w*|wertebereich\w*|datenbereich\w*|innerhalb"
        r"|außerhalb|ausserhalb|extrapol\w*",
    ),
    (
        "Statistik",
        r"intervall\w*|konfidenz\w*|wahrscheinlich\w*|überdeckung\w*|prognosewert\w*"
        r"|schätzwert\w*|signifikan\w*|streuung\w*|standardabweichung\w*",
    ),
    ("Einheit", r"\bmpa\b|n/mm|prozent\w*|promille\w*|%|‰|kg/m|\bpixel\w*|\bpx\b|\bkg\b"),
    ("Klasse", r"festigkeitsklasse\w*|expositionsklasse\w*|betonklasse\w*"),
    (
        "Bewertung eines Befunds",
        r"ausreichend\w*|unzureichend\w*|\bgenügend|ungenügend|bestanden|\bkonform\w*"
        r"|\berfüllt\b",
    ),
)
"""Vocabulary that states or compares a finding. Allowed, because they only *refer* to the
findings: "Rissbefund", "Rissklassifikation", "Druckfestigkeit", "Prognose",
"Modellschätzung", "Befunde"."""

_PATTERNS = tuple((label, re.compile(pattern, re.IGNORECASE)) for label, pattern in FINDINGS)
_BRACES = re.compile(r"[{}]")
_MARKUP = re.compile(r"[*~`#<>|\[\]\\&]")
# "_" inside a word ("lightgbm_conformal") is no emphasis in CommonMark: stripped, not flagged.
_STRIPPED = re.compile(r"[*_~`#<>|\[\]\\&]")
_INVISIBLE_EXTRA = frozenset(
    chr(code) for code in (0x034F, 0x115F, 0x1160, 0x3164, 0xFFA0, *range(0xFE00, 0xFE10))
)


def displayed_text(text: str) -> str:
    """The text as a reader sees it, for checking (see the module docstring)."""
    visible = "".join(
        char for char in text if unicodedata.category(char) != "Cf" and char not in _INVISIBLE_EXTRA
    )
    composed = unicodedata.normalize("NFKC", visible)
    composed = "".join(c for c in composed if unicodedata.category(c) not in {"Mn", "Me"})
    return normalize_typography(composed)


def _check(section: str, start: int, end: int, text: str, kind: str, reason: str) -> NumberCheck:
    return NumberCheck(
        section=section,
        start=start,
        end=end,
        text=text,
        kind="numeral" if kind == "numeral" else "brace" if kind == "brace" else "finding",
        value=text,
        status="invented" if kind in {"numeral", "brace"} else "restated",
        reason=reason,
    )


def _claim_check(section: str, verdict: ClaimVerdict) -> NumberCheck:
    claim = verdict.claim
    return NumberCheck(
        section=section,
        start=claim.start,
        end=claim.end,
        text=claim.text,
        kind="claim",
        value=claim.type,
        status="ok" if verdict.reason is None else "restated",
        matched_fields=list(verdict.fields),
        reason=verdict.reason or "Aussage durch die Befunde gedeckt (Audit)",
    )


def checked_text(text: str) -> str:
    """The displayed text without markup, as the rules see it."""
    return _STRIPPED.sub("", displayed_text(text))


def ban_claim_text(text: str, *, section: str = "text") -> FaithfulnessResult:
    """Only the v5 claim ban of one narrative text: every claim cue is a violation."""
    claims = banned_claims(checked_text(text))
    return FaithfulnessResult(checks=[_claim_check(section, verdict) for verdict in claims])


def audit_claim_text(text: str, sheet: FactSheet, *, section: str = "text") -> FaithfulnessResult:
    """The post-hoc claim audit of one narrative text, verified claims included."""
    claims = audit_claims(checked_text(text), sheet)
    return FaithfulnessResult(checks=[_claim_check(section, verdict) for verdict in claims])


def check_narrative_text(
    text: str,
    *,
    section: str = "text",
    version: NarrativeCheckerVersion = COMPARISON_NARRATIVE_CHECKER,
) -> FaithfulnessResult:
    """All checks of one narrative text (positions refer to the normalised text).

    ``version=5`` adds the claim ban.
    """
    shown = displayed_text(text)
    checks = [
        _check(section, m.start(), m.end(), m.group(), "brace", "Formatierung im Freitext")
        for m in _MARKUP.finditer(shown)
    ]
    text = _STRIPPED.sub("", shown)
    checks += [
        _check(
            section,
            n.start,
            n.end,
            n.text,
            "numeral",
            "Zahl im Freitext; Zahlen stehen nur in den Befunden",
        )
        for n in find_numerals(text, strict=True)
    ]
    checks += [
        _check(section, m.start(), m.end(), m.group(), "brace", "geschweifte Klammer im Freitext")
        for m in _BRACES.finditer(text)
    ]
    for label, pattern in _PATTERNS:
        for match in pattern.finditer(text):
            reason = f"{label} im Freitext; Befunde und Vergleiche stehen nur in den Befunden"
            checks.append(
                _check(section, match.start(), match.end(), match.group(), "finding", reason)
            )
    if version == 5:
        checks += [_claim_check(section, verdict) for verdict in banned_claims(text)]
    checks.sort(key=lambda check: check.start)
    return FaithfulnessResult(checks=checks)


def check_narrative(
    sections: Mapping[SectionName, str],
    *,
    version: NarrativeCheckerVersion = COMPARISON_NARRATIVE_CHECKER,
) -> FaithfulnessResult:
    """Check every narrative section and merge the results."""
    checks: list[NumberCheck] = []
    for name, text in sections.items():
        checks += check_narrative_text(text, section=name, version=version).checks
    return FaithfulnessResult(checks=checks)
