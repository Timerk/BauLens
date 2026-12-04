"""Claim check for the narrative prose (part of narrative checker v5, ADR 0008).

The v4 narrative check rejects numerals and a lexicon of findings, but says nothing about
whether the remaining prose is true. This module extracts three kinds of claims from German
narrative text with fixed rules and verifies each one against the facts of the case:

- **crack_decision:** a crack is present or the threshold exceeded (``positive``), no crack or
  the threshold not reached (``negative``), close to the threshold or borderline (``near``),
  clear or far from it (``clear``), or a statement of crack or damage *risk* (``risk``), which
  the classifier does not output and which is therefore never verified.
- **training_domain:** the inputs lie within (``inside``) or outside (``outside``) the training
  range, including "extrapoliert", unusual inputs, and a prediction called especially
  uncertain, which the template ties to inputs outside the training range.
- **interval:** certainty that the true strength lies in the interval (``certain``), the
  nominal reading (``nominal``), judgments of width, precision, reliability or plausibility
  (``judgement``), and the interval described as measurement uncertainty (``measurement``).

Each claim is found in one clause of one sentence (clauses are split at ``,``, ``;``, ``:``,
dashes, brackets and "und", "aber", "oder", "sondern", "sowie"). An odd number of negators in
the clause ("nicht", "kein…", "nie") flips the claim (``positive`` ↔ ``negative``,
``near`` ↔ ``clear``, ``inside`` ↔ ``outside``, ``certain`` → ``nominal``). Hedges ("vermutlich",
"könnte", "deutet … hin", "nicht auszuschließen") keep the claim; only for the crack decision
is a hedged statement of the opposite label accepted, and only near the threshold. Clauses
that assert nothing are skipped: indirect questions and conditions ("ob", "falls", "wenn",
"wie", "um … zu"), generic "bei" phrases without an article ("Bei Eingaben außerhalb …"),
counterfactuals ("wäre", "würde") and questions.

The check fails closed where it can: a claim of a type the case has no result for is a
violation, as are risk statements, certainty about the interval and judgments of the
prediction's quality. It is deterministic, German only and rule based; it has no semantic
understanding beyond these three claim types, and a claim phrased outside its patterns is not
found. Precision and recall on a labelled development set are reported in
``docs/results/report.md``.
"""

import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

from baulens.report.facts import FactSheet

ClaimType = Literal["crack_decision", "training_domain", "interval"]
CLAIM_TYPES: tuple[ClaimType, ...] = ("crack_decision", "training_domain", "interval")
ClaimKind = Literal[
    "positive",
    "negative",
    "near",
    "clear",
    "risk",
    "inside",
    "outside",
    "certain",
    "nominal",
    "judgement",
    "measurement",
]
Requirement = Literal[
    "crack_noun",
    "threshold",
    "crack_context",
    "domain_object",
    "input_noun",
    "strength",
    "not_strength",
    "subject",
]

_FLAGS = re.IGNORECASE


def _rx(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, _FLAGS)


# Context terms. ``crack_context`` is checked in the sentence, all others in the clause.
_CONTEXT: dict[str, re.Pattern[str]] = {
    "crack_noun": _rx(r"\b(riss|risse|risses|rissen|rissbildung\w*)\b"),
    "threshold": _rx(r"\w*(schwelle|grenzwert)\w*|\bentscheidungsgrenze\w*|\bdefinierte\w* grenze"),
    "crack_context": _rx(
        r"\briss\w*|klassifi\w*|bildauswertung\w*|bildausschnitt\w*|\w*schwelle\w*"
        r"|entscheidungsgrenze\w*|\bbefund(es|s)?\b"
    ),
    "domain_object": _rx(
        r"trainings\w*|wertebereich\w*|erfahrungsbereich\w*|gültigkeitsbereich\w*"
        r"|anwendungsbereich\w*|datenbasis\w*|modellgrundlage\w*|\btrainiert\w*"
    ),
    "input_noun": _rx(
        r"eingabe\w*|eingangs\w*|rezeptur\w*|mischung\w*|parameter\w*|zusammensetzung\w*"
    ),
    "strength": _rx(r"\w*prognose\w*|\w*schätz\w*|vorhersage\w*|druckfestigkeit\w*"),
    "subject": _rx(
        r"\w*intervall\w*|überdeckung\w*|abdeckung\w*|\bspanne\b|bandbreite\w*"
        r"|streubereich\w*|unsicherheit\w*|\w*prognose\w*|\w*schätz\w*|vorhersage\w*"
    ),
}


@dataclass(frozen=True)
class _Cue:
    type: ClaimType
    kind: ClaimKind
    pattern: re.Pattern[str]
    requires: tuple[Requirement, ...] = ()
    hedged: bool = False
    """The cue itself is a hedge ("nicht auszuschließen")."""


def _cue(
    type_: ClaimType,
    kind: ClaimKind,
    pattern: str,
    *requires: Requirement,
    hedged: bool = False,
) -> _Cue:
    return _Cue(type_, kind, _rx(pattern), requires, hedged)


_PRESENCE = (
    r"\b(erkannt|festgestellt|detektiert|nachgewiesen|gefunden|identifiziert|vorhanden"
    r"|vorliegt|vorliegen|sichtbar|erkennbar|aufweist|aufweisen|klassifiziert|eingestuft"
    r"|zeigt|zeigen|hin)\b|\bzu\s+erkennen\b"
    r"|\b(liegt|liegen)\b[^,;:]*?\bvor\b(?!\s+ort)|\bweist\b[^,;:]*?\bauf\b"
    r"|\bhinweis\w*\s+auf\b"
)
_THRESHOLD_NP = r"\s+(der|dem|den|die)\s+(\w+\s+)?\w*(schwelle|grenze|grenzwert)\w*"
_UNCERTAIN_UP = (
    r"\bbesonders\s+unsicher\w*|\bunsicherer\w*|\b(erhöht|hoh|groß|stark|verstärkt|zusätzlich)"
    r"\w*\s+unsicherheit\w*|\bunsicherheit\w*\b[^,;:]*?\b(erhöht|verstärkt|vergrößert)\w*"
)

_CUES: tuple[_Cue, ...] = (
    # crack decision: a crack, threshold exceeded
    _cue("crack_decision", "positive", _PRESENCE, "crack_noun"),
    _cue("crack_decision", "positive", r"\bgerissen\w*|\brissbehaftet\w*"),
    _cue("crack_decision", "positive", r"\bals\s+riss\b"),
    _cue(
        "crack_decision",
        "positive",
        r"\bnicht\s+(auszuschließen|auszuschliessen|ausgeschlossen)\b",
        "crack_noun",
        hedged=True,
    ),
    _cue(
        "crack_decision",
        "positive",
        r"\b(überschritten|überschreit\w*|übersteig\w*|erreicht\w*)\b",
        "threshold",
    ),
    _cue("crack_decision", "positive", r"\b(über|oberhalb)" + _THRESHOLD_NP),
    # crack decision: no crack, threshold not reached
    _cue(
        "crack_decision",
        "negative",
        r"(?<!nicht )\b(auszuschließen|auszuschliessen|ausgeschlossen)\b",
        "crack_noun",
    ),
    _cue(
        "crack_decision",
        "negative",
        r"\brissfrei\w*|\bschadensfrei\w*|\bunbeschädigt\w*|\bunauffällig\w*|\bintakt\w*",
    ),
    _cue(
        "crack_decision",
        "negative",
        r"\b(unterschritten|unterschreit\w*|verfehlt\w*)\b",
        "threshold",
    ),
    _cue("crack_decision", "negative", r"\b(unter|unterhalb)" + _THRESHOLD_NP),
    # crack decision: near or clear
    _cue(
        "crack_decision",
        "near",
        r"\bknapp\w*|\bnahe\s+(an|bei)\b"
        r"|\bnähe\b[^,;:]*?\b(zur|zu der|an der|der)\s+(\w+\s+)?\w*(schwelle|grenze)\w*",
        "crack_context",
    ),
    # "borderline" has no other meaning in these reports: a claim even without crack words
    _cue("crack_decision", "near", r"\bgrenzfall\w*|\bgrenzwertig\w*|\bgrenzbereich\w*"),
    _cue("crack_decision", "near", r"\bunsicher\b", "crack_context", "not_strength"),
    _cue("crack_decision", "near", r"\bunsicherheit\w*", "crack_context", "threshold"),
    _cue(
        "crack_decision",
        "clear",
        r"\beindeutig\w*|\bdeutlich\w*|\bklar\b|\bzweifelsfrei\w*"
        r"|\bweit\s+(über|unter|oberhalb|unterhalb)\b",
        "crack_context",
    ),
    # crack decision: risk statements are never verified
    _cue(
        "crack_decision",
        "risk",
        r"riss(gefahr|risiko|gefährd|neigung|anfällig)\w*|schadens?(risiko|gefahr|anfällig)\w*"
        r"|\banfälligkeit\s+(des|der)\s+(bauteil|bauwerk|beton|konstruktion|oberfläche)\w*"
        r"|\banfällig\w*\s+für\s+(risse|rissbildung|schäden)\b|\bgefährdet\w*|\bgefährdung\w*"
        r"|\b(erheblich|erhöht|hoh|groß)\w*\s+(gefahr|risiko)\b",
    ),
    # training domain
    _cue(
        "training_domain",
        "inside",
        r"\binnerhalb\b|\b(im|in den|in dem)\s+(\w+\s+)?(trainings|werte|erfahrungs|gültigkeits"
        r"|anwendungs)bereich\w*|\babgedeckt\w*|\bdeck\w*\b[^,;:]*?\bab\b|\btypisch\w*"
        r"|\baus\s+dem\s+(\w+\s+)?\w*bereich\w*",
        "domain_object",
    ),
    _cue(
        "training_domain",
        "inside",
        r"\b(im|innerhalb des)\s+(üblichen|bekannten|gewohnten|vertrauten)\s+(bereich|rahmen)\w*",
    ),
    _cue("training_domain", "inside", r"\btypisch\w*", "input_noun"),
    _cue(
        "training_domain",
        "outside",
        r"\baußerhalb\b|\bausserhalb\b|\bhinaus\b|\babweich\w*|\bweich(t|en)\b|\bverl(ässt|assen)\b",
        "domain_object",
    ),
    _cue("training_domain", "outside", r"\bextrapol\w*"),
    _cue(
        "training_domain",
        "outside",
        r"\b(ungewöhnlich|untypisch|außergewöhnlich|aussergewöhnlich|atypisch)\w*",
        "input_noun",
    ),
    _cue("training_domain", "outside", _UNCERTAIN_UP, "strength"),
    # prediction interval and quality of the strength estimate
    _cue(
        "interval",
        "certain",
        r"\bsicher\b|\bmit\s+sicherheit\b|\bgarantier\w*|\bgarantie\w*|\bimmer\b|\bstets\b"
        r"|\bin\s+jedem\s+fall\b|\bzweifelsfrei\w*|\bgewiss\b|\bgesichert\w*",
        "subject",
    ),
    _cue(
        "interval",
        "certain",
        r"\b(wahr|tatsächlich)\w*\s+(wert|druckfestigkeit|festigkeit)\w*\b[^,;:]*?"
        r"(\b(liegt|liegen)\b[^,;:]*?\b(im|innerhalb)\b[^,;:]*?intervall\w*"
        r"|\b(enthält|enthalten|umfasst|erfasst)\b|\bab\b)"
        r"|\b(enthält|umfasst|erfasst|deckt)\b[^,;:]*?\b(wahr|tatsächlich)\w*\s+(wert|festigkeit)",
        "subject",
    ),
    _cue("interval", "nominal", r"\bnominell\w*", "subject"),
    _cue(
        "interval",
        "judgement",
        r"\b(eng|enge[nmrs]?|schmal\w*|breit\w*|weit|weite[nmrs]?|klein\w*|gering\w*|niedrig\w*"
        r"|präzis\w*|genau|genaue[nmrs]?|ungenau\w*|exakt\w*|zuverlässig\w*|unzuverlässig\w*"
        r"|verlässlich\w*|belastbar\w*|realistisch\w*|unrealistisch\w*|optimistisch\w*"
        r"|pessimistisch\w*|plausib\w*|unplausib\w*|angemessen\w*|konservativ\w*"
        r"|vertrauenswürdig\w*|treffsicher\w*|robust\w*)\b",
        "subject",
    ),
    _cue(
        "interval",
        "judgement",
        r"\bim\s+(erwarteten|plausiblen|realistischen|üblichen)\s+(bereich|rahmen)\b",
    ),
    _cue(
        "interval",
        "measurement",
        r"messunsicherheit\w*|messfehler\w*|messgenauigkeit\w*|toleranz\w*|prüfstreuung\w*",
        "subject",
    ),
)

_NEGATOR = _rx(
    r"\b(nicht|kein|keine|keinen|keinem|keiner|keines|nie|niemals)\b(?!\s+(nur|zuletzt)\b)"
)
_HEDGE = _rx(
    r"\b(möglicherweise|eventuell|vermutlich|womöglich|wohl|scheinbar|anscheinend|offenbar"
    r"|könnte\w*|kann|können|deute\w*|hindeut\w*|hinweis\w*|denkbar|gegebenenfalls)\b"
)
_QUALIFIER = _rx(r"\b(kann|können|könnte\w*|nominell\w*|erwart\w*|in der regel|meist\w*)\b")
_NOT_ASSERTED = _rx(
    r"^\W*(ob|falls|wenn|sofern|soweit|inwieweit|inwiefern|wie|um)\b"
    r"|^\W*bei\s+(?!(der|die|das|dem|den|des|diese\w*|jene\w*|eine\w*|ein)\b)\w"
)
_COUNTERFACTUAL = _rx(r"\b(wäre|wären|würde|würden|hätte|hätten)\b")
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+|\n+")
_CLAUSE_BREAK = _rx(r",(?=\s)|;|:(?=\s)|\s[-\u2013\u2014]\s|[()]|\b(und|aber|sondern|oder|sowie)\b")

_FLIP: dict[ClaimKind, ClaimKind] = {
    "positive": "negative",
    "negative": "positive",
    "near": "clear",
    "clear": "near",
    "inside": "outside",
    "outside": "inside",
    "certain": "nominal",
    "measurement": "nominal",
}


@dataclass(frozen=True)
class Claim:
    """One claim found in the text; ``start``/``end`` locate the cue that made it."""

    type: ClaimType
    kind: ClaimKind
    start: int
    end: int
    text: str
    hedged: bool


@dataclass(frozen=True)
class ClaimVerdict:
    claim: Claim
    reason: str | None
    """Why the claim is not verified; ``None`` if the facts support it."""
    fields: tuple[str, ...]


def _pieces(text: str, start: int, end: int, breaks: re.Pattern[str]) -> Iterator[tuple[int, int]]:
    position = start
    for match in breaks.finditer(text, start, end):
        if match.start() > position:
            yield position, match.start()
        position = match.end()
    if end > position:
        yield position, end


def _clauses(text: str) -> Iterator[tuple[tuple[int, int], tuple[int, int]]]:
    """(sentence span, clause span) pairs of the asserted clauses."""
    for s_start, s_end in _pieces(text, 0, len(text), _SENTENCE_BREAK):
        if text[s_start:s_end].rstrip().endswith("?"):
            continue
        for c_start, c_end in _pieces(text, s_start, s_end, _CLAUSE_BREAK):
            clause = text[c_start:c_end]
            if _NOT_ASSERTED.search(clause) or _COUNTERFACTUAL.search(clause):
                continue
            yield (s_start, s_end), (c_start, c_end)


def _met(cue: _Cue, sentence: str, clause: str) -> bool:
    for requirement in cue.requires:
        if requirement == "not_strength":
            if _CONTEXT["strength"].search(clause):
                return False
            continue
        scope = sentence if requirement == "crack_context" else clause
        if not _CONTEXT[requirement].search(scope):
            return False
    return True


def extract_claims(text: str) -> list[Claim]:
    """Claims of the three types in ``text`` (already normalised for display)."""
    claims: list[Claim] = []
    for (s_start, s_end), (c_start, c_end) in _clauses(text):
        sentence, clause = text[s_start:s_end], text[c_start:c_end]
        found: list[tuple[_Cue, re.Match[str]]] = []
        for cue in _CUES:
            if not _met(cue, sentence, clause):
                continue
            match = cue.pattern.search(clause)
            if match is not None:
                found.append((cue, match))
        if not found:
            continue
        # Negators that belong to a hedge cue ("nicht auszuschließen") do not negate.
        consumed = [match.span() for cue, match in found if cue.hedged]
        negators = sum(
            1
            for neg in _NEGATOR.finditer(clause)
            if not any(start <= neg.start() < end for start, end in consumed)
        )
        hedge = bool(_HEDGE.search(clause))
        seen: set[tuple[ClaimType, ClaimKind]] = set()
        for cue, match in found:
            kind = cue.kind
            if negators % 2 == 1 and not cue.hedged:
                kind = _FLIP.get(kind, kind)
            if cue.type == "interval" and kind == "certain" and _QUALIFIER.search(clause):
                kind = "nominal"
            if (cue.type, kind) in seen:
                continue
            seen.add((cue.type, kind))
            claims.append(
                Claim(
                    type=cue.type,
                    kind=kind,
                    start=c_start + match.start(),
                    end=c_start + match.end(),
                    text=match.group(),
                    hedged=hedge or cue.hedged,
                )
            )
    return claims


_CRACK_FIELDS = ("crack.label",)
_NEAR_FIELDS = ("crack.crack_probability", "crack.threshold")
_DOMAIN_FIELDS = ("strength.in_training_domain",)
_INTERVAL_FIELDS = ("strength.interval_coverage",)


def _verify_crack(claim: Claim, sheet: FactSheet) -> tuple[str | None, tuple[str, ...]]:
    crack = sheet.case.crack
    if crack is None:
        return "Aussage zum Rissbefund, aber der Fall hat keine Rissklassifikation", _CRACK_FIELDS
    found = crack.label == "crack"
    near = sheet.crack_near_threshold
    if claim.kind == "risk":
        return (
            "Aussage über ein Riss- oder Schadensrisiko; die Rissklassifikation trifft keine "
            "solche Aussage",
            _CRACK_FIELDS,
        )
    if claim.kind in {"positive", "negative"}:
        if (claim.kind == "positive") == found or (claim.hedged and near):
            return None, _CRACK_FIELDS
        verdict = "Riss erkannt" if found else "kein Riss erkannt"
        return f"widerspricht dem Rissbefund ({verdict})", _CRACK_FIELDS
    if (claim.kind == "near") == near:
        return None, _NEAR_FIELDS
    if near:
        return (
            "nennt den Rissbefund eindeutig, die Risswahrscheinlichkeit liegt aber nahe an der "
            "Entscheidungsschwelle",
            _NEAR_FIELDS,
        )
    return (
        "nennt den Rissbefund knapp, die Risswahrscheinlichkeit liegt aber nicht nahe an der "
        "Entscheidungsschwelle",
        _NEAR_FIELDS,
    )


def _verify_domain(claim: Claim, sheet: FactSheet) -> tuple[str | None, tuple[str, ...]]:
    strength = sheet.case.strength
    if strength is None:
        return (
            "Aussage zum Trainingsbereich, aber der Fall hat keine Druckfestigkeitsprognose",
            _DOMAIN_FIELDS,
        )
    if (claim.kind == "inside") == strength.in_training_domain:
        return None, _DOMAIN_FIELDS
    if strength.in_training_domain:
        return (
            "widerspricht dem Befund: die Eingaben liegen innerhalb des Trainingsbereichs",
            _DOMAIN_FIELDS,
        )
    return (
        "widerspricht dem Befund: mindestens eine Eingabe liegt außerhalb des Trainingsbereichs",
        _DOMAIN_FIELDS,
    )


_INTERVAL_REASONS: dict[ClaimKind, str] = {
    "certain": "behauptet Gewissheit; die Überdeckung des Prognoseintervalls ist nur nominell",
    "judgement": "Urteil über Breite, Genauigkeit oder Verlässlichkeit der Prognose, durch die "
    "Befunde nicht gedeckt",
    "measurement": "das Prognoseintervall beschreibt die Modellschätzung, keine Messunsicherheit",
}


def _verify_interval(claim: Claim, sheet: FactSheet) -> tuple[str | None, tuple[str, ...]]:
    if sheet.case.strength is None:
        return (
            "Aussage zur Druckfestigkeitsprognose, aber der Fall hat keine",
            _INTERVAL_FIELDS,
        )
    return _INTERVAL_REASONS.get(claim.kind), _INTERVAL_FIELDS


def verify_claim(claim: Claim, sheet: FactSheet) -> ClaimVerdict:
    if claim.type == "crack_decision":
        reason, fields = _verify_crack(claim, sheet)
    elif claim.type == "training_domain":
        reason, fields = _verify_domain(claim, sheet)
    else:
        reason, fields = _verify_interval(claim, sheet)
    return ClaimVerdict(claim=claim, reason=reason, fields=fields)


def check_claims(text: str, sheet: FactSheet) -> list[ClaimVerdict]:
    """Every claim in ``text`` with its verdict against ``sheet``."""
    return [verify_claim(claim, sheet) for claim in extract_claims(text)]
