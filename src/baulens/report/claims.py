"""Claim ban and claim audit for the narrative prose (narrative checker v5, ADR 0008).

Checker v4 rejects numerals and a lexicon of findings, but says nothing about the remaining
prose. This module finds three kinds of claims in German narrative text with fixed rules:

- **crack_decision:** a crack is present (``positive``) or not (``negative``); the
  probability is above (``above``, strict), not above, below (strict) or not below
  (``not_below``, "erreicht") the threshold; the result is close to the threshold or
  borderline (``near``) or clear (``clear``); or a statement of crack or damage *risk*
  (``risk``), which the classifier does not output.
- **training_domain:** the inputs lie within (``inside``) or outside (``outside``) the training
  range, including "extrapoliert" and unusual inputs; and statements that explain the
  prediction or its uncertainty by the inputs (``explanation``).
- **interval:** certainty that the true strength lies in the interval (``certain``), the
  nominal reading (``nominal``), judgments of width, precision, reliability or plausibility
  (``judgement``), and the interval described as measurement uncertainty (``measurement``).

Two uses, deliberately different:

**Ban** (:func:`banned_claims`, the live check of checker v5). Code renders these facts; the
model may make no such claim at all. Every cue found is a violation, whatever its polarity,
hedge or truth, and also inside conditions and questions. Each sentence is searched as a
whole and every context word counts anywhere in the sentence, so ambiguity leads to
rejection. The ban also has cues of its own (``use="ban"``): compound crack nouns, damage
words, polarity and certainty words said of the classification, novelty and typicality
words said of the inputs, more names for the interval, and quality words said of the
estimate. Its context is read more widely than the audit's. Some harmless sentences are
rejected by design ("Der Rissbefund lässt sich klar erläutern"). English words are not
matched.

**Audit** (:func:`audit_claims`, post hoc only). Describes recorded narratives by verifying
each claim against the facts of the case. Sentences are split into clauses (at ``,``, ``;``,
``:``, dashes, brackets and "und", "aber", "oder", "sondern", "sowie"); conditional clauses
and indirect questions ("ob", "falls", "wenn", "sofern", "soweit", "inwieweit",
"inwiefern"), the main clause right after a condition, and questions assert nothing. A
negator ("nicht", "kein…", "nie") flips a claim only within its own phrase: up to three
words before the cue, inside the cue, or as the last or last-but-one word of the clause
after it. Any other negator in the clause, and a "dass" clause after a negated or denying
clause ("Es ist nicht so, dass …"), make the claim unverifiable. Hedges ("vermutlich",
"könnte", "nicht auszuschließen") keep the claim; a hedged statement of the opposite crack
decision is accepted only near the threshold. A modal verb weakens only the reading that the
true value lies in the interval, never an explicit guarantee. Explanations, risk statements,
certainty, quality judgments and claims about an analysis the case does not have are never
verified. The audit has known gaps (finite patterns, approximate clause splitting and
negation scope) and gates nothing.

Both work on a folded copy of the text in which ß becomes "ss" and ä, ö, ü become "ae",
"oe", "ue", so "Riß", "ueberschritten" and "ausserhalb" match the same patterns. Positions
refer to the unfolded text.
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
    "above",
    "not_above",
    "below",
    "not_below",
    "near",
    "clear",
    "risk",
    "inside",
    "outside",
    "explanation",
    "certain",
    "nominal",
    "judgement",
    "measurement",
    "reference",
]
Requirement = Literal[
    "crack_noun",
    "threshold",
    "threshold_in_sentence",
    "crack_context",
    "domain_object",
    "input_noun",
    "strength",
    "not_strength",
    "subject",
]
CueUse = Literal["both", "ban", "audit"]

_FOLD = {"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss", "Ä": "Ae", "Ö": "Oe", "Ü": "Ue", "ẞ": "SS"}


def fold(text: str) -> tuple[str, list[int]]:
    """``text`` with ß and umlauts spelled out, and the original index of every character."""
    chars: list[str] = []
    origin: list[int] = []
    for position, char in enumerate(text):
        replacement = _FOLD.get(char, char)
        chars.append(replacement)
        origin.extend([position] * len(replacement))
    return "".join(chars), origin


def _rx(pattern: str) -> re.Pattern[str]:
    return re.compile(fold(pattern)[0], re.IGNORECASE)


# Every pattern that starts with \w* starts with \b: without it, a long word costs quadratic
# time, because the search retries the \w* from every character of the word.
_THRESHOLD = r"\b\w*(schwelle|grenzwert)\w*|\bentscheidungsgrenze\w*|\bdefinierte\w* grenze"
# Context terms, checked in the clause (audit) or the sentence (ban, and the sentence-scope
# requirements in both).
_CONTEXT: dict[Requirement, re.Pattern[str]] = {
    "crack_noun": _rx(r"\b(riss|risse|risses|rissen|rissbildung\w*)\b"),
    "threshold": _rx(_THRESHOLD),
    "threshold_in_sentence": _rx(_THRESHOLD),
    "crack_context": _rx(
        r"\briss\w*|klassifi\w*|bildauswertung\w*|bildausschnitt\w*|\b\w*schwelle\w*"
        r"|entscheidungsgrenze\w*|\bbefund(es|s)?\b"
    ),
    "domain_object": _rx(
        r"trainings\w*|wertebereich\w*|erfahrungsbereich\w*|gültigkeitsbereich\w*"
        r"|anwendungsbereich\w*|datenbasis\w*|modellgrundlage\w*|\btrainiert\w*"
    ),
    "input_noun": _rx(
        r"eingabe\w*|eingangs\w*|rezeptur\w*|mischung\w*|parameter\w*|zusammensetzung\w*"
    ),
    "strength": _rx(r"\b\w*prognose\w*|\b\w*schätz\w*|vorhersage\w*|druckfestigkeit\w*"),
    "subject": _rx(
        r"\b\w*intervall\w*|überdeckung\w*|abdeckung\w*|\bspanne\b|bandbreite\w*"
        r"|streubereich\w*|unsicherheit\w*|\b\w*prognose\w*|\b\w*schätz\w*|vorhersage\w*"
    ),
}
_SENTENCE_SCOPE: frozenset[Requirement] = frozenset({"crack_context", "threshold_in_sentence"})
_CRACK_NOUNS = r"\b\w*riss(e|es|en)?\b|\brissbildung\w*|\brissig\w*|\bfissur\w*|\bhaarriss\w*"
# The ban reads context more widely than the audit: compound crack nouns ("Haarriss",
# "Netzrisse"), other words for the image classification, and more names for the training
# data and for the estimate. Wider context only rejects more.
_BAN_CONTEXT: dict[Requirement, re.Pattern[str]] = {
    "crack_noun": _rx(_CRACK_NOUNS),
    "crack_context": _rx(
        _CRACK_NOUNS + r"|\briss\w*|klassifi\w*|\bbild(es|s|er|ern)?\b|bildauswertung\w*"
        r"|bildprüfung\w*|bildausschnitt\w*|\baufnahme\w*|\beinstufung\w*|\beingestuft\b"
        r"|\b\w*schwelle\w*|entscheidungsgrenze\w*|\bbefund\w*|\bergebnis\w*"
        r"|\boberfläche\w*|\bbauteil\w*"
    ),
    "domain_object": _rx(
        r"trainings\w*|wertebereich\w*|erfahrungsbereich\w*|gültigkeitsbereich\w*"
        r"|anwendungsbereich\w*|datenbasis\w*|modellgrundlage\w*|\btrainiert\w*"
        r"|\bmodell\w*|\blern\w*|\bgelernt\w*|\bdaten\w*"
    ),
    "subject": _rx(
        r"\b\w*intervall\w*|überdeckung\w*|abdeckung\w*|\bspanne\b|bandbreite\w*"
        r"|streubereich\w*|unsicherheit\w*|\b\w*prognose\w*|\b\w*schätz\w*|vorhersage\w*"
        r"|vertrauensbereich\w*|konfidenz\w*|fehlerbereich\w*|ungewissheit\w*"
        r"|\b\w*festigkeit\w*|\bgrenzen\b|\bwert(e|es)?\b|\bangabe\w*|\bergebnis\w*"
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
    use: CueUse = "both"
    qualifiable: bool = False
    """A modal verb or "nominell" in the clause weakens the claim to the nominal reading."""


def _cue(
    type_: ClaimType,
    kind: ClaimKind,
    pattern: str,
    *requires: Requirement,
    hedged: bool = False,
    use: CueUse = "both",
    qualifiable: bool = False,
) -> _Cue:
    return _Cue(type_, kind, _rx(pattern), requires, hedged, use, qualifiable)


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
_CLEAR = (
    r"\beindeutig\w*|\bdeutlich\w*|\bzweifelsfrei\w*|\bweit\s+(über|unter|oberhalb|unterhalb)\b"
)
# "klar" also means "clearly" for explaining or stating something; the audit skips those.
_KLAR_NOT_DISTANCE = (
    r"(?!\s+(\w+\s+)?(erläuter|darstell|darzustell|beschreib|benenn|formulier|mach|stell"
    r"|kommunizier|dokumentier|gegliedert|strukturiert|verständlich)\w*)"
)

_CUES: tuple[_Cue, ...] = (
    # ban only: the nouns these claims are built on; the model refers to "den Rissbefund",
    # "die Befunde" or "die Prognose der Druckfestigkeit" instead
    _cue("crack_decision", "reference", _CRACK_NOUNS, use="ban"),
    _cue("crack_decision", "reference", _THRESHOLD + r"|\bcut[- ]?off\w*", use="ban"),
    # ban only: damage, whatever it refers to; the crack classifier outputs no damage
    _cue(
        "crack_decision",
        "reference",
        r"\b(un)?beschädig\w*|\bschaden\w*|\bschäden\w*|\bschädigung\w*|\bschadens\w*",
        use="ban",
    ),
    # ban only: polarity, salience, certainty and limits said of the image classification
    _cue(
        "crack_decision",
        "reference",
        r"\bpositiv\w*|\bnegativ\w*|\bauffällig\w*|\bsicher(e[nmrs]?)?\b|\bmit\s+sicherheit\b"
        r"|\bunsicher\w*|\bzuverlässig\w*|\bunzuverlässig\w*|\bverlässlich\w*|\beindeutig\w*"
        r"|\bgrenze\w*|\bjenseits\b",
        "crack_context",
        use="ban",
    ),
    _cue(
        "training_domain",
        "reference",
        r"trainings\w*|\btrainiert\w*|wertebereich\w*|erfahrungsbereich\w*"
        r"|gültigkeitsbereich\w*|anwendungsbereich\w*|datenbasis\w*|\blern\w*|\bgelernt\w*"
        r"|\bausreißer\w*",
        use="ban",
    ),
    # ban only: novelty or typicality of the inputs, or of the inputs for the model
    _cue(
        "training_domain",
        "reference",
        r"\bunbekannt\w*|\bbekannt\w*|\bneu(e[nmrs]?)?\b|\bneuartig\w*|\büblich\w*"
        r"|\bunüblich\w*|\bgängig\w*|\bgewöhnlich\w*|\bnormal\w*|\bvertraut\w*"
        r"|\bjenseits\b|\binnerhalb\b|\baußerhalb\b|\brepräsentativ\w*|\babgedeckt\w*",
        "input_noun",
        use="ban",
    ),
    _cue(
        "training_domain",
        "reference",
        r"\bunbekannt\w*|\bneu(e[nmrs]?)?\b|\bjenseits\b|\binnerhalb\b|\baußerhalb\b"
        r"|\brepräsentativ\w*|\babgedeckt\w*",
        "domain_object",
        use="ban",
    ),
    # ban only: certainty and quality words said of the estimate
    _cue(
        "interval",
        "reference",
        r"\beindeutig\w*|\bsicher(e[nmrs]?)?\b|\bmit\s+sicherheit\b|\bgesichert\w*"
        r"|\bunsicher(e[nmrs]?)?\b|\bgewiss\w*|\bungewiss\b"
        r"|\beingeschlossen\b|\bschließ\w*\b[^.]*?\bein\b|\bgenau\w*|\bexakt\w*"
        r"|\bzuverlässig\w*|\bverlässlich\w*|\bbelastbar\w*|\bvertrau\w*",
        "subject",
        use="ban",
    ),
    _cue(
        "interval",
        "reference",
        r"\b\w*intervall\w*|überdeckung\w*|\bspanne\b|bandbreite\w*|streubereich\w*"
        r"|vertrauensbereich\w*|konfidenz\w*|fehlerbereich\w*|fehlerband\w*|fehlerbalken\w*"
        r"|ungewissheit\w*|\bzwischen\b[^.]*?\bgrenzen\b"
        # where the true value lies; "die tatsächliche Festigkeit bestimmen" is no claim
        r"|\b(wahr|tatsächlich)\w*\s+(wert|druckfestigkeit|festigkeit)\w*\b[^.]*?"
        r"\b(liegt|liegen|innerhalb|außerhalb|zwischen|eingeschlossen|enthalten|erfasst"
        r"|abgedeckt|bereich)\w*",
        use="ban",
    ),
    # crack decision: a crack is present
    _cue("crack_decision", "positive", _PRESENCE, "crack_noun"),
    _cue("crack_decision", "positive", r"\bgerissen\w*|\brissbehaftet\w*"),
    _cue("crack_decision", "positive", r"\bals\s+riss\b"),
    _cue(
        "crack_decision",
        "positive",
        r"\bnicht\s+(auszuschließen|ausgeschlossen)\b",
        "crack_noun",
        hedged=True,
    ),
    # crack decision: comparisons with the threshold ("über" is strict, "erreicht" is not)
    _cue(
        "crack_decision",
        "above",
        r"\b(überschritten|überschreit\w*|übersteig\w*)\b",
        "threshold",
    ),
    _cue("crack_decision", "not_below", r"\berreicht\w*\b", "threshold"),
    _cue("crack_decision", "above", r"\b(über|oberhalb)" + _THRESHOLD_NP),
    _cue("crack_decision", "above", r"\bdarüber\b(?!\s+hinaus)", "threshold_in_sentence"),
    _cue(
        "crack_decision",
        "below",
        r"\b(unterschritten|unterschreit\w*|verfehlt\w*)\b",
        "threshold",
    ),
    _cue("crack_decision", "below", r"\b(unter|unterhalb)" + _THRESHOLD_NP),
    _cue("crack_decision", "below", r"\bdarunter\b", "threshold_in_sentence"),
    # crack decision: no crack
    _cue(
        "crack_decision",
        "negative",
        r"(?<!nicht )\b(auszuschließen|ausgeschlossen)\b",
        "crack_noun",
    ),
    _cue(
        "crack_decision",
        "negative",
        r"\brissfrei\w*|\bschadensfrei\w*|\bunbeschädigt\w*|\bunauffällig\w*|\bintakt\w*",
    ),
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
    _cue("crack_decision", "clear", _CLEAR, "crack_context"),
    _cue("crack_decision", "clear", r"\bklar\b", "crack_context", use="ban"),
    _cue("crack_decision", "clear", r"\bklar\b" + _KLAR_NOT_DISTANCE, "crack_context", use="audit"),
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
        r"\baußerhalb\b|\bhinaus\b|\babweich\w*|\bweich(t|en)\b|\bverl(ässt|assen)\b",
        "domain_object",
    ),
    _cue("training_domain", "outside", r"\bextrapol\w*"),
    _cue(
        "training_domain",
        "outside",
        r"\b(ungewöhnlich|untypisch|außergewöhnlich|atypisch)\w*",
        "input_noun",
    ),
    _cue("training_domain", "explanation", _UNCERTAIN_UP, "strength"),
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
        r"(\b(im|innerhalb)\b[^,;:]*?intervall\w*|\b(enthält|enthalten|umfasst|erfasst)\b|\bab\b)"
        r"|\b(enthält|umfasst|erfasst|deckt)\b[^,;:]*?\b(wahr|tatsächlich)\w*\s+(wert|festigkeit)",
        "subject",
        qualifiable=True,
    ),
    _cue("interval", "nominal", r"\bnominell\w*", "subject"),
    _cue(
        "interval",
        "judgement",
        r"\b(eng|enge[nmrs]?|schmal\w*|breit\w*|weit|weite[nmrs]?|klein\w*|groß\w*|gering\w*"
        r"|niedrig\w*|präzis\w*|genau|genaue[nmrs]?|ungenau\w*|exakt\w*|zuverlässig\w*"
        r"|unzuverlässig\w*|verlässlich\w*|belastbar\w*|realistisch\w*|unrealistisch\w*"
        r"|optimistisch\w*|pessimistisch\w*|plausib\w*|unplausib\w*|angemessen\w*"
        r"|konservativ\w*|vertrauenswürdig\w*|treffsicher\w*|robust\w*)\b",
        "subject",
    ),
    _cue(
        "interval",
        "judgement",
        r"\bim\s+(erwarteten|plausiblen|realistischen)\s+(bereich|rahmen)\b",
    ),
    _cue(
        "interval",
        "measurement",
        r"messunsicherheit\w*|messfehler\w*|messgenauigkeit\w*|toleranz\w*|prüfstreuung\w*"
        r"|\bunsicherheit\w*\s+(der|einer|bei\s+der)\s+(\w+\s+)?(messung|prüfung|bestimmung)\w*",
        "subject",
    ),
)

_NEGATOR = _rx(
    r"\b(nicht|kein|keine|keinen|keinem|keiner|keines|nie|niemals)\b(?!\s+(nur|zuletzt)\b)"
)
_NEGATED_CERTAINTY = _rx(
    r"\b(nicht|kein\w*)\s+(mit\s+sicherheit|sicher|garantiert|garantie|zwingend|unbedingt"
    r"|zweifelsfrei|in\s+jedem\s+fall|immer|stets|gewiss)\b"
)
_DENIAL = _rx(
    r"\b(falsch|unzutreffend|fraglich|unklar|zweifelhaft|bezweifel\w*|bestritten|widerlegt"
    r"|unwahr)\b"
)
_HEDGE = _rx(
    r"\b(möglicherweise|eventuell|vermutlich|womöglich|wohl|scheinbar|anscheinend|offenbar"
    r"|könnte\w*|kann|können|deute\w*|hindeut\w*|hinweis\w*|denkbar|gegebenenfalls)\b"
)
_QUALIFIER = _rx(r"\b(kann|können|könnte\w*|nominell\w*|erwart\w*|in der regel|meist\w*)\b")
_CAUSAL = _rx(
    r"\b(wegen|aufgrund|infolge|bedingt|erklärt\w*|erklären|verursach\w*|zurückzuführen"
    r"|zurückgeführt)\b"
    r"|\bdurch\s+(die|den|das|eine|einen)\s+(\w+\s+)?(abweich|extrapol|ungewöhnlich|untypisch)"
)
_NOT_ASSERTED = _rx(r"^\W*(ob|falls|wenn|sofern|soweit|inwieweit|inwiefern)\b")
_CONDITION = _rx(r"^\W*(falls|wenn|sofern|soweit)\b")
_DASS = _rx(r"^\W*dass\b")
_WORD = re.compile(r"\w+")
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+|\n+")
_CLAUSE_BREAK = _rx(r",(?=\s)|;|:(?=\s)|\s[-\u2013\u2014]\s|[()]|\b(und|aber|sondern|oder|sowie)\b")
_PRE_NEGATION_WORDS = 3
_POST_NEGATION_WORDS = 1

_FLIP: dict[ClaimKind, ClaimKind] = {
    "positive": "negative",
    "negative": "positive",
    "above": "not_above",
    "not_above": "above",
    "below": "not_below",
    "not_below": "below",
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
    unverifiable: str | None = None
    """Why the audit cannot verify the claim from its wording, if it cannot."""


@dataclass(frozen=True)
class ClaimVerdict:
    claim: Claim
    reason: str | None
    """Why the claim is a violation; ``None`` if the audit verified it."""
    fields: tuple[str, ...]


def _pieces(text: str, start: int, end: int, breaks: re.Pattern[str]) -> Iterator[tuple[int, int]]:
    position = start
    for match in breaks.finditer(text, start, end):
        if match.start() > position:
            yield position, match.start()
        position = match.end()
    if end > position:
        yield position, end


def _met(cue: _Cue, sentence: str, clause: str, *, ban: bool) -> bool:
    for requirement in cue.requires:
        if requirement == "not_strength":
            if not ban and _CONTEXT["strength"].search(clause):
                return False
            continue
        scope = sentence if ban or requirement in _SENTENCE_SCOPE else clause
        context = _BAN_CONTEXT.get(requirement, _CONTEXT[requirement]) if ban else None
        if not (context or _CONTEXT[requirement]).search(scope):
            return False
    return True


def _claim(
    text: str,
    origin: list[int],
    offset: int,
    match: re.Match[str],
    cue: _Cue,
    kind: ClaimKind,
    *,
    hedged: bool,
    unverifiable: str | None = None,
) -> Claim:
    start = origin[offset + match.start()]
    end = origin[offset + match.end() - 1] + 1
    return Claim(
        type=cue.type,
        kind=kind,
        start=start,
        end=end,
        text=text[start:end],
        hedged=hedged,
        unverifiable=unverifiable,
    )


# --- ban (live) ------------------------------------------------------------------------------


def find_banned(text: str) -> list[Claim]:
    """Every cue of the three claim types in ``text``, one per cue and sentence."""
    folded, origin = fold(text)
    claims: list[Claim] = []
    for start, end in _pieces(folded, 0, len(folded), _SENTENCE_BREAK):
        sentence = folded[start:end]
        seen: set[tuple[ClaimType, int]] = set()
        for cue in _CUES:
            if cue.use == "audit" or not _met(cue, sentence, sentence, ban=True):
                continue
            for match in cue.pattern.finditer(sentence):
                if (cue.type, match.start()) in seen:
                    continue
                seen.add((cue.type, match.start()))
                claims.append(_claim(text, origin, start, match, cue, cue.kind, hedged=cue.hedged))
    claims.sort(key=lambda claim: (claim.start, claim.end))
    return claims


_BAN_FIELDS: dict[ClaimType, tuple[str, ...]] = {
    "crack_decision": ("crack.label", "crack.crack_probability", "crack.threshold"),
    "training_domain": ("strength.in_training_domain",),
    "interval": ("strength.lower_mpa", "strength.upper_mpa", "strength.interval_coverage"),
}
_BAN_REASONS: dict[ClaimType, str] = {
    "crack_decision": "Aussage zum Rissbefund (Entscheidung, Schwelle, Eindeutigkeit oder "
    "Risiko); sie steht nur in den von Code erzeugten Befunden",
    "training_domain": "Aussage zum Trainingsbereich oder zu seiner Wirkung auf die Prognose; "
    "sie steht nur in den von Code erzeugten Befunden",
    "interval": "Aussage zum Prognoseintervall oder zur Güte der Prognose; sie steht nur in "
    "den von Code erzeugten Befunden",
}


def banned_claims(text: str) -> list[ClaimVerdict]:
    """The live v5 claim ban: every claim cue in model-written ``text`` is a violation."""
    return [
        ClaimVerdict(claim=claim, reason=_BAN_REASONS[claim.type], fields=_BAN_FIELDS[claim.type])
        for claim in find_banned(text)
    ]


# --- audit (post hoc) ------------------------------------------------------------------------


def _words(text: str) -> int:
    return len(_WORD.findall(text))


def _negation(
    clause: str, match: re.Match[str], negators: list[tuple[int, int]]
) -> tuple[int, int]:
    """(negators in the cue's own phrase, other negators in the clause)."""
    scoped = stray = 0
    for start, end in negators:
        inside = match.start() <= start and end <= match.end()
        before = end <= match.start() and _words(clause[end : match.start()]) <= _PRE_NEGATION_WORDS
        after = start >= match.end() and _words(clause[end:]) <= _POST_NEGATION_WORDS
        if inside or before or after:
            scoped += 1
        else:
            stray += 1
    return scoped, stray


_EMBEDDED = "steht in einem Nebensatz eines verneinten oder bestreitenden Satzes"
_STRAY_NEGATION = "eine Verneinung im Satzteil lässt sich der Aussage nicht sicher zuordnen"


def extract_claims(text: str) -> list[Claim]:
    """Claims of the three types in the asserted clauses of ``text``, for the audit."""
    folded, origin = fold(text)
    claims: list[Claim] = []
    for s_start, s_end in _pieces(folded, 0, len(folded), _SENTENCE_BREAK):
        sentence = folded[s_start:s_end]
        if sentence.rstrip().endswith("?"):
            continue
        negating = condition = False
        for c_start, c_end in _pieces(folded, s_start, s_end, _CLAUSE_BREAK):
            clause = folded[c_start:c_end]
            if not clause.strip(" \t,;:"):
                continue
            embedded = negating and bool(_DASS.search(clause))
            negating = bool(_NEGATOR.search(clause) or _DENIAL.search(clause))
            if _NOT_ASSERTED.search(clause):
                condition = bool(_CONDITION.search(clause))
                continue
            if condition:  # the main clause after "wenn …," holds only under the condition
                condition = False
                continue
            claims += _clause_claims(text, origin, c_start, sentence, clause, embedded=embedded)
    return claims


def _clause_claims(
    text: str, origin: list[int], offset: int, sentence: str, clause: str, *, embedded: bool
) -> list[Claim]:
    found: list[tuple[_Cue, re.Match[str]]] = []
    for cue in _CUES:
        if cue.use == "ban" or not _met(cue, sentence, clause, ban=False):
            continue
        match = cue.pattern.search(clause)
        if match is not None:
            found.append((cue, match))
    if not found:
        return []
    negated_certainty = _NEGATED_CERTAINTY.search(clause)
    consumed = [match.span() for cue, match in found if cue.hedged]
    if negated_certainty is not None:
        consumed.append(negated_certainty.span())
    negators = [
        neg.span()
        for neg in _NEGATOR.finditer(clause)
        if not any(start <= neg.start() < end for start, end in consumed)
    ]
    hedge = bool(_HEDGE.search(clause))
    causal = bool(_CAUSAL.search(clause))
    claims: list[Claim] = []
    seen: set[tuple[ClaimType, ClaimKind, bool]] = set()
    for cue, match in found:
        kind = cue.kind
        unverifiable = _EMBEDDED if embedded else None
        if cue.type == "interval" and kind == "certain" and negated_certainty is not None:
            kind = "nominal"
        else:
            scoped, stray = _negation(clause, match, [] if cue.hedged else negators)
            if scoped % 2 == 1:
                kind = _FLIP.get(kind, kind)
            if stray and unverifiable is None:
                unverifiable = _STRAY_NEGATION
            if cue.hedged and negators and unverifiable is None:
                unverifiable = _STRAY_NEGATION
        if cue.qualifiable and kind == "certain" and _QUALIFIER.search(clause):
            kind = "nominal"
        if cue.type == "training_domain" and causal:
            kind = "explanation"
        key = (cue.type, kind, unverifiable is None)
        if key in seen:
            continue
        seen.add(key)
        claims.append(
            _claim(
                text,
                origin,
                offset,
                match,
                cue,
                kind,
                hedged=hedge or cue.hedged,
                unverifiable=unverifiable,
            )
        )
    return claims


_CRACK_FIELDS = ("crack.label",)
_NEAR_FIELDS = ("crack.crack_probability", "crack.threshold")
_DOMAIN_FIELDS = ("strength.in_training_domain",)
_INTERVAL_FIELDS = ("strength.interval_coverage",)
_COMPARISON = {"above": "über", "not_above": "nicht über", "below": "unter", "not_below": "auf"}


def _side(probability: float, threshold: float) -> str:
    if probability > threshold:
        return "über"
    return "unter" if probability < threshold else "auf"


def _verify_crack(claim: Claim, sheet: FactSheet) -> tuple[str | None, tuple[str, ...]]:
    crack = sheet.case.crack
    if crack is None:
        return "Aussage zum Rissbefund, aber der Fall hat keine Rissklassifikation", _CRACK_FIELDS
    if claim.kind == "risk":
        return (
            "Aussage über ein Riss- oder Schadensrisiko; die Rissklassifikation trifft keine "
            "solche Aussage",
            _CRACK_FIELDS,
        )
    if claim.unverifiable is not None:
        return claim.unverifiable, _CRACK_FIELDS
    near = sheet.crack_near_threshold
    p, t = crack.crack_probability, crack.threshold
    if claim.kind in {"positive", "negative"}:
        found = crack.label == "crack"
        if (claim.kind == "positive") == found or (claim.hedged and near):
            return None, _CRACK_FIELDS
        verdict = "Riss erkannt" if found else "kein Riss erkannt"
        return f"widerspricht dem Rissbefund ({verdict})", _CRACK_FIELDS
    if claim.kind in _COMPARISON:
        holds = {"above": p > t, "not_above": p <= t, "below": p < t, "not_below": p >= t}
        if holds[claim.kind] or (claim.hedged and near):
            return None, _NEAR_FIELDS
        return (
            f"widerspricht dem Befund: die Risswahrscheinlichkeit liegt {_side(p, t)} der "
            "Entscheidungsschwelle",
            _NEAR_FIELDS,
        )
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
    if claim.kind == "explanation":
        return (
            "erklärt die Prognose oder ihre Unsicherheit mit den Eingaben; die Befunde nennen "
            "dafür weder einen Grund noch ein Maß",
            _DOMAIN_FIELDS,
        )
    if claim.unverifiable is not None:
        return claim.unverifiable, _DOMAIN_FIELDS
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
    if claim.kind in _INTERVAL_REASONS:
        return _INTERVAL_REASONS[claim.kind], _INTERVAL_FIELDS
    return claim.unverifiable, _INTERVAL_FIELDS


def verify_claim(claim: Claim, sheet: FactSheet) -> ClaimVerdict:
    if claim.type == "crack_decision":
        reason, fields = _verify_crack(claim, sheet)
    elif claim.type == "training_domain":
        reason, fields = _verify_domain(claim, sheet)
    else:
        reason, fields = _verify_interval(claim, sheet)
    return ClaimVerdict(claim=claim, reason=reason, fields=fields)


def audit_claims(text: str, sheet: FactSheet) -> list[ClaimVerdict]:
    """Every claim the audit finds in ``text`` with its verdict against ``sheet``."""
    return [verify_claim(claim, sheet) for claim in extract_claims(text)]
