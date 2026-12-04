"""Checker errors on hand-labelled sentences: the number and findings checks, and the v5 claim
ban and the claim audit (precision and recall on the sets in ``data/report_claims``)."""

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict

from baulens.report.claims import CLAIM_TYPES
from baulens.report.facts import FactSheet, build_facts
from baulens.report.faithfulness import check_text
from baulens.report.narrative import audit_claim_text, ban_claim_text, check_narrative_text
from baulens.schemas import ConcreteMix, CrackPrediction, InspectionInput, StrengthPrediction


class LabelledSentence(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: Literal["free", "narrative"]
    correct: bool
    text: str
    note: str | None = None


class LabelledResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: Literal["free", "narrative"]
    correct_total: int
    false_positives: list[str]
    wrong_total: int
    false_negatives: list[str]


def load_labelled(path: Path) -> tuple[str, list[LabelledSentence]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return str(data["case_id"]), [LabelledSentence.model_validate(row) for row in data["sentences"]]


def evaluate_labelled(path: Path, cases: Sequence[InspectionInput]) -> list[LabelledResult]:
    """Run each labelled sentence through its mode's checker and count the misjudgements."""
    case_id, sentences = load_labelled(path)
    case = next((case for case in cases if case.case_id == case_id), None)
    if case is None:
        return []  # the labelled case is not part of this (e.g. limited) run
    sheet = build_facts(case)
    results = []
    for mode in ("free", "narrative"):
        rows = [sentence for sentence in sentences if sentence.mode == mode]
        flagged = {
            sentence.text: not (
                check_text(sentence.text, sheet)
                if mode == "free"
                else check_narrative_text(sentence.text)
            ).faithful
            for sentence in rows
        }
        results.append(
            LabelledResult(
                mode=mode,
                correct_total=sum(sentence.correct for sentence in rows),
                false_positives=[s.text for s in rows if s.correct and flagged[s.text]],
                wrong_total=sum(not sentence.correct for sentence in rows),
                false_negatives=[s.text for s in rows if not s.correct and not flagged[s.text]],
            )
        )
    return results


def labelled_summary(results: Sequence[LabelledResult]) -> str:
    lines = [
        "| Mode | Correct sentences flagged (false positives) | Wrong sentences passed "
        "(false negatives) |",
        "| --- | ---: | ---: |",
    ]
    for row in results:
        lines.append(
            f"| {row.mode} | {len(row.false_positives)} / {row.correct_total} | "
            f"{len(row.false_negatives)} / {row.wrong_total} |"
        )
    return "\n".join(lines) + "\n"


# --- claim check (narrative checker v5) ---------------------------------------------------

ClaimLabel = Literal["crack_decision", "training_domain", "interval"]
_MIX = ConcreteMix(
    cement=350,
    blast_furnace_slag=0,
    fly_ash=0,
    water=175,
    superplasticizer=0,
    coarse_aggregate=1000,
    fine_aggregate=800,
    age_days=28,
)


class ClaimProfile(BaseModel):
    """The facts a labelled claim sentence is judged against."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    crack_probability: float | None = None
    threshold: float | None = None
    in_training_domain: bool | None = None

    def case(self, name: str) -> InspectionInput:
        crack = None
        if self.crack_probability is not None and self.threshold is not None:
            crack = CrackPrediction(
                crack_probability=self.crack_probability,
                threshold=self.threshold,
                label="crack" if self.crack_probability >= self.threshold else "no_crack",
                model_name="labelled",
                model_version="labelled",
            )
        strength = None
        if self.in_training_domain is not None:
            strength = StrengthPrediction(
                point_mpa=38.2,
                lower_mpa=31.0,
                upper_mpa=45.4,
                interval_coverage=0.9,
                interval_method="split conformal (absolute residuals)",
                in_training_domain=self.in_training_domain,
                model_name="labelled",
                model_version="labelled",
            )
        return InspectionInput(
            case_id=name.replace("_", "-"),
            mix=_MIX if strength is not None else None,
            strength=strength,
            crack=crack,
        )


ClaimSemantics = Literal["ban", "gate", "audit"]
"""How a claim sentence is judged: the claim ban alone, the full live gate (checker v5 = v4
plus the ban), or the post-hoc audit against the facts."""
CLAIM_SEMANTICS: tuple[ClaimSemantics, ...] = ("ban", "gate", "audit")


class ClaimSentence(BaseModel):
    """One labelled sentence; the first set gives ``expected`` (audit semantics), the second
    gives ``ban`` and ``audit`` separately."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    claim: ClaimLabel
    profile: str
    expected: Literal["pass", "violation"] | None = None
    ban: Literal["pass", "violation"] | None = None
    audit: Literal["pass", "violation"] | None = None
    source: str | None = None
    tags: list[str] = []
    text: str

    def violation(self, semantics: ClaimSemantics) -> bool:
        """The expected verdict. Without an explicit ``ban`` label, every sentence that is not
        tagged ``mention`` makes a claim, so the ban (and the gate) should reject it."""
        if semantics == "audit":
            label = self.audit or self.expected
        else:
            label = self.ban or ("pass" if "mention" in self.tags else "violation")
        if label is None:
            raise ValueError(f"no expected verdict for {self.text!r}")
        return label == "violation"


class ClaimSet(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    profiles: dict[str, ClaimProfile]
    sentences: list[ClaimSentence]


class ClaimTypeResult(BaseModel):
    """Confusion counts of one semantics for one claim type; a violation is a positive."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    claim: ClaimLabel | Literal["all"]
    semantics: ClaimSemantics
    sentences: int
    true_positives: int
    false_positives: list[str]
    false_negatives: list[str]

    @property
    def precision(self) -> float:
        flagged = self.true_positives + len(self.false_positives)
        return self.true_positives / flagged if flagged else 1.0

    @property
    def recall(self) -> float:
        positives = self.true_positives + len(self.false_negatives)
        return self.true_positives / positives if positives else 1.0


def load_claim_set(path: Path) -> ClaimSet:
    return ClaimSet.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def _flagged(sentence: ClaimSentence, semantics: ClaimSemantics, sheet: FactSheet) -> bool:
    if semantics == "ban":
        return not ban_claim_text(sentence.text).faithful
    if semantics == "gate":
        return not check_narrative_text(sentence.text, version=5).faithful
    return not audit_claim_text(sentence.text, sheet).faithful


def evaluate_claim_set(
    path: Path,
    semantics: ClaimSemantics,
    *,
    crack_near_threshold_logit_delta: float = 1.0,
) -> list[ClaimTypeResult]:
    """Judge every labelled sentence under ``semantics``; one row per claim type and overall."""
    data = load_claim_set(path)
    sheets = {
        name: build_facts(
            profile.case(name), crack_near_threshold_logit_delta=crack_near_threshold_logit_delta
        )
        for name, profile in data.profiles.items()
    }
    flagged = [_flagged(s, semantics, sheets[s.profile]) for s in data.sentences]
    expected = [s.violation(semantics) for s in data.sentences]
    rows = []
    scopes: tuple[ClaimLabel | Literal["all"], ...] = (*CLAIM_TYPES, "all")
    for claim in scopes:
        chosen = [i for i, s in enumerate(data.sentences) if claim in {"all", s.claim}]
        texts = [data.sentences[i].text for i in chosen]
        rows.append(
            ClaimTypeResult(
                claim=claim,
                semantics=semantics,
                sentences=len(chosen),
                true_positives=sum(flagged[i] and expected[i] for i in chosen),
                false_positives=[
                    t for i, t in zip(chosen, texts, strict=True) if flagged[i] and not expected[i]
                ],
                false_negatives=[
                    t for i, t in zip(chosen, texts, strict=True) if expected[i] and not flagged[i]
                ],
            )
        )
    return rows


_SEMANTICS_TITLES: dict[ClaimSemantics, str] = {
    "ban": "Ban alone",
    "gate": "Live gate (v4 + ban)",
    "audit": "Audit",
}


def claim_set_summary(results: dict[ClaimSemantics, list[ClaimTypeResult]]) -> str:
    """Precision and recall per claim type, one column group per semantics."""
    order = [semantics for semantics in CLAIM_SEMANTICS if semantics in results]
    header = (
        "| Claim type | Sentences | "
        + " | ".join(f"{_SEMANTICS_TITLES[s]}: expected / flagged / P / R" for s in order)
        + " |"
    )
    lines = [header, "| --- | ---: | " + " | ".join("---:" for _ in order) + " |"]
    first = results[order[0]]
    for index, row in enumerate(first):
        cells = []
        for semantics in order:
            other = results[semantics][index]
            positives = other.true_positives + len(other.false_negatives)
            flagged = other.true_positives + len(other.false_positives)
            cells.append(f"{positives} / {flagged} / {other.precision:.2f} / {other.recall:.2f}")
        lines.append(f"| {row.claim} | {row.sentences} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
