"""Checker errors on hand-labelled sentences: the number and findings checks, and the v5
claim check (precision and recall on ``data/report_claims/labelled.yaml``)."""

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict

from baulens.report.claims import CLAIM_TYPES
from baulens.report.facts import build_facts
from baulens.report.faithfulness import check_text
from baulens.report.narrative import check_claim_text, check_narrative_text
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


class ClaimSentence(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    claim: ClaimLabel
    profile: str
    expected: Literal["pass", "violation"]
    tags: list[str] = []
    text: str


class ClaimSet(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    profiles: dict[str, ClaimProfile]
    sentences: list[ClaimSentence]


class ClaimTypeResult(BaseModel):
    """Confusion counts of the claim check for one claim type; a violation is a positive."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    claim: ClaimLabel | Literal["all"]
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


def evaluate_claim_set(
    path: Path, *, crack_near_threshold_logit_delta: float = 1.0
) -> list[ClaimTypeResult]:
    """Run the v5 claim check alone on every labelled sentence; one row per type and overall."""
    data = load_claim_set(path)
    sheets = {
        name: build_facts(
            profile.case(name), crack_near_threshold_logit_delta=crack_near_threshold_logit_delta
        )
        for name, profile in data.profiles.items()
    }
    flagged = {
        index: not check_claim_text(sentence.text, sheets[sentence.profile]).faithful
        for index, sentence in enumerate(data.sentences)
    }
    rows = []
    scopes: tuple[ClaimLabel | Literal["all"], ...] = (*CLAIM_TYPES, "all")
    for claim in scopes:
        chosen = [(index, s) for index, s in enumerate(data.sentences) if claim in {"all", s.claim}]
        rows.append(
            ClaimTypeResult(
                claim=claim,
                sentences=len(chosen),
                true_positives=sum(flagged[i] and s.expected == "violation" for i, s in chosen),
                false_positives=[s.text for i, s in chosen if flagged[i] and s.expected == "pass"],
                false_negatives=[
                    s.text for i, s in chosen if not flagged[i] and s.expected == "violation"
                ],
            )
        )
    return rows


def claim_set_summary(rows: Sequence[ClaimTypeResult]) -> str:
    lines = [
        "| Claim type | Sentences | Expected violations | Flagged | Precision | Recall |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        positives = row.true_positives + len(row.false_negatives)
        flagged = row.true_positives + len(row.false_positives)
        lines.append(
            f"| {row.claim} | {row.sentences} | {positives} | {flagged} | "
            f"{row.precision:.2f} | {row.recall:.2f} |"
        )
    return "\n".join(lines) + "\n"
