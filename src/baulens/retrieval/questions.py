"""The evaluation question set: loading, gold resolution, splits and the frozen test digest."""

import hashlib
import json
import random
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from baulens.retrieval.chunking import Chunk

Split = Literal["dev", "test"]


class Evidence(BaseModel):
    """A gold passage: a verbatim quote from the cleaned text of one document."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    doc: str
    quote: str = Field(min_length=12)


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=r"^q\d{2,3}$")
    question: str = Field(min_length=10)
    answerable: bool
    reference: str
    evidence: tuple[Evidence, ...] = ()
    split: Split | None = None

    @model_validator(mode="after")
    def _evidence_matches_answerability(self) -> Self:
        if self.answerable != bool(self.evidence):
            raise ValueError(f"{self.id}: answerable questions need evidence, others none")
        return self


class QuestionSet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int
    questions: list[Question] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_ids(self) -> Self:
        ids = [question.id for question in self.questions]
        if len(ids) != len(set(ids)):
            raise ValueError("question IDs must be unique")
        return self

    def split(self, name: Split) -> list[Question]:
        return [question for question in self.questions if question.split == name]


def load_questions(path: Path) -> QuestionSet:
    with path.open(encoding="utf-8") as handle:
        return QuestionSet.model_validate(yaml.safe_load(handle))


def normalize(text: str) -> str:
    """NFC and single spaces: quotes match regardless of line breaks and table layout."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def gold_chunks(question: Question, chunks: Sequence[Chunk]) -> set[str]:
    """IDs of the chunks that contain at least one of the question's gold quotes."""
    found: set[str] = set()
    for evidence in question.evidence:
        quote = normalize(evidence.quote)
        found.update(
            chunk.id
            for chunk in chunks
            if chunk.doc_id == evidence.doc and quote in normalize(chunk.text)
        )
    return found


def unresolved_evidence(questions: Sequence[Question], chunks: Sequence[Chunk]) -> list[str]:
    """``question id: quote`` for every gold quote that no chunk contains."""
    problems = []
    for question in questions:
        for evidence in question.evidence:
            quote = normalize(evidence.quote)
            if not any(
                chunk.doc_id == evidence.doc and quote in normalize(chunk.text) for chunk in chunks
            ):
                problems.append(f"{question.id}: {evidence.doc}: {evidence.quote}")
    return problems


def frozen_test_digest(questions: Sequence[Question]) -> str:
    """SHA-256 of the test questions (text, answerability, evidence); pins the frozen test set."""
    payload = [
        question.model_dump(mode="json", exclude={"reference"})
        for question in sorted(questions, key=lambda question: question.id)
        if question.split == "test"
    ]
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def assign_splits(
    questions: Sequence[Question], *, dev_fraction: float, seed: int
) -> list[Question]:
    """Stratified random dev/test assignment (by answerability), in the original order."""
    rng = random.Random(seed)
    split: dict[str, Split] = {}
    for answerable in (True, False):
        ids = sorted(question.id for question in questions if question.answerable is answerable)
        rng.shuffle(ids)
        cut = round(len(ids) * dev_fraction)
        split.update({qid: "dev" for qid in ids[:cut]})
        split.update({qid: "test" for qid in ids[cut:]})
    return [question.model_copy(update={"split": split[question.id]}) for question in questions]
