"""Answer every question from its retrieved chunks, score the outcomes, record replies.

Live runs wrap the Ollama client in :class:`baulens.report.replay.RecordingClient`; the
records go to ``data/retrieval_replays/answers_<model>.jsonl`` keyed by model, question,
retrieved chunks, prompt version, messages and schema (the report module's replay key).
``replay`` runs re-score those replies offline. Scores are computed per split; the hand
review in ``data/retrieval/review.yaml`` is matched to delivered answers by model, question
and answer text, so a review never silently applies to a changed answer.
"""

import hashlib
import statistics
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from baulens.config import RetrievalConfig
from baulens.report.clients import LLMClient
from baulens.report.replay import (
    RecordingClient,
    ReplayRecord,
    load_records,
    replay_path,
)
from baulens.retrieval.answering import AnswerResult, answer_question, load_prompt
from baulens.retrieval.checker import CheckerVersion, check_answer
from baulens.retrieval.chunking import Chunk
from baulens.retrieval.files import write_text_atomic
from baulens.retrieval.metrics import Estimate, wilson
from baulens.retrieval.questions import Question, gold_chunks
from baulens.retrieval.search import Ranking

Verdict = Literal["correct", "partial", "incorrect"]
VERDICTS: tuple[Verdict, ...] = ("correct", "partial", "incorrect")


def answer_replay_dir(config: RetrievalConfig) -> Path:
    from baulens.paths import project_path

    return project_path(config.replay_dir) / "answers"


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    question_id: str
    model: str
    answer_sha256: str
    verdict: Verdict
    note: str = ""


class ReviewFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reviewer: str
    method: str
    reviews: list[Review] = Field(default_factory=list)


def answer_sha256(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).encode("utf-8")).hexdigest()


def load_reviews(path: Path | None) -> ReviewFile | None:
    if path is None or not path.exists():
        return None
    with path.open(encoding="utf-8") as handle:
        return ReviewFile.model_validate(yaml.safe_load(handle))


def contexts_for(ranking: Ranking, chunks: Mapping[str, Chunk], top_k: int) -> list[Chunk]:
    return [chunks[chunk_id] for chunk_id, _ in ranking[:top_k]]


def run_answers(
    config: RetrievalConfig,
    questions: Sequence[Question],
    rankings: Mapping[str, Ranking],
    chunks: Mapping[str, Chunk],
    client: LLMClient,
    *,
    progress: Callable[[str], None] | None = None,
) -> list[AnswerResult]:
    prompt = load_prompt(config.prompt_template)
    results = []
    for number, question in enumerate(questions, start=1):
        contexts = contexts_for(rankings[question.id], chunks, config.answer_top_k)
        result = answer_question(question.id, question.question, contexts, client, config, prompt)
        results.append(result)
        if progress is not None:
            progress(
                f"{client.model} {number}/{len(questions)} {question.id}: {result.status} "
                f"({result.calls} calls, {result.latency_s:.0f} s)"
            )
    return results


class ReplayIncompleteError(LookupError):
    """Some (model, question) pairs have no complete recorded path; nothing may be scored."""

    def __init__(self, missing: Sequence[tuple[str, str]]) -> None:
        self.missing = list(missing)
        pairs = ", ".join(f"{model} {question}" for model, question in self.missing)
        super().__init__(f"no complete recorded reply for: {pairs}")


def replay_misses(results: Sequence[AnswerResult]) -> list[tuple[str, str]]:
    return [(r.model, r.question_id) for r in results if r.status == "replay_miss"]


MANIFEST = "manifest.yaml"


class ReplayManifest(BaseModel):
    """Which checker and prompt produced the recorded answer replies."""

    model_config = ConfigDict(extra="forbid")

    checker_version: int
    prompt_versions: list[str]


def load_manifest(directory: Path) -> ReplayManifest | None:
    path = directory / MANIFEST
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as handle:
        return ReplayManifest.model_validate(yaml.safe_load(handle))


def check_manifest(
    directory: Path, checker_version: int, prompt_version: str, *, live: bool
) -> str | None:
    """Why a run with this checker and prompt may not use the recordings, or ``None``.

    Replay needs recordings of the same checker and prompt; a live run may add a new prompt
    but never mix checker versions, whose correction paths differ.
    """
    manifest = load_manifest(directory)
    if manifest is None:
        return None if live else f"no recording manifest in {directory}"
    if manifest.checker_version != checker_version:
        return (
            f"the recorded replies were produced with checker v{manifest.checker_version}, the "
            f"config asks for v{checker_version}; other checker versions are reported only as "
            "a re-check of the recorded replies"
        )
    if not live and prompt_version not in manifest.prompt_versions:
        return f"no recorded replies for prompt {prompt_version}"
    return None


class ReplayConflictError(ValueError):
    """A live run would change replies that are already recorded."""


def recorded_keys(directory: Path, model: str) -> set[str]:
    path = replay_path(directory, model)
    return {record.key for record in load_records(path)} if path.exists() else set()


def update_manifest(directory: Path, checker_version: int, prompt_version: str) -> None:
    """Record a live run; refuses to mix replies produced by different checkers."""
    write_text_atomic(
        directory / MANIFEST, manifest_text(directory, checker_version, prompt_version)
    )


def manifest_text(directory: Path, checker_version: int, prompt_version: str) -> str:
    """The manifest after a live run with this checker and prompt; nothing is written."""
    manifest = load_manifest(directory)
    if manifest is not None and manifest.checker_version != checker_version:
        raise ValueError(
            f"the recorded replies were produced with checker v{manifest.checker_version}; "
            f"recording with v{checker_version} would mix correction paths"
        )
    prompts = sorted({*(manifest.prompt_versions if manifest else []), prompt_version})
    text = yaml.safe_dump(
        {"checker_version": checker_version, "prompt_versions": prompts}, sort_keys=False
    )
    return "# Written by `baulens retrieval answer --source live`.\n" + text


def merged_replays(directory: Path, client: RecordingClient) -> tuple[Path, str]:
    """The model's replay file with the new records added, as text; nothing is written.

    Raises :class:`ReplayConflictError` if a new record has the key of a recorded one:
    recorded replies are never replaced.
    """
    path = replay_path(directory, client.model)
    existing = {record.key: record for record in load_records(path)} if path.exists() else {}
    clashes = sorted({r.case_id for r in client.records if r.key in existing})
    if clashes:
        raise ReplayConflictError(
            f"{client.model}: replies for {', '.join(clashes)} are already recorded"
        )
    records: list[ReplayRecord] = [*existing.values(), *client.records]
    ordered = sorted(records, key=lambda record: (record.case_id, record.call))
    return path, "".join(record.model_dump_json() + "\n" for record in ordered)


def save_replays(directory: Path, client: RecordingClient) -> Path:
    """Add new records to the model's replay file atomically; recorded replies are kept."""
    path, text = merged_replays(directory, client)
    write_text_atomic(path, text)
    return path


class AnswerMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str
    split: str
    answerable: int
    unanswerable: int
    gold_in_context: Estimate
    answered: Estimate
    """Answerable questions with a delivered (checked) answer."""
    answered_citing_gold: Estimate
    """Answerable questions with a delivered answer that cites a gold chunk."""
    refused_answerable: int
    rejected_answerable: int
    failed_answerable: int
    """Invalid replies, errors and replay misses on answerable questions."""
    abstained: Estimate
    """Unanswerable questions without a delivered answer (refused, rejected or failed)."""
    answered_unanswerable: int
    answering_drafts: int
    first_draft_pass: Estimate
    """Answering drafts (the model did not refuse) that passed the check on the first try."""
    violations: dict[str, int]
    """Violations in first answering drafts, by kind."""
    calls_per_question: float
    latency_median_s: float | None
    latency_p95_s: float | None
    reviewed: dict[str, int]
    """Hand-review verdicts of delivered answers that have a matching review."""
    delivered: int


def _percentile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))]


def score_answers(
    results: Sequence[AnswerResult],
    questions: Sequence[Question],
    chunks: Sequence[Chunk],
    *,
    split: str,
    reviews: ReviewFile | None,
) -> AnswerMetrics:
    by_id = {question.id: question for question in questions}
    rows = [result for result in results if by_id[result.question_id].split == split]
    missing = replay_misses(rows)
    if missing:
        raise ReplayIncompleteError(missing)
    answerable = [r for r in rows if by_id[r.question_id].answerable]
    unanswerable = [r for r in rows if not by_id[r.question_id].answerable]
    golds = {qid: gold_chunks(by_id[qid], chunks) for qid in (r.question_id for r in answerable)}
    in_context = sum(bool(golds[r.question_id] & set(r.retrieved)) for r in answerable)
    delivered = [r for r in answerable if r.status == "answered"]
    citing = sum(bool(golds[r.question_id] & set(r.citations)) for r in delivered)
    drafts = [r.first_check for r in rows if r.first_check is not None]
    violations: Counter[str] = Counter()
    for check in drafts:
        violations.update(v.kind for v in check.violations)
    latencies = [r.latency_s for r in rows if r.calls]
    verdicts: Counter[str] = Counter()
    lookup = {
        (review.question_id, review.model, review.answer_sha256): review.verdict
        for review in (reviews.reviews if reviews else [])
    }
    all_delivered = [r for r in rows if r.status == "answered"]
    for result in all_delivered:
        verdict = lookup.get((result.question_id, result.model, answer_sha256(result.delivered)))
        if verdict is not None:
            verdicts[verdict] += 1
    failed = ("invalid", "error", "replay_miss")
    return AnswerMetrics(
        model=rows[0].model if rows else "",
        split=split,
        answerable=len(answerable),
        unanswerable=len(unanswerable),
        gold_in_context=wilson(in_context, len(answerable)),
        answered=wilson(len(delivered), len(answerable)),
        answered_citing_gold=wilson(citing, len(answerable)),
        refused_answerable=sum(r.status == "refused" for r in answerable),
        rejected_answerable=sum(r.status == "rejected" for r in answerable),
        failed_answerable=sum(r.status in failed for r in answerable),
        abstained=wilson(sum(r.status != "answered" for r in unanswerable), len(unanswerable)),
        answered_unanswerable=sum(r.status == "answered" for r in unanswerable),
        answering_drafts=len(drafts),
        first_draft_pass=wilson(sum(check.passed for check in drafts), len(drafts)),
        violations=dict(sorted(violations.items())),
        calls_per_question=(sum(r.calls for r in rows) / len(rows)) if rows else 0.0,
        latency_median_s=statistics.median(latencies) if latencies else None,
        latency_p95_s=_percentile(latencies, 0.95),
        reviewed={verdict: verdicts.get(verdict, 0) for verdict in VERDICTS},
        delivered=len(all_delivered),
    )


def _count(estimate: Estimate, total: int) -> str:
    if total == 0:
        return "-"
    return f"{round(estimate.value * total)}/{total} ({estimate.format(percent=True)})"


def answers_table(rows: Sequence[AnswerMetrics]) -> str:
    header = (
        "| Model | Split | Gold chunk in context | Answered (answerable) | Answered and cites "
        "gold | Refused / rejected / failed (answerable) | Abstained (unanswerable) | First "
        "draft passes check | Calls per question | Latency median / p95 (s) |\n"
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    lines = []
    for row in rows:
        latency = (
            f"{row.latency_median_s:.0f} / {row.latency_p95_s:.0f}"
            if row.latency_median_s is not None and row.latency_p95_s is not None
            else "-"
        )
        lines.append(
            f"| {row.model} | {row.split} | {_count(row.gold_in_context, row.answerable)} | "
            f"{_count(row.answered, row.answerable)} | "
            f"{_count(row.answered_citing_gold, row.answerable)} | "
            f"{row.refused_answerable} / {row.rejected_answerable} / {row.failed_answerable} | "
            f"{_count(row.abstained, row.unanswerable)} | "
            f"{_count(row.first_draft_pass, row.answering_drafts)} | "
            f"{row.calls_per_question:.2f} | "
            f"{latency} |"
        )
    return "\n".join([header, *lines])


def violations_table(rows: Sequence[AnswerMetrics]) -> str:
    kinds = sorted({kind for row in rows for kind in row.violations})
    if not kinds:
        return "No violations in first drafts."
    header = (
        "| Model | Split | "
        + " | ".join(kinds)
        + " |\n| --- | --- | "
        + " | ".join("---:" for _ in kinds)
        + " |"
    )
    lines = [
        f"| {row.model} | {row.split} | "
        + " | ".join(str(row.violations.get(kind, 0)) for kind in kinds)
        + " |"
        for row in rows
    ]
    return "\n".join([header, *lines])


def review_table(rows: Sequence[AnswerMetrics]) -> str:
    reviewed = [row for row in rows if sum(row.reviewed.values())]
    if not reviewed:
        return "No delivered answer has a matching review yet."
    header = (
        "| Model | Split | Delivered answers | Reviewed | Correct | Partly correct | Incorrect |\n"
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |"
    )
    lines = [
        f"| {row.model} | {row.split} | {row.delivered} | {sum(row.reviewed.values())} | "
        f"{row.reviewed['correct']} | {row.reviewed['partial']} | {row.reviewed['incorrect']} |"
        for row in reviewed
    ]
    return "\n".join([header, *lines])


class RecheckRow(BaseModel):
    """Post-hoc re-check of the recorded final replies with another checker version."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str
    split: str
    checker_version: int
    delivered: int
    newly_rejected: list[str]
    """Delivered answers whose text fails the re-check."""
    newly_passing: list[str]
    """Answers rejected at recording time whose last draft passes the re-check."""
    delivered_unanswerable_after: int


def recheck(
    results: Sequence[AnswerResult],
    questions: Sequence[Question],
    chunks: Mapping[str, Chunk],
    *,
    split: str,
    version: CheckerVersion,
) -> RecheckRow:
    """Apply checker ``version`` to the final recorded reply of each question.

    No model is called: a stricter checker would have asked for corrections that were never
    recorded, so this only says which recorded final texts the other checker accepts.
    """
    by_id = {question.id: question for question in questions}
    rows = [r for r in results if by_id[r.question_id].split == split]
    missing = replay_misses(rows)
    if missing:
        raise ReplayIncompleteError(missing)
    rejected, passing, unanswerable = [], [], 0
    for result in rows:
        draft = next(
            (a.draft for a in reversed(result.attempts) if a.draft and a.draft.beantwortbar),
            None,
        )
        if draft is None or result.status not in ("answered", "rejected"):
            continue
        retrieved = {chunk_id: chunks[chunk_id] for chunk_id in result.retrieved}
        ok = check_answer(draft.antwort, draft.quellen, retrieved, version=version).passed
        if result.status == "answered" and not ok:
            rejected.append(result.question_id)
        if result.status == "rejected" and ok:
            passing.append(result.question_id)
        delivered_after = (result.status == "answered" and ok) or (
            result.status == "rejected" and ok
        )
        if delivered_after and not by_id[result.question_id].answerable:
            unanswerable += 1
    return RecheckRow(
        model=rows[0].model if rows else "",
        split=split,
        checker_version=version,
        delivered=sum(r.status == "answered" for r in rows),
        newly_rejected=rejected,
        newly_passing=passing,
        delivered_unanswerable_after=unanswerable,
    )


def recheck_table(rows: Sequence[RecheckRow]) -> str:
    header = (
        "| Model | Split | Delivered (v1, recorded) | Delivered texts that fail v2 | v1 rejections "
        "whose last draft passes v2 | Answers to unanswerable questions passing v2 |\n"
        "| --- | --- | ---: | --- | --- | ---: |"
    )
    lines = [
        f"| {row.model} | {row.split} | {row.delivered} | "
        f"{len(row.newly_rejected)} ({', '.join(row.newly_rejected) or '-'}) | "
        f"{len(row.newly_passing)} ({', '.join(row.newly_passing) or '-'}) | "
        f"{row.delivered_unanswerable_after} |"
        for row in rows
    ]
    return "\n".join([header, *lines])
