"""Regression tests for the round-1 review findings of the retrieval module (M8)."""

import io
import json
from collections.abc import Sequence
from pathlib import Path

import pytest
import yaml
from retrieval_helpers import FIXTURES, fixture_documents, smoke_config
from typer.testing import CliRunner

from baulens.cli import app
from baulens.data.download import DatasetError
from baulens.report.clients import FakeClient
from baulens.report.prompting import ChatMessage
from baulens.report.replay import RecordingClient, ReplayClient, load_records, write_records
from baulens.retrieval.answer_eval import (
    ReplayIncompleteError,
    recheck,
    run_answers,
    save_replays,
    score_answers,
)
from baulens.retrieval.embeddings import HashEmbedder
from baulens.retrieval.evaluate import evaluate_retrieval
from baulens.retrieval.pipeline import RankingStore, build_index, load_documents
from baulens.retrieval.questions import Evidence, Question, frozen_test_digest, load_questions
from baulens.retrieval_cli import _console

runner = CliRunner()


def _script(messages: Sequence[ChatMessage]) -> str:
    question = messages[1].content.split("Auszüge:")[0]
    if "Wasserzementwert" in question:
        return json.dumps(
            {
                "beantwortbar": True,
                "antwort": "Er liegt bei 0,45 [1].",
                "quellen": ["estrichbeton#2"],
            }
        )
    return json.dumps({"beantwortbar": False, "antwort": "", "quellen": []})


def _recorded(tmp_path: Path):  # type: ignore[no-untyped-def]
    """Fixture retrieval run with recorded dense rankings and fake-model answers."""
    config = smoke_config(tmp_path)
    store = RankingStore(tmp_path / "replays" / "dense_rankings.jsonl")
    questions = load_questions(FIXTURES / "questions.yaml").questions
    run = evaluate_retrieval(
        config,
        fixture_documents(tmp_path),
        questions,
        splits=("dev", "test"),
        embedder_factory=lambda name: HashEmbedder(model=name),
        store=store,
        record=True,
    )
    store.save()
    rankings = {**run.contexts["dev"], **run.contexts["test"]}
    recorder = RecordingClient(FakeClient(_script))
    run_answers(config, questions, rankings, run.index.by_id, recorder)
    save_replays(tmp_path / "replays" / "answers", recorder)
    return config, questions, rankings, run.index


def _drop_record(tmp_path: Path, question_id: str) -> None:
    path = tmp_path / "replays" / "answers" / "fake.jsonl"
    write_records(path, [r for r in load_records(path) if r.case_id != question_id])


# Finding 2: a missing replay is an error, never an abstention.
def test_a_replay_miss_is_never_scored(tmp_path: Path) -> None:
    config, questions, rankings, index = _recorded(tmp_path)
    _drop_record(tmp_path, "q05")  # an unanswerable test question
    replay = ReplayClient.from_directory(tmp_path / "replays" / "answers", "fake")
    results = run_answers(config, questions, rankings, index.by_id, replay)
    with pytest.raises(ReplayIncompleteError, match="fake q05") as error:
        score_answers(results, questions, list(index.chunks), split="test", reviews=None)
    assert error.value.missing == [("fake", "q05")]
    with pytest.raises(ReplayIncompleteError):
        recheck(results, questions, index.by_id, split="test", version=2)
    # The other split has no miss and is still scored.
    assert score_answers(results, questions, list(index.chunks), split="dev", reviews=None)


def test_the_answer_command_fails_on_a_replay_miss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, _, _, _ = _recorded(tmp_path)
    _drop_record(tmp_path, "q05")
    documents = fixture_documents(tmp_path)
    monkeypatch.setattr("baulens.retrieval.pipeline.load_documents", lambda: documents)
    path = tmp_path / "retrieval.yaml"
    data = config.model_dump(mode="json")
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    result = runner.invoke(app, ["retrieval", "answer", "--config", str(path), "--no-docs"])
    assert result.exit_code == 1, result.output
    assert "fake q05" in result.stderr
    assert "Nothing was scored" in result.stderr


# Finding 3 and the post-hoc re-check: footnote markers no longer reject the recorded reply.
def test_recheck_uses_the_recorded_final_replies(tmp_path: Path) -> None:
    config, questions, rankings, index = _recorded(tmp_path)
    replay = ReplayClient.from_directory(tmp_path / "replays" / "answers", "fake")
    results = run_answers(config, questions, rankings, index.by_id, replay)
    status = {r.question_id: r.status for r in results}
    assert status["q02"] == "rejected"  # v1 reads "[1]" as an unsupported number
    row = recheck(results, questions, index.by_id, split="test", version=2)
    assert row.newly_passing == ["q02"] and row.newly_rejected == []


# Finding 4: a dev run does not depend on the gold passages of test questions.
def test_a_dev_run_ignores_unresolvable_test_quotes(tmp_path: Path) -> None:
    config = smoke_config(tmp_path)
    documents = fixture_documents(tmp_path)
    chunks = build_index(documents, config.chunking, k1=1.5, b=0.75).chunks
    first, second = [c for c in chunks if c.doc_id == "estrichbeton"][:2]
    across = " ".join(first.text.split()[-3:] + second.text.split()[:3])  # spans two chunks
    questions = [
        *load_questions(FIXTURES / "questions.yaml").questions,
        Question(
            id="q99",
            question="Eine Frage, deren Beleg über zwei Abschnitte reicht?",
            answerable=True,
            reference="-",
            evidence=(Evidence(doc="estrichbeton", quote=across),),
            split="test",
        ),
    ]
    store = RankingStore(tmp_path / "rankings.jsonl")

    def run(splits: tuple[str, ...]):  # type: ignore[no-untyped-def]
        return evaluate_retrieval(
            config,
            documents,
            questions,
            splits=splits,  # type: ignore[arg-type]
            embedder_factory=lambda name: HashEmbedder(model=name),
            store=store,
            record=False,
        )

    assert run(("dev",)).scores
    with pytest.raises(ValueError, match="q99"):
        run(("dev", "test"))


# Finding 6: recall@k does not depend on the MRR cutoff.
def test_recall_is_independent_of_max_rank(tmp_path: Path) -> None:
    documents = fixture_documents(tmp_path)
    questions = load_questions(FIXTURES / "questions.yaml").questions

    def scores(max_rank: int):  # type: ignore[no-untyped-def]
        config = smoke_config(tmp_path, max_rank=max_rank)
        run = evaluate_retrieval(
            config,
            documents,
            questions,
            splits=("dev", "test"),
            embedder_factory=lambda name: HashEmbedder(model=name),
            store=RankingStore(tmp_path / f"r{max_rank}.jsonl"),
            record=False,
        )
        return run.scores

    wide, narrow = scores(10), scores(1)
    for a, b in zip(wide, narrow, strict=True):
        assert a.recall == b.recall
        assert a.ranks == b.ranks
        assert b.mrr.value <= a.mrr.value


# Finding 5: files are verified when they are loaded, not only when downloaded.
def test_a_changed_document_is_refused_on_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture_documents(tmp_path)  # writes the files and the manifest into tmp_path
    (tmp_path / "documents" / "lehmputz.wiki").write_text("verändert", encoding="utf-8")
    with pytest.raises(DatasetError, match=r"lehmputz\.wiki"):
        load_documents(tmp_path / "documents", tmp_path / "datasets.yaml")

    def tampered() -> None:
        raise DatasetError("SHA-256 mismatch for lehmputz.wiki (revision 1002)")

    monkeypatch.setattr("baulens.retrieval.pipeline.load_documents", tampered)
    result = runner.invoke(app, ["retrieval", "check"])
    assert result.exit_code == 1
    assert "SHA-256 mismatch for lehmputz.wiki" in result.stderr


# Finding 7: console output cannot crash on a CP1252 terminal.
def test_console_output_survives_a_cp1252_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    buffer = io.BytesIO()
    stream = io.TextIOWrapper(buffer, encoding="cp1252")
    monkeypatch.setattr("sys.stdout", stream)
    console = _console()
    console.print("| Paired difference | Δ recall@5 | hybrid \u2212 BM25 |", markup=False)
    stream.flush()
    assert b"? recall@5" in buffer.getvalue()


# Finding 8: the reference answers are part of the frozen test digest.
def test_the_test_digest_covers_the_reference_answers() -> None:
    questions = load_questions(Path("data/retrieval/questions.yaml")).questions
    test_question = next(q for q in questions if q.split == "test")
    changed = [
        q.model_copy(update={"reference": q.reference + " (geändert)"}) if q is test_question else q
        for q in questions
    ]
    assert frozen_test_digest(changed) != frozen_test_digest(questions)
