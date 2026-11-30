import json
from pathlib import Path

import httpx
import numpy as np
import pytest
from retrieval_helpers import FIXTURES, fixture_documents, smoke_config

from baulens.config import RetrievalConfig, load_config
from baulens.report.clients import FakeClient, LLMError
from baulens.report.prompting import ChatMessage
from baulens.report.replay import RecordingClient, ReplayClient
from baulens.retrieval.answer_eval import (
    Review,
    ReviewFile,
    answer_sha256,
    answers_table,
    review_table,
    run_answers,
    save_replays,
    score_answers,
    violations_table,
)
from baulens.retrieval.embeddings import EmbeddingCache, HashEmbedder, OllamaEmbedder
from baulens.retrieval.evaluate import (
    difference_table,
    evaluate_retrieval,
    replace_block,
    retrieval_table,
    save_recall_figure,
)
from baulens.retrieval.metrics import bootstrap, hits, paired_difference, reciprocal_ranks, wilson
from baulens.retrieval.pipeline import (
    DenseSearch,
    RankingReplayMissError,
    RankingStore,
    build_index,
    corpus_spec,
)
from baulens.retrieval.questions import (
    assign_splits,
    frozen_test_digest,
    gold_chunks,
    load_questions,
    unresolved_evidence,
)
from baulens.retrieval.search import DenseIndex, reciprocal_rank_fusion


def test_reciprocal_rank_fusion_rewards_agreement() -> None:
    fused = reciprocal_rank_fusion(
        [[("a", 9.0), ("b", 1.0)], [("b", 0.9), ("c", 0.8)]], k=60, limit=3
    )
    assert [chunk_id for chunk_id, _ in fused] == ["b", "a", "c"]


def test_dense_index_ranks_by_cosine() -> None:
    index = DenseIndex(["x", "y"], np.array([[1.0, 0.0], [0.6, 0.8]], dtype=np.float32))
    assert [i for i, _ in index.search(np.array([0.0, 2.0], dtype=np.float32), 2)] == ["y", "x"]
    with pytest.raises(ValueError, match="differ"):
        DenseIndex(["x"], np.zeros((2, 2), dtype=np.float32))


def test_metrics_and_intervals() -> None:
    ranks = [1, 2, None, 4]
    assert hits(ranks, 2).tolist() == [1, 1, 0, 0]
    assert reciprocal_ranks(ranks).tolist() == [1.0, 0.5, 0.0, 0.25]
    estimate = bootstrap(np.array([1.0, 0.0, 1.0, 1.0]), resamples=500, seed=1)
    assert estimate.low <= estimate.value == 0.75 <= estimate.high
    same = paired_difference(np.ones(4), np.ones(4), resamples=200, seed=1)
    assert (same.value, same.low, same.high) == (0.0, 0.0, 0.0)
    rate = wilson(0, 7)
    assert rate.value == 0 and 0.3 < rate.high < 0.4  # zero of seven still allows ~35 %
    assert np.isnan(wilson(0, 0).value)


def test_ollama_embedder_posts_a_batch_and_validates_the_reply() -> None:
    seen: list[dict[str, object]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        seen.append(payload)
        if payload["input"] == ["kaputt"]:
            return httpx.Response(200, content=b'{"embeddings": [[NaN]]}')
        if payload["input"] == ["fehlt"]:
            return httpx.Response(404, text="model not found")
        return httpx.Response(200, json={"embeddings": [[1.0, 0.0]] * len(payload["input"])})

    embedder = OllamaEmbedder(
        "http://ollama.test", "bge-m3", transport=httpx.MockTransport(respond)
    )
    assert embedder.embed(["a", "b"]).shape == (2, 2)
    assert seen[0]["model"] == "bge-m3" and seen[0]["truncate"] is True
    with pytest.raises(LLMError, match="finite"):
        embedder.embed(["kaputt"])
    with pytest.raises(LLMError, match="404"):
        embedder.embed(["fehlt"])
    embedder.close()


def test_embedding_cache_computes_each_text_once(tmp_path: Path) -> None:
    embedder = HashEmbedder()
    cache = EmbeddingCache(tmp_path, "hash")
    first = cache.embed(embedder, ["Beton", "Zement"], batch_size=1)
    assert embedder.calls == 2 and (tmp_path / "hash.npz").exists()
    again = EmbeddingCache(tmp_path, "hash").embed(embedder, ["Zement", "Beton"])
    assert embedder.calls == 2
    np.testing.assert_allclose(again[::-1], first)


def test_question_files_validate_and_resolve(tmp_path: Path) -> None:
    documents = fixture_documents(tmp_path)
    index = build_index(documents, smoke_config(tmp_path).chunking, k1=1.5, b=0.75)
    questions = load_questions(FIXTURES / "questions.yaml").questions
    assert unresolved_evidence(questions, list(index.chunks)) == []
    assert gold_chunks(questions[0], list(index.chunks)) == {"estrichbeton#3"}
    split = assign_splits(questions, dev_fraction=0.5, seed=1)
    assert [q.split for q in split] == [
        q.split for q in assign_splits(questions, dev_fraction=0.5, seed=1)
    ]
    assert sum(q.split == "dev" and not q.answerable for q in split) == 1  # stratified


def test_the_frozen_test_questions_are_unchanged() -> None:
    config = load_config(Path("configs/retrieval.yaml"), RetrievalConfig)
    questions = load_questions(Path(config.questions_path)).questions
    assert frozen_test_digest(questions) == config.test_sha256
    assert len(questions) == 60
    assert {q.split for q in questions} == {"dev", "test"}
    assert sum(not q.answerable for q in questions) == 10
    assert {e.doc for q in questions for e in q.evidence} <= set(corpus_spec().documents)


def test_retrieval_config_rejects_unknown_choices(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="embedding_model"):
        smoke_config(tmp_path).model_validate(
            smoke_config(tmp_path).model_dump() | {"embedding_model": "unknown"}
        )


def _evaluate(tmp_path: Path, config: RetrievalConfig, store: RankingStore, live: bool):  # type: ignore[no-untyped-def]
    return evaluate_retrieval(
        config,
        fixture_documents(tmp_path),
        load_questions(FIXTURES / "questions.yaml").questions,
        splits=("dev", "test"),
        embedder_factory=(lambda name: HashEmbedder(model=name)) if live else None,
        store=store,
        record=live,
    )


@pytest.mark.smoke
def test_retrieval_and_answers_end_to_end_then_offline(tmp_path: Path) -> None:
    config = smoke_config(tmp_path)
    store = RankingStore(tmp_path / "replays" / "dense_rankings.jsonl")
    live = _evaluate(tmp_path, config, store, live=True)
    store.save()
    # Dev scores the whole grid; test only the frozen chunking.
    assert {(s.split, s.chunking) for s in live.scores} == {
        ("dev", "200 chars"),
        ("dev", "400 chars"),
        ("test", "200 chars"),
    }
    test_bm25 = next(s for s in live.scores if s.split == "test" and s.method == "bm25")
    assert test_bm25.questions == 3 and test_bm25.recall[3].value == 1.0
    assert "| test | 200 chars | BM25 | 3 |" in retrieval_table(live.scores, config.ks)
    assert "hybrid (hash) \u2212 BM25" in difference_table(live.differences, split="test")

    replayed = _evaluate(tmp_path, config, RankingStore(store.path), live=False)
    assert [s.model_dump() for s in replayed.scores] == [s.model_dump() for s in live.scores]
    with pytest.raises(RankingReplayMissError):
        _evaluate(tmp_path, config, RankingStore(tmp_path / "missing.jsonl"), live=False)

    questions = load_questions(FIXTURES / "questions.yaml").questions
    rankings = {**live.contexts["dev"], **live.contexts["test"]}

    def script(messages: list[ChatMessage]) -> str:
        prompt = messages[1].content
        if "Wasserzementwert" in prompt.split("Auszüge:")[0] and "[estrichbeton#2]" in prompt:
            return json.dumps(
                {
                    "beantwortbar": True,
                    "antwort": "Er liegt bei 0,45.",
                    "quellen": ["estrichbeton#2"],
                }
            )
        if "Ziegelsplitt" in prompt.split("Auszüge:")[0]:
            return json.dumps(
                {
                    "beantwortbar": True,
                    "antwort": "Höchstens 30 Prozent.",
                    "quellen": ["ziegelsplitt#2"],
                }
            )
        return json.dumps({"beantwortbar": False, "antwort": "", "quellen": []})

    recorder = RecordingClient(FakeClient(script))
    results = run_answers(config, questions, rankings, live.index.by_id, recorder)
    path = save_replays(tmp_path / "answers", recorder)
    assert path.name == "fake.jsonl"
    status = {r.question_id: r.status for r in results}
    assert (
        status["q02"] == "answered" and status["q04"] == "rejected" and status["q05"] == "refused"
    )

    offline = run_answers(
        config,
        questions,
        rankings,
        live.index.by_id,
        ReplayClient.from_directory(tmp_path / "answers", "fake"),
    )
    assert [r.status for r in offline] == [r.status for r in results]
    answered = next(r for r in results if r.question_id == "q02")
    reviews = ReviewFile(
        reviewer="test",
        method="test",
        reviews=[
            Review(
                question_id="q02",
                model="fake",
                answer_sha256=answer_sha256(answered.delivered),
                verdict="correct",
            )
        ],
    )
    metrics = score_answers(
        offline, questions, list(live.index.chunks), split="test", reviews=reviews
    )
    assert (metrics.answerable, metrics.unanswerable) == (3, 1)
    assert metrics.answered.value == pytest.approx(1 / 3)
    assert metrics.answered_citing_gold.value == pytest.approx(1 / 3)
    assert metrics.rejected_answerable == 1 and metrics.abstained.value == 1.0
    assert metrics.violations == {"unsupported_number": 1}
    assert metrics.reviewed == {"correct": 1, "partial": 0, "incorrect": 0}
    assert "| fake | test | " in answers_table([metrics])
    assert "unsupported_number" in violations_table([metrics])
    assert "| fake | test | 1 | 1 | 1 | 0 | 0 |" in review_table([metrics])

    figure = save_recall_figure(
        live.scores,
        tmp_path / "fig" / "recall.png",
        split="test",
        chunking=config.chunking,
        subtitle="smoke",
    )
    assert figure.stat().st_size > 0
    doc = tmp_path / "doc.md"
    doc.write_text("a\n<!-- answers:begin -->\nold\n<!-- answers:end -->\nb\n", encoding="utf-8")
    assert replace_block(doc, "answers", "new")
    assert (
        doc.read_text(encoding="utf-8")
        == "a\n<!-- answers:begin -->\nnew\n<!-- answers:end -->\nb\n"
    )
    assert not replace_block(doc, "missing", "x")


def test_dense_search_without_a_model_needs_a_record(tmp_path: Path) -> None:
    config = smoke_config(tmp_path)
    index = build_index(fixture_documents(tmp_path), config.chunking, k1=1.5, b=0.75)
    search = DenseSearch(
        index=index, embedding=config.embedding(), store=RankingStore(tmp_path / "x.jsonl")
    )
    with pytest.raises(RankingReplayMissError, match="q01"):
        search.search("q01", "Frage?", 5, record=False)


def test_committed_recordings_cover_every_question_and_model() -> None:
    from baulens.report.replay import load_records, replay_path
    from baulens.retrieval.answer_eval import load_reviews
    from baulens.retrieval.answering import load_prompt

    config = load_config(Path("configs/retrieval.yaml"), RetrievalConfig)
    ids = {q.id for q in load_questions(Path(config.questions_path)).questions}
    frozen = load_prompt(config.prompt_template).prompt_version
    for model in config.answer_models:
        records = load_records(replay_path(config.replay_dir / "answers", model))
        assert {r.case_id for r in records if r.prompt_version == frozen} == ids, model
    store = RankingStore(config.replay_dir / "dense_rankings.jsonl")
    for embedding in config.embedding_models:
        chunking = f"{config.chunking.max_chars}/{config.chunking.min_chars}"
        recorded = {
            r.question_id
            for r in store.records()
            if r.embedding_model == embedding.name and r.chunking == chunking
        }
        assert recorded == ids, embedding.name
    reviews = load_reviews(config.review_path)
    assert reviews is not None and len(reviews.reviews) > 0
    assert {r.model for r in reviews.reviews} <= set(config.answer_models)
