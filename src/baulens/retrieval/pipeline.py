"""Build the chunk index and produce BM25, dense and hybrid rankings, live or from records.

Dense rankings need an embedding model. ``live`` runs call Ollama (chunk vectors are cached
under ``artifacts/``) and can record the dense candidate list of every question in
``data/retrieval_replays/dense_rankings.jsonl``. ``replay`` runs read those records instead,
so the evaluation re-scores without Ollama. BM25 and the fusion are recomputed locally in
both modes. A record is used only for the same chunk set (index digest), embedding model and
query text including its instruction prefix.
"""

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from baulens.config import ChunkingConfig, EmbeddingModelConfig, RetrievalConfig, load_config
from baulens.data.download import MANIFEST_PATH, DatasetManifest, DocumentCorpusSpec
from baulens.paths import RAW_DATA_DIR, project_path
from baulens.retrieval.chunking import Chunk, chunk_corpus, index_digest
from baulens.retrieval.corpus import Document, load_corpus
from baulens.retrieval.embeddings import Embedder, EmbeddingCache
from baulens.retrieval.files import write_text_atomic
from baulens.retrieval.lexical import BM25Index
from baulens.retrieval.questions import Question
from baulens.retrieval.search import DenseIndex, Method, Ranking, method_rankings

RANKINGS_FILE = "dense_rankings.jsonl"


class RankingReplayMissError(LookupError):
    """No recorded dense ranking exists for this index, model and query."""


def corpus_spec(manifest_path: Path = MANIFEST_PATH) -> DocumentCorpusSpec:
    spec = load_config(manifest_path, DatasetManifest).root["documents"]
    if not isinstance(spec, DocumentCorpusSpec):
        raise TypeError("the `documents` dataset must be a document corpus")
    return spec


def load_documents(
    directory: Path | None = None, manifest_path: Path = MANIFEST_PATH
) -> list[Document]:
    """Cleaned corpus documents from ``directory`` (default ``data/raw/documents``)."""
    return load_corpus(corpus_spec(manifest_path), directory or RAW_DATA_DIR / "documents")


@dataclass(frozen=True)
class Index:
    chunking: ChunkingConfig
    chunks: tuple[Chunk, ...]
    digest: str
    bm25: BM25Index
    by_id: dict[str, Chunk] = field(repr=False)


def build_index(
    documents: Sequence[Document], chunking: ChunkingConfig, *, k1: float, b: float
) -> Index:
    chunks = chunk_corpus(documents, max_chars=chunking.max_chars, min_chars=chunking.min_chars)
    return Index(
        chunking=chunking,
        chunks=tuple(chunks),
        digest=index_digest(chunks),
        bm25=BM25Index.build(
            [chunk.id for chunk in chunks], [chunk.indexed_text for chunk in chunks], k1=k1, b=b
        ),
        by_id={chunk.id: chunk for chunk in chunks},
    )


def query_sha256(question: str, prefix: str) -> str:
    return hashlib.sha256(f"{prefix}\x00{question}".encode()).hexdigest()


class RankingRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    index_digest: str
    chunking: str
    embedding_model: str
    question_id: str
    query_sha256: str
    ranking: list[tuple[str, float]]


class RankingStore:
    """Recorded dense candidate lists, one JSON line per index, model, question and query.

    The query hash is part of the key, so an edited question never reuses the ranking of
    its old text.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self._records: dict[tuple[str, str, str, str], RankingRecord] = {}
        if path.exists():
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        record = RankingRecord.model_validate_json(line)
                        self._records[self._key(record)] = record

    @staticmethod
    def _key(record: RankingRecord) -> tuple[str, str, str, str]:
        return (
            record.index_digest,
            record.embedding_model,
            record.question_id,
            record.query_sha256,
        )

    def __len__(self) -> int:
        return len(self._records)

    def records(self) -> list[RankingRecord]:
        return list(self._records.values())

    def get(self, digest: str, model: str, question_id: str, query: str) -> Ranking | None:
        record = self._records.get((digest, model, question_id, query))
        if record is None:
            return None
        return [(chunk_id, score) for chunk_id, score in record.ranking]

    def add(self, record: RankingRecord) -> None:
        """Add a new ranking; a recorded one is never replaced."""
        self._records.setdefault(self._key(record), record)

    def text(self) -> str:
        ordered = sorted(
            self._records.values(),
            key=lambda r: (
                r.chunking,
                r.embedding_model,
                r.question_id,
                r.index_digest,
                r.query_sha256,
            ),
        )
        return "".join(r.model_dump_json() + "\n" for r in ordered)

    def save(self) -> None:
        write_text_atomic(self.path, self.text())


def bm25_candidates(index: Index, questions: Sequence[Question], limit: int) -> dict[str, Ranking]:
    return {question.id: index.bm25.search(question.question, limit) for question in questions}


@dataclass
class DenseSearch:
    """Dense candidate lists for one index and embedding model."""

    index: Index
    embedding: EmbeddingModelConfig
    store: RankingStore
    embedder: Embedder | None = None
    cache_dir: Path | None = None
    batch_size: int = 16
    progress: Callable[[str], None] | None = None
    _dense: DenseIndex | None = None
    _cache: EmbeddingCache | None = None

    def _dense_index(self) -> tuple[DenseIndex, EmbeddingCache]:
        if self.embedder is None or self.cache_dir is None:
            raise RankingReplayMissError("no embedding model in replay mode")
        if self._dense is None or self._cache is None:
            self._cache = EmbeddingCache(self.cache_dir, self.embedding.name)
            vectors = self._cache.embed(
                self.embedder,
                [chunk.indexed_text for chunk in self.index.chunks],
                prefix=self.embedding.document_prefix,
                batch_size=self.batch_size,
                progress=self.progress,
            )
            self._dense = DenseIndex([chunk.id for chunk in self.index.chunks], vectors)
        return self._dense, self._cache

    def search(self, question_id: str, text: str, limit: int, *, record: bool) -> Ranking:
        query = query_sha256(text, self.embedding.query_prefix)
        if self.embedder is None:
            ranking = self.store.get(self.index.digest, self.embedding.name, question_id, query)
            if ranking is None:
                raise RankingReplayMissError(
                    f"no recorded {self.embedding.name} ranking for {question_id} "
                    f"({self.index.chunking.label})"
                )
            return ranking[:limit]
        if record:
            # A recorded ranking is used as recorded, so replies recorded now are made against
            # exactly the ranking that replay will serve.
            stored = self.store.get(self.index.digest, self.embedding.name, question_id, query)
            if stored is not None:
                return stored[:limit]
        dense, _ = self._dense_index()
        vector = self.embedder.embed([self.embedding.query_prefix + text])  # not cached
        ranking = [(chunk_id, round(score, 6)) for chunk_id, score in dense.search(vector, limit)]
        if record:
            self.store.add(
                RankingRecord(
                    index_digest=self.index.digest,
                    chunking=f"{self.index.chunking.max_chars}/{self.index.chunking.min_chars}",
                    embedding_model=self.embedding.name,
                    question_id=question_id,
                    query_sha256=query,
                    ranking=ranking,
                )
            )
        return ranking


def rankings_for(
    index: Index,
    questions: Sequence[Question],
    dense: DenseSearch,
    config: RetrievalConfig,
    *,
    record: bool,
) -> dict[Method, dict[str, Ranking]]:
    """BM25, dense and hybrid rankings (``max_rank`` long) for every question."""
    bm25 = bm25_candidates(index, questions, config.candidates)
    vectors = {
        question.id: dense.search(question.id, question.question, config.candidates, record=record)
        for question in questions
    }
    return method_rankings(bm25, vectors, rrf_k=config.rrf_k, limit=config.candidates)


def rankings_path(config: RetrievalConfig) -> Path:
    return project_path(config.replay_dir) / RANKINGS_FILE


def embedding_cache_dir(config: RetrievalConfig) -> Path:
    return project_path(config.artifacts_dir) / "embeddings"
