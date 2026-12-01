"""Dense and hybrid rankings over chunks.

Hybrid retrieval fuses the BM25 and dense rankings with reciprocal rank fusion (RRF,
Cormack, Clarke and Büttcher, 2009): ``score = sum(1 / (k + rank))`` over both lists, with
the customary ``k = 60``. RRF uses only ranks, so it needs no score calibration and has no
weight to tune.
"""

from collections.abc import Mapping, Sequence
from typing import Literal

import numpy as np

from baulens.retrieval.embeddings import Matrix, normalize_rows

Method = Literal["bm25", "dense", "hybrid"]
METHODS: tuple[Method, ...] = ("bm25", "dense", "hybrid")
Ranking = list[tuple[str, float]]


class DenseIndex:
    """Cosine similarity between normalised query and chunk vectors."""

    def __init__(self, ids: Sequence[str], vectors: Matrix) -> None:
        if len(ids) != len(vectors):
            raise ValueError("ids and vectors differ in length")
        self.ids = tuple(ids)
        self._vectors = normalize_rows(vectors)

    def search(self, query_vector: Matrix, limit: int) -> Ranking:
        query = normalize_rows(query_vector.reshape(1, -1))[0]
        scores = self._vectors @ query
        # Stable sort on the negated scores keeps index order for ties.
        order = np.argsort(-scores, kind="stable")[:limit]
        return [(self.ids[index], float(scores[index])) for index in order]


def reciprocal_rank_fusion(rankings: Sequence[Ranking], *, k: int, limit: int) -> Ranking:
    scores: dict[str, float] = {}
    first_seen: dict[str, tuple[int, int]] = {}
    for list_index, ranking in enumerate(rankings):
        for rank, (chunk_id, _) in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
            first_seen.setdefault(chunk_id, (rank, list_index))
    ordered = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], first_seen[chunk_id]))
    return [(chunk_id, scores[chunk_id]) for chunk_id in ordered[:limit]]


def rank_of_first(ranking: Ranking, relevant: set[str]) -> int | None:
    """1-based rank of the first relevant chunk, or ``None`` if none is in the ranking."""
    for rank, (chunk_id, _) in enumerate(ranking, start=1):
        if chunk_id in relevant:
            return rank
    return None


def method_rankings(
    bm25: Mapping[str, Ranking], dense: Mapping[str, Ranking], *, rrf_k: int, limit: int
) -> dict[Method, dict[str, Ranking]]:
    """All three rankings per question from the BM25 and dense candidate lists."""
    return {
        "bm25": {qid: ranking[:limit] for qid, ranking in bm25.items()},
        "dense": {qid: ranking[:limit] for qid, ranking in dense.items()},
        "hybrid": {
            qid: reciprocal_rank_fusion([bm25[qid], dense[qid]], k=rrf_k, limit=limit)
            for qid in bm25
        },
    }
