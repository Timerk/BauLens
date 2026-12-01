"""Retrieval evaluation: recall@k and MRR per method with bootstrap intervals over questions."""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict

from baulens.config import ChunkingConfig, RetrievalConfig
from baulens.retrieval.corpus import Document
from baulens.retrieval.embeddings import Embedder
from baulens.retrieval.metrics import Estimate, bootstrap, hits, paired_difference, reciprocal_ranks
from baulens.retrieval.pipeline import (
    DenseSearch,
    Index,
    RankingStore,
    build_index,
    embedding_cache_dir,
    rankings_for,
)
from baulens.retrieval.questions import Question, Split, gold_chunks, unresolved_evidence
from baulens.retrieval.search import METHODS, Method, Ranking, rank_of_first


class MethodScore(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    split: str
    chunking: str
    embedding_model: str
    method: Method
    questions: int
    recall: dict[int, Estimate]
    mrr: Estimate
    ranks: dict[str, int | None]
    """Rank of the first gold chunk per question among all ``candidates`` (``None``: not
    among them). recall@k uses these ranks directly; MRR counts only ranks up to
    ``max_rank``, so changing the MRR cutoff never changes recall."""
    max_rank: int

    @property
    def label(self) -> str:
        return "BM25" if self.method == "bm25" else f"{self.method} ({self.embedding_model})"


class Difference(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    split: str
    chunking: str
    label: str
    recall_at: int
    recall: Estimate
    mrr: Estimate


@dataclass
class RetrievalRun:
    scores: list[MethodScore]
    differences: list[Difference]
    contexts: dict[str, dict[str, Ranking]]
    """Hybrid (or ``answer_method``) rankings of the frozen setup per split, for answering."""
    index: Index


def _first_ranks(
    rankings: dict[str, Ranking], golds: dict[str, set[str]], limit: int
) -> dict[str, int | None]:
    ranks = {}
    for question_id, gold in golds.items():
        rank = rank_of_first(rankings[question_id][:limit], gold)
        ranks[question_id] = rank
    return ranks


def _reciprocal(ranks: Sequence[int | None], max_rank: int) -> npt.NDArray[np.float64]:
    return reciprocal_ranks(
        [rank if rank is not None and rank <= max_rank else None for rank in ranks]
    )


def score_method(
    ranks: dict[str, int | None],
    *,
    max_rank: int,
    split: str,
    chunking: str,
    embedding_model: str,
    method: Method,
    ks: Sequence[int],
    resamples: int,
    seed: int,
) -> MethodScore:
    ordered = [ranks[question_id] for question_id in sorted(ranks)]
    return MethodScore(
        split=split,
        chunking=chunking,
        embedding_model=embedding_model,
        method=method,
        questions=len(ordered),
        recall={k: bootstrap(hits(ordered, k), resamples=resamples, seed=seed) for k in ks},
        mrr=bootstrap(_reciprocal(ordered, max_rank), resamples=resamples, seed=seed),
        ranks=ranks,
        max_rank=max_rank,
    )


def _difference(
    first: MethodScore, second: MethodScore, k: int, resamples: int, seed: int
) -> Difference:
    ids = sorted(first.ranks)
    a = [first.ranks[qid] for qid in ids]
    b = [second.ranks[qid] for qid in ids]
    return Difference(
        split=first.split,
        chunking=first.chunking,
        label=f"{first.label} \u2212 {second.label}",
        recall_at=k,
        recall=paired_difference(hits(a, k), hits(b, k), resamples=resamples, seed=seed),
        mrr=paired_difference(
            _reciprocal(a, first.max_rank),
            _reciprocal(b, first.max_rank),
            resamples=resamples,
            seed=seed,
        ),
    )


def evaluate_retrieval(
    config: RetrievalConfig,
    documents: Sequence[Document],
    questions: Sequence[Question],
    *,
    splits: Sequence[Split],
    embedder_factory: Callable[[str], Embedder] | None,
    store: RankingStore,
    record: bool,
    progress: Callable[[str], None] | None = None,
) -> RetrievalRun:
    """Score every chunking, embedding model and method on ``splits``.

    The full grid (``tune_chunking``) is scored on ``dev``; ``test`` is scored only for the
    frozen ``chunking``, so test results cannot steer a choice.
    """
    say = progress or (lambda _: None)
    scores: list[MethodScore] = []
    differences: list[Difference] = []
    contexts: dict[str, dict[str, Ranking]] = {}
    frozen_index: Index | None = None
    for chunking in config.tune_chunking:
        index = build_index(documents, chunking, k1=config.bm25_k1, b=config.bm25_b)
        if chunking == config.chunking:
            frozen_index = index
        # Only the gold passages of the questions scored with this chunking are resolved,
        # so a dev run never depends on test questions.
        scored = [
            question
            for question in questions
            if question.split in splits
            and (question.split != "test" or chunking == config.chunking)
        ]
        problems = unresolved_evidence(scored, list(index.chunks))
        if problems:
            raise ValueError("gold quotes not found in any chunk:\n" + "\n".join(problems))
        say(f"{chunking.label}: {len(index.chunks)} chunks, index {index.digest[:12]}")
        for split in splits:
            if split == "test" and chunking != config.chunking:
                continue
            subset = [question for question in questions if question.split == split]
            answerable = [question for question in subset if question.answerable]
            golds = {
                question.id: gold_chunks(question, list(index.chunks)) for question in answerable
            }
            bm25_score: MethodScore | None = None
            for embedding in config.embedding_models:
                dense = DenseSearch(
                    index=index,
                    embedding=embedding,
                    store=store,
                    embedder=embedder_factory(embedding.name) if embedder_factory else None,
                    cache_dir=embedding_cache_dir(config),
                    batch_size=config.embed_batch_size,
                    progress=progress,
                )
                rankings = rankings_for(index, subset, dense, config, record=record)
                per_method: dict[Method, MethodScore] = {}
                for method in METHODS:
                    if method == "bm25" and bm25_score is not None:
                        per_method[method] = bm25_score
                        continue
                    per_method[method] = score_method(
                        _first_ranks(rankings[method], golds, config.candidates),
                        max_rank=config.max_rank,
                        split=split,
                        chunking=chunking.label,
                        embedding_model=embedding.name,
                        method=method,
                        ks=config.ks,
                        resamples=config.bootstrap_resamples,
                        seed=config.seed,
                    )
                if bm25_score is None:
                    bm25_score = per_method["bm25"]
                    scores.append(bm25_score)
                scores.extend(per_method[method] for method in ("dense", "hybrid"))
                k = config.answer_top_k
                for method in ("dense", "hybrid"):
                    differences.append(
                        _difference(
                            per_method[method],
                            bm25_score,
                            k,
                            config.bootstrap_resamples,
                            config.seed,
                        )
                    )
                differences.append(
                    _difference(
                        per_method["hybrid"],
                        per_method["dense"],
                        k,
                        config.bootstrap_resamples,
                        config.seed,
                    )
                )
                if chunking == config.chunking and embedding.name == config.embedding_model:
                    contexts[split] = rankings[config.answer_method]
                    say(f"{split}: frozen setup ranked {len(subset)} questions")
    if frozen_index is None:  # guarded by the config validator
        raise ValueError("frozen chunking is not in tune_chunking")
    return RetrievalRun(
        scores=scores, differences=differences, contexts=contexts, index=frozen_index
    )


def retrieval_table(scores: Sequence[MethodScore], ks: Sequence[int]) -> str:
    header = (
        "| Split | Chunks | Method | Questions | "
        + " | ".join(f"recall@{k}" for k in ks)
        + " | MRR |\n| --- | --- | --- | ---: | "
        + " | ".join("---:" for _ in ks)
        + " | ---: |"
    )
    rows = [
        f"| {s.split} | {s.chunking} | {s.label} | {s.questions} | "
        + " | ".join(s.recall[k].format() for k in ks)
        + f" | {s.mrr.format()} |"
        for s in scores
    ]
    return "\n".join([header, *rows])


def difference_table(differences: Sequence[Difference], *, split: str) -> str:
    rows = [d for d in differences if d.split == split]
    if not rows:
        return ""
    k = rows[0].recall_at
    header = (
        f"| Chunks | Paired difference ({split}) | Δ recall@{k} | Δ MRR |\n"
        "| --- | --- | ---: | ---: |"
    )
    lines = [f"| {d.chunking} | {d.label} | {d.recall.format()} | {d.mrr.format()} |" for d in rows]
    return "\n".join([header, *lines])


def replace_block(path: Path, name: str, block: str) -> bool:
    """Replace the text between ``<!-- name:begin -->`` and ``<!-- name:end -->``."""
    if not path.exists():
        return False
    begin, end = f"<!-- {name}:begin -->", f"<!-- {name}:end -->"
    text = path.read_text(encoding="utf-8")
    pattern = re.compile(re.escape(begin) + r".*?" + re.escape(end), re.DOTALL)
    if not pattern.search(text):
        return False
    replacement = f"{begin}\n{block.strip()}\n{end}"
    path.write_text(pattern.sub(lambda _: replacement, text), encoding="utf-8", newline="\n")
    return True


_SERIES = {"bm25": "#8c8c8c", "dense": "#257de0", "hybrid": "#f47230"}


def save_recall_figure(
    scores: Sequence[MethodScore],
    path: Path,
    *,
    split: str,
    chunking: ChunkingConfig,
    subtitle: str,
) -> Path:
    """recall@k with bootstrap intervals for every method of the frozen chunking."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [s for s in scores if s.split == split and s.chunking == chunking.label]
    models = list(dict.fromkeys(s.embedding_model for s in rows if s.method != "bm25"))
    figure, axes = plt.subplots(
        1, len(models), figsize=(5.2 * len(models), 4.2), sharey=True, squeeze=False
    )
    for axis, model in zip(axes[0], models, strict=True):
        for score in rows:
            if score.method != "bm25" and score.embedding_model != model:
                continue
            ks = sorted(score.recall)
            values = np.array([score.recall[k].value for k in ks])
            low = np.array([score.recall[k].low for k in ks])
            high = np.array([score.recall[k].high for k in ks])
            colour = _SERIES[score.method]
            axis.plot(ks, values, "o-", color=colour, label=score.method, zorder=3)
            axis.fill_between(ks, low, high, color=colour, alpha=0.12, zorder=2)
        axis.set_title(f"{model}, {split} split", fontsize=11, loc="left", color="#191919")
        axis.set_xlabel("k (chunks retrieved)", fontsize=9, color="#666666")
        axis.set_xticks(sorted(rows[0].recall))
        axis.set_ylim(0, 1.02)
        axis.grid(color="#e6e6e6", linewidth=0.8, zorder=0)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        axis.legend(frameon=False, fontsize=8, loc="lower right")
    axes[0][0].set_ylabel("recall@k (share of answerable questions)", fontsize=9, color="#666666")
    figure.text(0.01, 0.01, subtitle, fontsize=8, color="#666666")
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, facecolor="white")
    plt.close(figure)
    return path
