"""``baulens retrieval``: retrieval over technical documents and citation-checked answers."""

import sys
from collections.abc import Callable, Sequence
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer
from rich.console import Console

from baulens.config import RetrievalConfig, Settings, load_config
from baulens.paths import project_path
from baulens.report.clients import LLMError

if TYPE_CHECKING:
    from baulens.retrieval.corpus import Document
    from baulens.retrieval.pipeline import Index, RankingStore
    from baulens.retrieval.questions import Question, QuestionSet, Split
    from baulens.retrieval.search import Ranking

retrieval_app = typer.Typer(
    help="Retrieve passages from technical documents and answer with checked citations.",
    no_args_is_help=True,
)

ConfigOption = Annotated[
    Path, typer.Option("--config", help="Retrieval settings (YAML).", dir_okay=False)
]
DEFAULT_CONFIG = Path("configs/retrieval.yaml")


class Source(StrEnum):
    LIVE = "live"
    REPLAY = "replay"


class SplitChoice(StrEnum):
    DEV = "dev"
    TEST = "test"
    ALL = "all"


def _console() -> Console:
    """A console that cannot crash on characters the terminal encoding lacks.

    Windows consoles often use CP1252, which has no "Δ" or the minus sign; those print as "?". Files
    written by the commands stay UTF-8.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(errors="replace")
            except (ValueError, OSError):
                continue
    return Console()


def _say(console: Console, text: str) -> None:
    console.print(text, markup=False, highlight=False, soft_wrap=True)


def _config(path: Path) -> RetrievalConfig:
    try:
        return load_config(path, RetrievalConfig)
    except (OSError, ValueError) as error:
        typer.echo(f"Retrieval configuration error: {error}", err=True)
        raise typer.Exit(code=2) from error


def _splits(choice: SplitChoice) -> tuple["Split", ...]:
    match choice:
        case SplitChoice.DEV:
            return ("dev",)
        case SplitChoice.TEST:
            return ("test",)
        case SplitChoice.ALL:
            return ("dev", "test")


def _documents(console: Console) -> "list[Document]":
    from baulens.data.download import DatasetError
    from baulens.retrieval.pipeline import load_documents

    try:
        return load_documents()
    except (FileNotFoundError, DatasetError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from error


def _questions(config: RetrievalConfig) -> "QuestionSet":
    from baulens.retrieval.questions import frozen_test_digest, load_questions

    questions = load_questions(project_path(config.questions_path))
    digest = frozen_test_digest(questions.questions)
    if digest != config.test_sha256:
        typer.echo(
            f"The frozen test questions changed (digest {digest}, expected "
            f"{config.test_sha256}). Restore them; test questions must not be edited.",
            err=True,
        )
        raise typer.Exit(code=2)
    return questions


@retrieval_app.command("check")
def retrieval_check(config_path: ConfigOption = DEFAULT_CONFIG) -> None:
    """Verify the corpus, the frozen test digest and that every gold quote resolves."""
    from baulens.retrieval.pipeline import build_index
    from baulens.retrieval.questions import gold_chunks, unresolved_evidence

    config = _config(config_path)
    console = _console()
    documents = _documents(console)
    questions = _questions(config)
    failed = False
    for chunking in config.tune_chunking:
        index = build_index(documents, chunking, k1=config.bm25_k1, b=config.bm25_b)
        problems = unresolved_evidence(questions.questions, list(index.chunks))
        golds = [
            len(gold_chunks(q, list(index.chunks))) for q in questions.questions if q.answerable
        ]
        _say(
            console,
            f"{chunking.label}: {len(documents)} documents, {len(index.chunks)} chunks, "
            f"index {index.digest[:12]}, gold chunks per answerable question "
            f"{min(golds)}-{max(golds)}, unresolved quotes {len(problems)}",
        )
        for problem in problems:
            _say(console, f"  unresolved: {problem}")
        failed = failed or bool(problems)
    counts = {
        split: (
            sum(q.answerable for q in questions.split(split)),
            sum(not q.answerable for q in questions.split(split)),
        )
        for split in ("dev", "test")
    }
    _say(console, f"questions (answerable, unanswerable): {counts}; test digest matches")
    if failed:
        raise typer.Exit(code=1)


@retrieval_app.command("evaluate")
def retrieval_evaluate(
    config_path: ConfigOption = DEFAULT_CONFIG,
    source: Annotated[
        Source, typer.Option(help="live: embed with Ollama; replay: recorded dense rankings.")
    ] = Source.LIVE,
    split: Annotated[SplitChoice, typer.Option(help="Questions to score.")] = SplitChoice.ALL,
    record: Annotated[
        bool, typer.Option("--record/--no-record", help="Write the dense rankings (live only).")
    ] = True,
    update_docs: Annotated[
        bool, typer.Option("--docs/--no-docs", help="Rewrite the tables and figure in docs/.")
    ] = True,
) -> None:
    """Compare BM25, dense and hybrid retrieval (recall@k, MRR, bootstrap intervals)."""
    from baulens.retrieval.docs import write_retrieval_docs
    from baulens.retrieval.embeddings import OllamaEmbedder
    from baulens.retrieval.evaluate import difference_table, evaluate_retrieval, retrieval_table
    from baulens.retrieval.pipeline import RankingReplayMissError, RankingStore, rankings_path

    config = _config(config_path)
    console = _console()
    documents = _documents(console)
    questions = _questions(config)
    store = RankingStore(rankings_path(config))
    host = str(Settings().ollama_host)
    embedders: list[OllamaEmbedder] = []

    def factory(model: str) -> OllamaEmbedder:
        embedder = OllamaEmbedder(
            host, model, timeout_s=config.request_timeout_s, keep_alive=config.keep_alive
        )
        embedders.append(embedder)
        return embedder

    try:
        run = evaluate_retrieval(
            config,
            documents,
            questions.questions,
            splits=_splits(split),
            embedder_factory=factory if source is Source.LIVE else None,
            store=store,
            record=record and source is Source.LIVE,
            progress=lambda line: _say(console, line),
        )
    except RankingReplayMissError as error:
        typer.echo(f"Replay miss: {error}. Run with --source live first.", err=True)
        raise typer.Exit(code=1) from error
    except LLMError as error:
        typer.echo(f"Ollama error: {error}", err=True)
        raise typer.Exit(code=1) from error
    finally:
        for embedder in embedders:
            embedder.close()
    if record and source is Source.LIVE:
        store.save()
    _say(console, retrieval_table(run.scores, config.ks))
    for name in _splits(split):
        _say(console, difference_table(run.differences, split=name))
    if update_docs:
        written = write_retrieval_docs(config, run, source=source.value, splits=_splits(split))
        for path in written:
            _say(console, f"wrote {path}")


def _frozen_rankings(
    config: RetrievalConfig,
    questions: Sequence["Question"],
    *,
    source: Source,
    progress: Callable[[str], None] | None,
    record: bool = True,
    save: bool = True,
) -> tuple["Index", dict[str, "Ranking"], "RankingStore"]:
    """Index of the frozen chunking and the ``answer_method`` ranking of every question.

    With ``save=False`` new dense rankings stay in the returned store until the caller saves.
    """
    from baulens.retrieval.embeddings import OllamaEmbedder
    from baulens.retrieval.pipeline import (
        DenseSearch,
        RankingReplayMissError,
        RankingStore,
        build_index,
        embedding_cache_dir,
        rankings_for,
        rankings_path,
    )

    documents = _documents(Console())
    index = build_index(documents, config.chunking, k1=config.bm25_k1, b=config.bm25_b)
    store = RankingStore(rankings_path(config))
    embedder = (
        OllamaEmbedder(
            str(Settings().ollama_host),
            config.embedding_model,
            timeout_s=config.request_timeout_s,
            keep_alive=config.keep_alive,
        )
        if source is Source.LIVE
        else None
    )
    dense = DenseSearch(
        index=index,
        embedding=config.embedding(),
        store=store,
        embedder=embedder,
        cache_dir=embedding_cache_dir(config),
        batch_size=config.embed_batch_size,
        progress=progress,
    )
    try:
        live = source is Source.LIVE
        rankings = rankings_for(index, questions, dense, config, record=record and live)
    except RankingReplayMissError as error:
        typer.echo(f"Replay miss: {error}. Run `retrieval evaluate` live first.", err=True)
        raise typer.Exit(code=1) from error
    except LLMError as error:
        typer.echo(f"Ollama error: {error}", err=True)
        raise typer.Exit(code=1) from error
    finally:
        if embedder is not None:
            embedder.close()
    if save and record and source is Source.LIVE:
        store.save()
    return index, rankings[config.answer_method], store


@retrieval_app.command("answer")
def retrieval_answer(
    config_path: ConfigOption = DEFAULT_CONFIG,
    source: Annotated[
        Source, typer.Option(help="live: ask Ollama and record; replay: re-score recordings.")
    ] = Source.REPLAY,
    models: Annotated[
        list[str] | None, typer.Option("--model", help="Restrict to these models (repeatable).")
    ] = None,
    split: Annotated[SplitChoice, typer.Option(help="Questions to answer.")] = SplitChoice.ALL,
    update_docs: Annotated[
        bool, typer.Option("--docs/--no-docs", help="Rewrite the answer tables and figure.")
    ] = True,
    prompt: Annotated[
        str | None,
        typer.Option(help="Prompt template other than the frozen one (dev tuning; no docs)."),
    ] = None,
) -> None:
    """Answer the questions from the frozen retriever's chunks and score the checked answers.

    After a live run the documentation is regenerated from the recordings of all configured
    models, so the tables never mix live and recorded numbers.
    """
    from baulens.report.clients import OllamaClient
    from baulens.report.replay import RecordingClient, ReplayClient
    from baulens.retrieval.answer_eval import (
        MANIFEST,
        ReplayConflictError,
        answer_replay_dir,
        check_manifest,
        contexts_for,
        load_reviews,
        manifest_text,
        merged_replays,
        recheck,
        recheck_table,
        recorded_keys,
        replay_misses,
        run_answers,
        score_answers,
    )
    from baulens.retrieval.answering import first_call_key, load_prompt
    from baulens.retrieval.checker import LATEST_CHECKER
    from baulens.retrieval.docs import write_answer_docs
    from baulens.retrieval.files import commit_files

    config = _config(config_path)
    if prompt is not None and prompt != config.prompt_template:
        config = config.model_copy(update={"prompt_template": prompt})
        update_docs = False
    console = _console()
    live = source is Source.LIVE
    # Everything that can refuse the run is checked before any ranking, generation or write.
    try:
        answer_prompt = load_prompt(config.prompt_template)
    except (OSError, KeyError, ValueError) as error:
        typer.echo(f"Unknown prompt {config.prompt_template}: {error}", err=True)
        raise typer.Exit(code=2) from error
    directory = answer_replay_dir(config)
    problem = check_manifest(
        directory, config.checker_version, answer_prompt.prompt_version, live=live
    )
    if problem is not None:
        typer.echo(f"Refused: {problem}. Nothing was changed.", err=True)
        raise typer.Exit(code=2)
    questions = _questions(config)
    wanted = set(_splits(split))
    subset = [q for q in questions.questions if q.split in wanted]
    chosen = models or config.answer_models
    unknown = sorted(set(chosen) - set(config.answer_models))
    if unknown:
        typer.echo(f"Unknown answer models {unknown}; add them to the config.", err=True)
        raise typer.Exit(code=2)
    index, rankings, store = _frozen_rankings(
        config, subset, source=source, progress=lambda line: _say(console, line), save=False
    )
    host = str(Settings().ollama_host)
    reviews = load_reviews(project_path(config.review_path) if config.review_path else None)
    if live:
        existing = []
        for model in chosen:
            keys = recorded_keys(directory, model)
            for question in subset:
                contexts = contexts_for(rankings[question.id], index.by_id, config.answer_top_k)
                key = first_call_key(model, question.question, contexts, answer_prompt)
                if key in keys:
                    existing.append(f"{model} {question.id}")
        if existing:
            typer.echo(
                "Refused: replies are already recorded for " + ", ".join(existing) + ". "
                "Recorded replies are never replaced; nothing was changed.",
                err=True,
            )
            raise typer.Exit(code=2)
        recorders = []
        for model in chosen:
            inner = OllamaClient(
                host, model, timeout_s=config.request_timeout_s, keep_alive=config.keep_alive
            )
            recorder = RecordingClient(inner)
            try:
                results = run_answers(
                    config,
                    subset,
                    rankings,
                    index.by_id,
                    recorder,
                    progress=lambda line: _say(console, line),
                )
            finally:
                inner.close()
            failed = [r.question_id for r in results if r.status == "error"]
            if failed:
                typer.echo(
                    f"{model}: the model failed for {', '.join(failed)}. Nothing was "
                    "recorded; run again when the model is available.",
                    err=True,
                )
                raise typer.Exit(code=1)
            recorders.append(recorder)
        # Only a complete run is recorded: replies, manifest and rankings in one transaction.
        try:
            changes = dict(merged_replays(directory, recorder) for recorder in recorders)
        except ReplayConflictError as error:
            typer.echo(f"Refused: {error}. Nothing was changed.", err=True)
            raise typer.Exit(code=2) from error
        changes[directory / MANIFEST] = manifest_text(
            directory, config.checker_version, answer_prompt.prompt_version
        )
        changes[store.path] = store.text()
        commit_files(changes)
    rows = []
    rechecks = []
    all_results = {}
    missing: list[tuple[str, str]] = []
    for model in config.answer_models if update_docs else chosen:
        results = run_answers(
            config, subset, rankings, index.by_id, ReplayClient.from_directory(directory, model)
        )
        missing += replay_misses(results)
        all_results[model] = results
    if missing:
        typer.echo(
            "Replay miss: no complete recorded reply for "
            + ", ".join(f"{model} {question}" for model, question in missing)
            + ". Nothing was scored; record them with --source live.",
            err=True,
        )
        raise typer.Exit(code=1)
    for results in all_results.values():
        for name in sorted(wanted):
            rows.append(
                score_answers(
                    results, questions.questions, list(index.chunks), split=name, reviews=reviews
                )
            )
            if config.checker_version != LATEST_CHECKER:
                rechecks.append(
                    recheck(
                        results,
                        questions.questions,
                        index.by_id,
                        split=name,
                        version=LATEST_CHECKER,
                    )
                )
    from baulens.retrieval.answer_eval import answers_table

    _say(console, answers_table(rows))
    if rechecks:
        _say(
            console,
            f"Post-hoc re-check of the recorded final replies with checker v{LATEST_CHECKER}:",
        )
        _say(console, recheck_table(rechecks))
    if update_docs:
        for path in write_answer_docs(config, rows, rechecks, index):
            _say(console, f"wrote {path}")


@retrieval_app.command("ask")
def retrieval_ask(
    question: Annotated[str, typer.Argument(help="Question in German.")],
    config_path: ConfigOption = DEFAULT_CONFIG,
    model: Annotated[
        str | None, typer.Option(help="Answer model; default: default_answer_model.")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print the full AnswerResult.")] = False,
) -> None:
    """Answer one question live: hybrid retrieval, local model, citation check."""
    from baulens.report.clients import OllamaClient
    from baulens.retrieval.answering import answer_question
    from baulens.retrieval.questions import Question

    config = _config(config_path)
    console = _console()
    if Settings().llm_mode == "replay":
        typer.echo("BAULENS_LLM_MODE=replay: live answers are disabled.", err=True)
        raise typer.Exit(code=2)
    asked = Question(id="q000", question=question, answerable=False, reference="")
    index, rankings, _ = _frozen_rankings(
        config, [asked], source=Source.LIVE, progress=None, record=False
    )
    contexts = [index.by_id[chunk_id] for chunk_id, _ in rankings[asked.id][: config.answer_top_k]]
    client = OllamaClient(
        str(Settings().ollama_host),
        model or config.default_answer_model,
        timeout_s=config.request_timeout_s,
        keep_alive=config.keep_alive,
    )
    try:
        result = answer_question(asked.id, question, contexts, client, config)
    finally:
        client.close()
    if as_json:
        typer.echo(result.model_dump_json(indent=2))
        return
    _say(console, result.delivered)
    for chunk_id in result.citations:
        chunk = index.by_id[chunk_id]
        _say(console, f"  [{chunk_id}] {chunk.heading}")
    _say(
        console,
        f"status: {result.status} | model: {result.model} | retrieved: "
        f"{', '.join(result.retrieved)} | latency: {result.latency_s:.1f} s",
    )
