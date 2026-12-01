"""Shared fixtures for the retrieval tests: a three-document corpus written for BauLens."""

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import yaml

from baulens.config import RetrievalConfig, load_config
from baulens.report.clients import FakeClient
from baulens.report.prompting import ChatMessage
from baulens.report.replay import RecordingClient
from baulens.retrieval.answer_eval import run_answers, save_replays, update_manifest
from baulens.retrieval.answering import load_prompt
from baulens.retrieval.embeddings import HashEmbedder
from baulens.retrieval.evaluate import evaluate_retrieval
from baulens.retrieval.pipeline import RankingStore, load_documents
from baulens.retrieval.questions import load_questions

FIXTURES = Path(__file__).parent / "fixtures" / "retrieval"
DOCUMENTS = {"estrichbeton": "Estrichbeton", "lehmputz": "Lehmputz", "ziegelsplitt": "Ziegelsplitt"}
SMOKE_CONFIG = Path("configs/smoke/retrieval.yaml")


def fixture_bytes(document_id: str) -> bytes:
    return (FIXTURES / f"{document_id}.wiki").read_bytes()


def write_manifest(path: Path, *, sha_override: dict[str, str] | None = None) -> Path:
    """A ``datasets.yaml`` with the fixture corpus, pinned to the fixture bytes."""
    documents = {
        document_id: {
            "title": title,
            "revision": 1000 + number,
            "sha256": (sha_override or {}).get(
                document_id, hashlib.sha256(fixture_bytes(document_id)).hexdigest()
            ),
        }
        for number, (document_id, title) in enumerate(DOCUMENTS.items(), start=1)
    }
    manifest = {
        "documents": {
            "kind": "documents",
            "licence": "test fixture",
            "url_template": "https://wiki.example.test/raw?oldid={revision}",
            "page_url_template": "https://wiki.example.test/{title}?oldid={revision}",
            "documents": documents,
        }
    }
    path.write_text(yaml.safe_dump(manifest, allow_unicode=True), encoding="utf-8")
    return path


def fixture_documents(tmp_path: Path):  # type: ignore[no-untyped-def]
    """Cleaned fixture documents, read from a copy in ``tmp_path``."""
    directory = tmp_path / "documents"
    directory.mkdir(exist_ok=True)
    for document_id in DOCUMENTS:
        (directory / f"{document_id}.wiki").write_bytes(fixture_bytes(document_id))
    return load_documents(directory, write_manifest(tmp_path / "datasets.yaml"))


def smoke_config(tmp_path: Path, **updates: object) -> RetrievalConfig:
    config = load_config(SMOKE_CONFIG, RetrievalConfig)
    return config.model_copy(
        update={
            "artifacts_dir": tmp_path / "artifacts",
            "replay_dir": tmp_path / "replays",
            "questions_path": FIXTURES / "questions.yaml",
            **updates,
        }
    )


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


def recorded_run(tmp_path: Path):  # type: ignore[no-untyped-def]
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
    update_manifest(
        tmp_path / "replays" / "answers",
        config.checker_version,
        load_prompt(config.prompt_template).prompt_version,
    )
    return config, questions, rankings, run.index
