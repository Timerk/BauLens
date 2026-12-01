"""A live answer run never changes recorded replies unless it completes and adds new ones."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
import yaml
from retrieval_helpers import fixture_documents, recorded_run
from typer.testing import CliRunner

from baulens.cli import app
from baulens.config import RetrievalConfig
from baulens.report.clients import FakeClient, GenerationOptions, LLMError
from baulens.report.prompting import ChatMessage
from baulens.report.schemas import LLMResponse
from baulens.retrieval.embeddings import HashEmbedder

runner = CliRunner()


class _Embedder(HashEmbedder):
    def __init__(self, host: str, model: str, **_: object) -> None:
        super().__init__(model=model)

    def close(self) -> None:
        pass


class _Client(FakeClient):
    """Stands in for OllamaClient; ``fail_after`` raises inside the run."""

    fail_after: int | None = None
    error_after: int | None = None

    def __init__(self, host: str, model: str, **_: object) -> None:
        super().__init__(
            lambda _: '{"beantwortbar": false, "antwort": "", "quellen": []}', model=model
        )

    def generate(
        self, messages: Sequence[ChatMessage], schema: dict[str, Any], options: GenerationOptions
    ) -> LLMResponse:
        if _Client.fail_after is not None and len(self.calls) >= _Client.fail_after:
            raise RuntimeError("interrupted")
        if _Client.error_after is not None and len(self.calls) >= _Client.error_after:
            raise LLMError("Ollama request to /api/chat failed")
        return super().generate(messages, schema, options)

    def close(self) -> None:
        pass


def _snapshot(directory: Path) -> dict[str, bytes]:
    return {
        p.relative_to(directory).as_posix(): p.read_bytes()
        for p in directory.rglob("*")
        if p.is_file()
    }


def _setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **updates: object) -> Path:
    config, _, _, _ = recorded_run(tmp_path)
    documents = fixture_documents(tmp_path)
    monkeypatch.setattr("baulens.retrieval.pipeline.load_documents", lambda: documents)
    monkeypatch.setattr("baulens.retrieval.embeddings.OllamaEmbedder", _Embedder)
    monkeypatch.setattr("baulens.report.clients.OllamaClient", _Client)
    _Client.fail_after = None
    _Client.error_after = None
    data = config.model_copy(update=updates).model_dump(mode="json")
    RetrievalConfig.model_validate(data)
    path = tmp_path / "retrieval.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return path


def _live(path: Path, *extra: str):  # type: ignore[no-untyped-def]
    return runner.invoke(
        app, ["retrieval", "answer", "--config", str(path), "--source", "live", "--no-docs", *extra]
    )


def test_a_mismatched_checker_changes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _setup(tmp_path, monkeypatch, checker_version=2)
    before = _snapshot(tmp_path / "replays")
    result = _live(path)
    assert result.exit_code == 2
    assert "checker v1" in result.stderr and "Nothing was changed" in result.stderr
    assert _snapshot(tmp_path / "replays") == before


def test_recorded_replies_are_never_re_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _setup(tmp_path, monkeypatch)
    before = _snapshot(tmp_path / "replays")
    result = _live(path, "--split", "dev")
    assert result.exit_code == 2
    assert "already recorded for fake q01" in result.stderr
    assert _snapshot(tmp_path / "replays") == before


def test_a_failed_live_run_writes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A new prompt has no recorded replies, so the run starts and then fails part-way.
    path = _setup(tmp_path, monkeypatch, prompt_template="answer_v2")
    before = _snapshot(tmp_path / "replays")
    _Client.fail_after = 2
    result = _live(path)
    assert result.exit_code != 0
    assert _snapshot(tmp_path / "replays") == before
    # The same run without the failure adds the new replies and keeps the old ones.
    _Client.fail_after = None
    assert _live(path).exit_code == 0
    after = _snapshot(tmp_path / "replays")
    for name, content in before.items():
        if name.endswith(".jsonl"):  # every recorded line is still there, unchanged
            assert set(content.splitlines()) <= set(after[name].splitlines()), name
    assert "answer-v2" in after["answers/manifest.yaml"].decode()


# Round 3, finding 1: recording is one transaction.
def test_an_ollama_error_after_one_reply_records_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _setup(tmp_path, monkeypatch, prompt_template="answer_v2")
    before = _snapshot(tmp_path / "replays")
    _Client.error_after = 1  # the first reply succeeds, the second call fails
    result = _live(path)
    assert result.exit_code == 1
    assert "Nothing was recorded" in result.stderr
    assert _snapshot(tmp_path / "replays") == before
    _Client.error_after = None
    assert _live(path).exit_code == 0  # the retry is not blocked


def test_a_failing_manifest_write_restores_every_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import baulens.retrieval.files as files

    path = _setup(tmp_path, monkeypatch, prompt_template="answer_v2")
    before = _snapshot(tmp_path / "replays")
    move = files._move
    failures = {"left": 1}

    def failing(source: Path, target: Path) -> None:
        if target.name == "manifest.yaml" and failures["left"]:
            failures["left"] -= 1
            raise OSError("disk full")
        move(source, target)

    monkeypatch.setattr(files, "_move", failing)
    result = _live(path)
    assert result.exit_code != 0
    assert _snapshot(tmp_path / "replays") == before  # replies written before it are undone
    assert _live(path).exit_code == 0  # and the retry succeeds


# Round 3, finding 2: replies are recorded against exactly the stored ranking.
def test_a_live_recording_replays_without_misses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _setup(tmp_path, monkeypatch, prompt_template="answer_v2")
    rankings = tmp_path / "replays" / "dense_rankings.jsonl"
    reversed_lines = []
    for line in rankings.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        record["ranking"] = record["ranking"][::-1]  # differs from what live search returns
        reversed_lines.append(json.dumps(record, ensure_ascii=False))
    rankings.write_text("".join(line + "\n" for line in reversed_lines), encoding="utf-8")
    assert _live(path).exit_code == 0
    replay = runner.invoke(app, ["retrieval", "answer", "--config", str(path), "--no-docs"])
    assert replay.exit_code == 0, replay.stderr
    assert "Replay miss" not in replay.output


def test_rankings_are_keyed_by_the_query_text(tmp_path: Path) -> None:
    from baulens.retrieval.pipeline import RankingRecord, RankingStore, query_sha256

    store = RankingStore(tmp_path / "rankings.jsonl")
    old = query_sha256("Alte Frage?", "")
    store.add(
        RankingRecord(
            index_digest="d",
            chunking="600/150",
            embedding_model="m",
            question_id="q01",
            query_sha256=old,
            ranking=[("a#1", 1.0)],
        )
    )
    assert store.get("d", "m", "q01", old) == [("a#1", 1.0)]
    assert store.get("d", "m", "q01", query_sha256("Geänderte Frage?", "")) is None
