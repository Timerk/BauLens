"""A live answer run never changes recorded replies unless it completes and adds new ones."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
import yaml
from retrieval_helpers import fixture_documents, recorded_run
from typer.testing import CliRunner

from baulens.cli import app
from baulens.config import RetrievalConfig
from baulens.report.clients import FakeClient, GenerationOptions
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

    def __init__(self, host: str, model: str, **_: object) -> None:
        super().__init__(
            lambda _: '{"beantwortbar": false, "antwort": "", "quellen": []}', model=model
        )

    def generate(
        self, messages: Sequence[ChatMessage], schema: dict[str, Any], options: GenerationOptions
    ) -> LLMResponse:
        if _Client.fail_after is not None and len(self.calls) >= _Client.fail_after:
            raise RuntimeError("interrupted")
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
