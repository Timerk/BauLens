from pathlib import Path

import pytest
from typer.testing import CliRunner

from baulens.cli import app

runner = CliRunner()


def test_retrieval_help_lists_the_commands() -> None:
    result = runner.invoke(app, ["retrieval", "--help"])
    assert result.exit_code == 0
    for command in ("check", "evaluate", "answer", "ask"):
        assert command in result.stdout


def test_missing_documents_give_a_clear_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("baulens.retrieval.pipeline.RAW_DATA_DIR", tmp_path)
    result = runner.invoke(app, ["retrieval", "check"])
    assert result.exit_code == 1
    assert "baulens data download documents" in result.stderr


def test_ask_is_disabled_in_replay_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BAULENS_LLM_MODE", "replay")
    result = runner.invoke(app, ["retrieval", "ask", "Was ist Beton?"])
    assert result.exit_code == 2
    assert "live answers are disabled" in result.stderr


def test_a_changed_test_question_is_refused(tmp_path: Path) -> None:
    config = Path("configs/retrieval.yaml").read_text(encoding="utf-8")
    edited = tmp_path / "retrieval.yaml"
    edited.write_text(config.replace("test_sha256: 0993", "test_sha256: 0000"), encoding="utf-8")
    result = runner.invoke(app, ["retrieval", "answer", "--config", str(edited)])
    assert result.exit_code == 2
    assert "frozen test questions changed" in result.stderr
