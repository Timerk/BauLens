import json
from pathlib import Path

import pytest

from baulens.artifacts import (
    ArtifactError,
    current_generations,
    publish_generation,
    read_generation,
    staging_directory,
)


def test_read_retries_when_the_current_snapshot_is_pruned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def publish(content: bytes) -> Path:
        with staging_directory(tmp_path) as staging:
            for name in ("weights.bin", "metadata.json"):
                (staging / name).write_bytes(content)
            return publish_generation(staging, tmp_path)

    original = publish(b"original")
    read_bytes = Path.read_bytes

    def read_during_publication(path: Path) -> bytes:
        if path == original / "metadata.json":
            publish(b"previous")
            publish(b"current")
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", read_during_publication)
    directory, files = read_generation(tmp_path, ("weights.bin", "metadata.json"))
    assert not original.exists()
    assert directory.name == current_generations(tmp_path)[0]
    assert files == {"weights.bin": b"current", "metadata.json": b"current"}


@pytest.mark.parametrize("name", ["../outside", r"C:\weights.bin", "weights.bin:stream", "NUL.txt"])
def test_generation_reader_rejects_nonportable_paths(tmp_path: Path, name: str) -> None:
    with staging_directory(tmp_path) as staging:
        (staging / "weights.bin").write_bytes(b"weights")
        publish_generation(staging, tmp_path)
    with pytest.raises(ArtifactError, match="invalid requested artifact filename"):
        read_generation(tmp_path, (name,))


def test_generation_pointer_rejects_more_than_two_entries(tmp_path: Path) -> None:
    (tmp_path / "current.json").write_text(
        json.dumps({"generations": ["a" * 32, "b" * 32, "c" * 32]}), encoding="utf-8"
    )
    with pytest.raises(ArtifactError, match="invalid generation pointer"):
        current_generations(tmp_path)
