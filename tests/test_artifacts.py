import json
from pathlib import Path

import pytest

from baulens.artifacts import (
    CURRENT_FILE,
    GENERATIONS_DIR,
    ArtifactError,
    current_generations,
    publish_generation,
    read_generation,
    staging_directory,
)


def _publish_weights(model_dir: Path, content: bytes) -> Path:
    with staging_directory(model_dir) as staging:
        (staging / "weights.bin").write_bytes(content)
        return publish_generation(staging, model_dir)


def test_interrupt_after_replacing_pointer_keeps_new_generation_readable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _publish_weights(tmp_path, b"old")
    pointer = tmp_path.resolve() / CURRENT_FILE
    replace = Path.replace

    def interrupt_after_replace(staged: Path, destination: Path) -> Path:
        result = replace(staged, destination)
        if destination == pointer:
            raise KeyboardInterrupt
        return result

    monkeypatch.setattr(Path, "replace", interrupt_after_replace)
    with pytest.raises(KeyboardInterrupt):
        _publish_weights(tmp_path, b"new")

    directory, files = read_generation(tmp_path, ("weights.bin",))
    assert directory.name == current_generations(tmp_path)[0]
    assert files == {"weights.bin": b"new"}


def test_failed_pointer_replace_keeps_old_pointer_and_generations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    previous = _publish_weights(tmp_path, b"previous")
    current = _publish_weights(tmp_path, b"current")
    pointer = tmp_path.resolve() / CURRENT_FILE
    old_pointer = pointer.read_bytes()
    replace = Path.replace

    def fail_before_replace(staged: Path, destination: Path) -> Path:
        if destination == pointer:
            raise OSError("pointer replacement failed")
        return replace(staged, destination)

    monkeypatch.setattr(Path, "replace", fail_before_replace)
    with pytest.raises(OSError, match="pointer replacement failed"):
        _publish_weights(tmp_path, b"unpublished")

    assert pointer.read_bytes() == old_pointer
    assert set((tmp_path.resolve() / GENERATIONS_DIR).iterdir()) == {previous, current}
    assert (previous / "weights.bin").read_bytes() == b"previous"
    assert read_generation(tmp_path.resolve(), ("weights.bin",)) == (
        current,
        {"weights.bin": b"current"},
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
    _publish_weights(tmp_path, b"weights")
    with pytest.raises(ArtifactError, match="invalid requested artifact filename"):
        read_generation(tmp_path, (name,))


def test_generation_pointer_rejects_more_than_two_entries(tmp_path: Path) -> None:
    (tmp_path / "current.json").write_text(
        json.dumps({"generations": ["a" * 32, "b" * 32, "c" * 32]}), encoding="utf-8"
    )
    with pytest.raises(ArtifactError, match="invalid generation pointer"):
        current_generations(tmp_path)
