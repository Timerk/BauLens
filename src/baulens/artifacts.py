"""Immutable model generations behind a single atomically replaced pointer.

Layout below a model directory::

    model/
      current.json              {"generations": ["<newest id>", "<previous id>"]}
      generations/<id>/         immutable once published
        manifest.json           SHA-256 of every other file in the generation
        ...                     weights, graphs, metadata

A writer prepares all files in a staging directory inside ``model/``, then
:func:`publish_generation` writes the manifest, renames the staging directory to
``generations/<id>`` and replaces ``current.json`` with ``os.replace`` semantics
(``Path.replace``). Readers use a single generation per attempt and verify requested files
against its manifest. A crash before the pointer switch leaves the
previous generation current. A crash after it leaves a complete new one. The writer prunes
unreferenced generations before and after the switch. By default the newest two stay so that
a reader holding the previous pointer can finish. A reader whose snapshot was pruned retries
with the new pointer.
"""

import json
import re
import shutil
import stat
import tempfile
from collections.abc import Iterator, Mapping, Sequence, Set
from contextlib import contextmanager, suppress
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from filelock import FileLock

CURRENT_FILE = "current.json"
MANIFEST_FILE = "manifest.json"
GENERATIONS_DIR = "generations"
MAX_GENERATIONS = 2


class ArtifactError(RuntimeError):
    """No valid published generation, or its files do not match their manifest."""


class NoPublishedGenerationError(ArtifactError):
    """The model directory does not have a generation pointer yet."""


def generation_lock(model_dir: Path) -> FileLock:
    """Serialize changes to the generation pointer and its directories."""
    return FileLock(str(model_dir.resolve() / ".generations.lock"), timeout=300)


@contextmanager
def atomic_file(destination: Path) -> Iterator[Path]:
    """Stage a file beside its destination and replace the destination on success."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent, suffix=destination.suffix, delete=False
    ) as handle:
        staged = Path(handle.name)
    try:
        yield staged
        staged.replace(destination)
    finally:
        staged.unlink(missing_ok=True)


def write_json_atomic(destination: Path, content: object) -> None:
    """Write strict JSON (no NaN) and replace the destination atomically."""
    data = json.dumps(content, indent=2, allow_nan=False) + "\n"
    with atomic_file(destination) as staged:
        staged.write_text(data, encoding="utf-8")


@contextmanager
def staging_directory(model_dir: Path) -> Iterator[Path]:
    """A fresh directory inside ``model_dir``; removed again unless it was published."""
    model_dir.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=model_dir))
    try:
        yield staging
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _is_generation_id(name: object) -> bool:
    return isinstance(name, str) and re.fullmatch(r"[0-9a-f]{32}", name) is not None


def is_safe_artifact_name(name: str) -> bool:
    """Check for a flat filename portable across POSIX and Windows."""
    return (
        re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}", name) is not None
        and not name.endswith(".")
        and re.fullmatch(r"CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9]", name.split(".")[0].upper()) is None
    )


def _is_link(path: Path) -> bool:
    return path.is_symlink() or path.is_junction()


def _read_regular_file(path: Path) -> bytes:
    if _is_link(path) or not stat.S_ISREG(path.stat().st_mode):
        raise ArtifactError(f"unsafe artifact file {path}")
    return path.read_bytes()


def current_generations(model_dir: Path) -> list[str]:
    """Generation ids from the pointer, newest first; empty if nothing was published."""
    path = model_dir / CURRENT_FILE
    try:
        pointer = json.loads(_read_regular_file(path))
    except FileNotFoundError:
        return []
    except (OSError, ValueError) as error:
        raise ArtifactError(f"unreadable generation pointer in {path}") from error
    ids = pointer.get("generations") if isinstance(pointer, dict) else None
    if (
        not isinstance(ids, list)
        or not 1 <= len(ids) <= MAX_GENERATIONS
        or not all(_is_generation_id(item) for item in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ArtifactError(f"invalid generation pointer in {path}")
    return list(ids)


def generation_directory(model_dir: Path, generation_id: str) -> Path:
    """Locate a generation without following links at either directory level."""
    if not _is_generation_id(generation_id):
        raise ArtifactError(f"invalid generation ID: {generation_id}")
    generations = model_dir / GENERATIONS_DIR
    if _is_link(generations):
        raise ArtifactError(f"unsafe generations directory {generations}")
    directory = generations / generation_id
    if _is_link(directory):
        raise ArtifactError(f"unsafe generation directory {directory}")
    return directory


def publish_generation(
    staging: Path,
    model_dir: Path,
    keep: int = MAX_GENERATIONS,
    *,
    expected_current: str | None = None,
    required: Sequence[str] = (),
) -> Path:
    """Checksum the staged files, publish them as a new generation and switch the pointer."""
    if not 1 <= keep <= MAX_GENERATIONS:
        raise ArtifactError(f"keep must be between 1 and {MAX_GENERATIONS}")
    if _is_link(staging):
        raise ArtifactError(f"unsafe staging directory {staging}")
    model_dir = model_dir.resolve()
    staging = staging.resolve()
    if staging.parent != model_dir:
        raise ArtifactError("staging directory must be inside the model directory")
    files = sorted(p.name for p in staging.iterdir() if p.name != MANIFEST_FILE)
    if not files:
        raise ArtifactError("nothing staged to publish")
    if missing := set(required).difference(files):
        raise ArtifactError(f"missing staged files: {', '.join(sorted(missing))}")
    folded = {name.casefold() for name in files}
    if (
        not all(map(is_safe_artifact_name, files))
        or len(folded) != len(files)
        or MANIFEST_FILE in folded
    ):
        raise ArtifactError(f"unsafe staged filenames in {staging}")
    checksums = {name: sha256(_read_regular_file(staging / name)).hexdigest() for name in files}
    write_json_atomic(staging / MANIFEST_FILE, checksums)
    with generation_lock(model_dir):
        return _publish_locked(staging, model_dir, keep, expected_current)


def _publish_locked(
    staging: Path, model_dir: Path, keep: int, expected_current: str | None
) -> Path:
    previous = current_generations(model_dir)
    generation = uuid4().hex
    destination = generation_directory(model_dir, generation)
    generations = destination.parent
    generations.mkdir(exist_ok=True)
    _prune_generations(generations, previous)
    if expected_current is not None and previous[:1] != [expected_current]:
        raise ArtifactError("the current generation changed during export; rerun export")

    retained = [generation, *previous[: keep - 1]]
    try:
        staging.rename(destination)
        write_json_atomic(model_dir / CURRENT_FILE, {"generations": retained})
        _prune_generations(generations, retained)
    except BaseException:
        # Either operation may have succeeded before the exception. Only prune against
        # the pointer on disk, which may already reference the new directory.
        with suppress(ArtifactError, OSError):
            _prune_generations(generations, current_generations(model_dir))
        raise
    return destination


def _prune_generations(generations: Path, retained: Sequence[str]) -> None:
    for old in generations.iterdir():
        if (
            _is_generation_id(old.name)
            and old.name not in retained
            and not _is_link(old)
            and old.is_dir()
        ):
            shutil.rmtree(old, ignore_errors=True)


def read_generation(
    model_dir: Path, names: Sequence[str], optional: Sequence[str] = ()
) -> tuple[Path, dict[str, bytes]]:
    """Return verified bytes of ``names`` from a single generation.

    On a missing file, retry only if a new generation has become current.
    Return ``optional`` files when they are listed in the generation's manifest.
    """
    ids = current_generations(model_dir)
    if not ids:
        raise NoPublishedGenerationError(f"no published model generation in {model_dir}")
    requested = (*names, *optional)
    if any(
        not is_safe_artifact_name(name) or name.casefold() == MANIFEST_FILE for name in requested
    ):
        raise ArtifactError("invalid requested artifact filename")
    optional_only = set(optional).difference(names)
    while True:
        directory = generation_directory(model_dir, ids[0])
        paths = {name: directory / name for name in requested}
        try:
            return directory, read_verified_files(directory / MANIFEST_FILE, paths, optional_only)
        except ArtifactError as error:
            if not isinstance(error.__cause__, FileNotFoundError):
                raise
            latest = current_generations(model_dir)
            if not latest or latest[0] == ids[0]:
                raise
            ids = latest


def read_verified_files(
    manifest: Path, paths: Mapping[str, Path], optional: Set[str] = frozenset()
) -> dict[str, bytes]:
    """Read caller-supplied paths, keyed by their names in the checksum manifest."""
    try:
        checksums = json.loads(_read_regular_file(manifest))
    except (OSError, ValueError) as error:
        raise ArtifactError(f"unreadable manifest in {manifest.parent}") from error
    if not isinstance(checksums, dict):
        raise ArtifactError(f"invalid manifest in {manifest.parent}")
    files: dict[str, bytes] = {}
    for name, path in paths.items():
        if name in optional and name not in checksums:
            continue
        try:
            content = _read_regular_file(path)
        except OSError as error:
            raise ArtifactError(f"cannot read {name} in {manifest.parent}") from error
        if sha256(content).hexdigest() != checksums.get(name):
            raise ArtifactError(f"{name} in {manifest.parent} does not match its manifest")
        files[name] = content
    return files
