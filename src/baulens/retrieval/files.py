"""File writes that never leave a recording half-written.

:func:`write_text_atomic` replaces one file. :func:`commit_files` replaces several files as
one transaction: every new file is staged next to its target first, the targets are backed
up, and if any step fails the originals are restored and new files removed, so a failed run
leaves every file byte-identical.
"""

import shutil
from collections.abc import Mapping
from pathlib import Path
from tempfile import NamedTemporaryFile


def _stage(path: Path, text: str, suffix: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        "w",
        encoding="utf-8",
        newline="\n",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=suffix,
        delete=False,
    ) as handle:
        handle.write(text)
        return Path(handle.name)


def _move(source: Path, target: Path) -> None:
    """Rename ``source`` onto ``target`` (one atomic step per file)."""
    source.replace(target)


def write_text_atomic(path: Path, text: str) -> None:
    """Write ``text`` to a temporary file next to ``path`` and rename it into place."""
    temporary = _stage(path, text, ".tmp")
    try:
        _move(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def commit_files(files: Mapping[Path, str]) -> None:
    """Replace every file in ``files`` with its new text, all or nothing."""
    staged: dict[Path, Path] = {}
    backups: dict[Path, Path] = {}
    created: list[Path] = []
    try:
        for path, text in files.items():
            staged[path] = _stage(path, text, ".new")
        for path in files:
            if path.exists():
                backup = _stage(path, "", ".bak")
                shutil.copyfile(path, backup)
                backups[path] = backup
        for path, temporary in staged.items():
            existed = path.exists()
            _move(temporary, path)
            if not existed:
                created.append(path)
    except BaseException:
        for path, backup in backups.items():
            shutil.copyfile(backup, path)
        for path in created:
            path.unlink(missing_ok=True)
        raise
    finally:
        for leftover in [*staged.values(), *backups.values()]:
            leftover.unlink(missing_ok=True)
