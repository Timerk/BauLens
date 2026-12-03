"""Commit a group of staged report files, with rollback on a replacement failure."""

import shutil
from collections.abc import Mapping
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory


def commit_publication(files: Mapping[Path, Path]) -> None:
    """Replace destinations only after every new file and backup is ready."""
    incoming: dict[Path, Path] = {}
    backups: dict[Path, Path] = {}
    replaced: list[Path] = []
    with ExitStack() as temporary:
        for target, source in files.items():
            target.parent.mkdir(parents=True, exist_ok=True)
            # Use the destination filesystem for the rename, including custom output paths.
            directory = Path(temporary.enter_context(TemporaryDirectory(dir=target.parent)))
            incoming[target] = directory / "incoming"
            shutil.copy2(source, incoming[target])
            if target.exists():
                backups[target] = directory / "original"
                shutil.copy2(target, backups[target])
        try:
            for target, source in incoming.items():
                source.replace(target)
                replaced.append(target)
        except BaseException:
            for target in reversed(replaced):
                if target in backups:
                    backups[target].replace(target)
                else:
                    target.unlink()
            raise
