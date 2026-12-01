"""Small, local datasets for pipeline smoke tests."""

from collections.abc import Callable
from pathlib import Path

import pytest

from baulens.data.synthetic import make_synthetic_cracks


@pytest.fixture
def tiny_crack_images(tmp_path: Path) -> Path:
    """Create 16 cracked and 16 intact synthetic 64-by-64 RGB images."""
    return make_synthetic_cracks(tmp_path / "cracks", per_class=16, image_size=64, seed=42)


@pytest.fixture
def link_directory() -> Callable[[Path, Path], None]:
    """Create a symlink, or a junction on Windows when symlinks are unavailable."""

    def link(path: Path, target: Path) -> None:
        try:
            path.symlink_to(target, target_is_directory=True)
        except OSError:
            try:
                import _winapi

                _winapi.CreateJunction(str(target), str(path))  # type: ignore[attr-defined]
            except (ImportError, OSError):
                pytest.skip("directory symlinks and junctions are unavailable")

    return link
