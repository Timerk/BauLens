"""Paths shared by the CLI and pipeline modules."""

from pathlib import Path, PurePosixPath, PureWindowsPath

_CHECKOUT = Path(__file__).resolve().parents[2]
_CWD = Path.cwd()
PROJECT_ROOT = next(
    (path for path in (_CHECKOUT, _CWD, *_CWD.parents) if (path / "configs").is_dir()),
    _CWD,
)
CONFIG_DIR = PROJECT_ROOT / "configs"
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
FIGURES_DIR = PROJECT_ROOT / "docs" / "figures"


def project_path(path: Path) -> Path:
    """Resolve a config path relative to the checkout, preserving absolute paths."""
    return PROJECT_ROOT / path


def portable_config(settings: dict[str, object]) -> dict[str, object]:
    """Make recorded config paths project-relative and redact paths outside the checkout."""
    return {key: _portable_value(value) for key, value in settings.items()}


def _portable_value(value: object) -> object:
    if isinstance(value, dict):
        return portable_config(value)
    if isinstance(value, list):
        return [_portable_value(item) for item in value]
    is_path = isinstance(value, Path)
    if is_path:
        value = str(value)
    if not isinstance(value, str):
        return value

    windows = PureWindowsPath(value)
    if windows.drive or ("\\" in value and not value.startswith("/")):
        path: PurePosixPath | PureWindowsPath = windows
        root: PurePosixPath | PureWindowsPath = PureWindowsPath(PROJECT_ROOT)
    else:
        path = PurePosixPath(value)
        root = PurePosixPath(PROJECT_ROOT.as_posix())
    if not path.anchor:
        return path.as_posix() if is_path else value
    if not path.is_relative_to(root):
        return None
    relative = path.relative_to(root)
    return None if ".." in relative.parts else relative.as_posix()
