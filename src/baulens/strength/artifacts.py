"""Strength artifact names, run identity and compatibility with earlier fits."""

import json
from hashlib import sha256
from pathlib import Path, PureWindowsPath

from baulens.artifacts import (
    MANIFEST_FILE,
    ArtifactError,
    NoPublishedGenerationError,
    publish_generation,
    read_generation,
    read_verified_files,
)
from baulens.config import StrengthConfig

MODEL_PATH = "pipeline.joblib"
METADATA_PATH = "metadata.json"
CV_SUMMARY_PATH = "cv_summary.json"
CV_FOLDS_PATH = "cv_folds.csv"
FIT_FILES = (MODEL_PATH, METADATA_PATH, CV_SUMMARY_PATH, CV_FOLDS_PATH)


def run_identity(config: StrengthConfig, data_path: Path) -> tuple[str, str]:
    data_sha256 = sha256(data_path.read_bytes()).hexdigest()
    # Canonicalise separators so checkout-relative YAML paths hash the same on Windows and Linux.
    settings = config.model_dump()
    config_json = json.dumps(
        {
            key: str(PureWindowsPath(value)) if isinstance(value, Path) else value
            for key, value in settings.items()
        },
        sort_keys=True,
    )
    version = sha256(f"{config_json}\n{data_sha256}".encode()).hexdigest()[:12]
    return version, data_sha256


def publish_fit(staging: Path, model_dir: Path) -> None:
    """Publish a complete generation before switching the reader's pointer."""
    publish_generation(staging, model_dir, required=FIT_FILES)


def read_fit_files(model_dir: Path, paths: tuple[str, ...]) -> dict[str, bytes]:
    """Verify files from one published generation, or an existing pre-generation fit."""
    try:
        try:
            _, files = read_generation(model_dir, paths)
            return files
        except NoPublishedGenerationError:
            return _read_legacy_fit(model_dir, paths)
    except (ArtifactError, OSError) as error:
        raise ValueError(
            "Fitted artifact files do not match the manifest. Run strength train again"
        ) from error


def _read_legacy_fit(model_dir: Path, paths: tuple[str, ...]) -> dict[str, bytes]:
    if not set(paths).issubset(FIT_FILES):
        raise ArtifactError("invalid requested strength artifact filename")
    locations = {}
    for name in paths:
        if name in (MODEL_PATH, METADATA_PATH):
            locations[f"model/{name}"] = model_dir / name
        else:
            locations[name] = model_dir.parent / name
    files = read_verified_files(model_dir / MANIFEST_FILE, locations)
    return {path.name: files[key] for key, path in locations.items()}
