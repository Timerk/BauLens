"""Offline checks for the bundle format and verified publication."""

import json
import stat
from functools import partial
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import httpx
import pytest
from typer.testing import CliRunner

from baulens import models, models_cli
from baulens.cli import app
from baulens.config import load_config
from baulens.models import BundleError, ReleaseManifest, fetch_models, pack_models
from baulens.strength.artifacts import (
    CV_FOLDS_PATH,
    CV_SUMMARY_PATH,
    METADATA_PATH,
    MODEL_PATH,
    publish_fit,
    write_json,
)


@pytest.fixture
def strength_generation(tmp_path: Path) -> Path:
    model_dir = tmp_path / "trained" / "strength" / "model"
    staging = model_dir / ".staging"
    staging.mkdir(parents=True)
    weights = b"example weights without a serialized model"
    (staging / MODEL_PATH).write_bytes(weights)
    (staging / CV_FOLDS_PATH).write_text("cv fold fixture", encoding="utf-8")
    identity = {
        "model_version": "test-version",
        "fitted_artifact_sha256": sha256(weights).hexdigest(),
    }
    write_json(staging / CV_SUMMARY_PATH, identity)
    write_json(
        staging / METADATA_PATH,
        {**identity, "model_name": "test-model", "data_sha256": "a" * 64},
    )
    publish_fit(staging, model_dir)
    return next((model_dir / "generations").iterdir())


def test_pack_is_reproducible_and_writes_release_manifest(
    strength_generation: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "trained"
    (first,) = pack_models(("strength",), tmp_path / "first", artifacts_dir=source)
    monkeypatch.setattr(models_cli, "pack_models", partial(pack_models, artifacts_dir=source))
    out = tmp_path / "second"
    result = CliRunner().invoke(
        app,
        ["models", "pack", "--module", "strength", "--out", str(out), "--write-manifest", "v0.1.0"],
    )
    assert result.exit_code == 0, result.exception or result.output
    second = out / first.name
    digest = sha256(first.read_bytes()).hexdigest()
    assert sha256(second.read_bytes()).hexdigest() == digest
    assert (out / "SHA256SUMS").read_text(encoding="utf-8") == f"{digest}  {second.name}\n"
    release = load_config(out / "models.yaml", ReleaseManifest)
    entry = next(
        item for item in release.bundles if item.tag == "v0.1.0" and item.module == "strength"
    )
    assert (entry.generation_id, entry.asset, entry.sha256) == (
        strength_generation.name,
        second.name,
        digest,
    )
    metadata = json.loads(second.with_suffix(".json").read_bytes())
    assert metadata["data_checksum"] == "a" * 64
    assert metadata["split_checksum"] is None
    assert metadata["created_at"] is None
    with ZipFile(second) as archive:
        assert archive.namelist() == sorted(archive.namelist())
        assert metadata == json.loads(archive.read("bundle.json"))
        assert metadata["files"] == {
            path.name: sha256(path.read_bytes()).hexdigest()
            for path in strength_generation.iterdir()
        }


def test_pack_refuses_corrupt_current_generation(strength_generation: Path, tmp_path: Path) -> None:
    (strength_generation / MODEL_PATH).write_bytes(b"modified weights")
    out = tmp_path / "bundles"
    with pytest.raises(BundleError, match=r"SHA-256 mismatch for pipeline\.joblib"):
        pack_models(("strength",), out, artifacts_dir=tmp_path / "trained")
    assert not list(out.glob("*.zip"))


def test_fetch_release_is_idempotent_and_rejects_bad_archive_digest(
    strength_generation: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "bundles"
    (archive,) = pack_models(
        ("strength",), out, artifacts_dir=tmp_path / "trained", write_manifest="v0.1.1"
    )
    archive_bytes = archive.read_bytes()
    tag = "v0.1.1"
    release_url = f"https://github.com/Timerk/BauLens/releases/download/{tag}/{archive.name}"
    payload = archive_bytes

    def respond(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == release_url
        return httpx.Response(200, content=payload)

    install = tmp_path / "installed"
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        fetch = partial(
            fetch_models,
            ("strength",),
            tag=tag,
            artifacts_dir=install,
            manifest_path=out / "models.yaml",
            client=client,
        )
        (installed,) = fetch()
        assert installed.name == strength_generation.name
        pointer = installed.parent.parent / "current.json"
        before = pointer.read_bytes()

        def unexpected_write(*args: object) -> None:
            pytest.fail("fetching an installed current generation must leave its pointer untouched")

        monkeypatch.setattr(models, "write_json_atomic", unexpected_write)
        assert fetch() == [installed]
        payload = b"unexpected download contents"
        with pytest.raises(BundleError, match="SHA-256 mismatch for archive"):
            fetch()
        assert pointer.read_bytes() == before
        assert list(installed.parent.iterdir()) == [installed]


@pytest.mark.parametrize("name", ["../escape", "/absolute", "C:\\escape", "symlink"])
def test_fetch_rejects_unsafe_archive(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = tmp_path / "unsafe.zip"
    entry = ZipInfo(name)
    if name == "symlink":
        entry.create_system = 3
        entry.external_attr = (stat.S_IFLNK | 0o777) << 16
    with ZipFile(archive, "w") as package:
        package.writestr("bundle.json", b"{}")
        package.writestr(entry, b"payload")
    (tmp_path / "SHA256SUMS").write_text(
        f"{sha256(archive.read_bytes()).hexdigest()}  {archive.name}\n", encoding="utf-8"
    )
    install = tmp_path / "installed"
    monkeypatch.setattr(models_cli, "fetch_models", partial(fetch_models, artifacts_dir=install))
    result = CliRunner().invoke(app, ["models", "fetch", "--from", str(archive)])
    assert result.exit_code == 1
    assert "unsafe archive entry" in result.stderr
    assert list(install.iterdir()) == []
    assert not (tmp_path / "escape").exists()


def test_fetch_rechecks_generation_hashes(strength_generation: Path, tmp_path: Path) -> None:
    out = tmp_path / "bundles"
    (archive,) = pack_models(("strength",), out, artifacts_dir=tmp_path / "trained")
    tampered = out / "tampered.zip"
    with ZipFile(archive) as original, ZipFile(tampered, "w") as changed:
        for name in original.namelist():
            content = b"tampered" if name == MODEL_PATH else original.read(name)
            changed.writestr(name, content)
    (out / "SHA256SUMS").write_text(
        f"{sha256(tampered.read_bytes()).hexdigest()}  {tampered.name}\n", encoding="utf-8"
    )
    with pytest.raises(BundleError, match=r"SHA-256 mismatch for pipeline\.joblib"):
        fetch_models(("strength",), source=tampered, artifacts_dir=tmp_path / "installed")
    assert not list((tmp_path / "installed").glob("*/model/current.json"))


def test_fetch_limits_uncompressed_size(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    archive = tmp_path / "oversized.zip"
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as package:
        package.writestr("bundle.json", b"{}")
        package.writestr(MODEL_PATH, b"0" * 4096)
    (tmp_path / "SHA256SUMS").write_text(
        f"{sha256(archive.read_bytes()).hexdigest()}  {archive.name}\n", encoding="utf-8"
    )
    monkeypatch.setattr(models, "MAX_BUNDLE_BYTES", 2048)
    install = tmp_path / "installed"
    with pytest.raises(BundleError, match="extraction size or file count limit"):
        fetch_models(("strength",), source=archive, artifacts_dir=install)
    assert list(install.iterdir()) == []


def test_offline_local_pack_and_released_asset_use_their_own_checksums(
    strength_generation: Path, tmp_path: Path
) -> None:
    out = tmp_path / "bundles"
    (archive,) = pack_models(
        ("strength",), out, artifacts_dir=tmp_path / "trained", write_manifest="v0.1.0"
    )
    manifest = out / "models.yaml"
    valid = sha256(archive.read_bytes()).hexdigest()
    manifest.write_text(
        manifest.read_text(encoding="utf-8").replace(valid, "b" * 64), encoding="utf-8"
    )
    fetch = partial(
        fetch_models,
        ("strength",),
        source=archive,
        manifest_path=manifest,
        artifacts_dir=tmp_path / "installed",
    )
    with pytest.raises(BundleError, match="SHA-256 mismatch for archive"):
        fetch(tag="v0.1.0")
    (installed,) = fetch()
    assert installed.name == strength_generation.name
