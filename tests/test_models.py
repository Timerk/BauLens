"""Offline checks for the bundle format and verified publication."""

import asyncio
import json
import pickle
import stat
from collections.abc import AsyncIterator, Callable
from functools import partial
from hashlib import sha256
from pathlib import Path
from struct import pack
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo
from zlib import crc32

import httpx
import onnx
import pytest
from typer.testing import CliRunner

from baulens import models, models_cli
from baulens.artifacts import MANIFEST_FILE
from baulens.artifacts import write_json_atomic as write_json
from baulens.cli import app
from baulens.config import load_config
from baulens.models import BundleError, ReleaseManifest, fetch_models, pack_models
from baulens.strength.artifacts import (
    CV_FOLDS_PATH,
    CV_SUMMARY_PATH,
    METADATA_PATH,
    MODEL_PATH,
    publish_fit,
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


def _write_sums(archive: Path) -> None:
    archive.with_name("SHA256SUMS").write_text(
        f"{sha256(archive.read_bytes()).hexdigest()}  {archive.name}\n", encoding="utf-8"
    )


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


def test_pack_refuses_linked_generations_directory(
    strength_generation: Path, tmp_path: Path, link_directory: Callable[[Path, Path], None]
) -> None:
    generations = strength_generation.parent
    outside = generations.rename(tmp_path / "outside")
    link_directory(generations, outside)
    out = tmp_path / "bundles"

    with pytest.raises(BundleError, match="unsafe generations directory"):
        pack_models(("strength",), out, artifacts_dir=tmp_path / "trained")

    assert not list(out.glob("*.zip"))


def _assert_pack_refuses_path(
    strength_generation: Path, tmp_path: Path, filename: str, content: bytes
) -> None:
    (strength_generation / filename).write_bytes(content)
    manifest_file = strength_generation / MANIFEST_FILE
    manifest = json.loads(manifest_file.read_bytes())
    manifest[filename] = sha256(content).hexdigest()
    write_json(manifest_file, manifest)

    out = tmp_path / "bundles"
    with pytest.raises(BundleError, match=rf"absolute local path in {filename}.*re-export"):
        pack_models(("strength",), out, artifacts_dir=tmp_path / "trained")
    assert not list(out.glob("*.zip"))


@pytest.mark.parametrize(
    ("filename", "content"),
    [
        ("notes.txt", rb"export from D:\work\project"),
        ("notes.txt", b"export from Z:/work/project"),
        ("notes.txt", rb"export from \Users\example\project"),
        ("notes.txt", b"export from /home/example/project"),
        ("notes.txt", "from /Users/example/project".encode("utf-16")),
        ("notes.json", rb'{"config":{"\u002fhome\u002fexample":true}}'),
    ],
)
def test_pack_refuses_absolute_paths_in_generation_files(
    strength_generation: Path, tmp_path: Path, filename: str, content: bytes
) -> None:
    _assert_pack_refuses_path(strength_generation, tmp_path, filename, content)


def test_pack_reads_nested_onnx_strings(strength_generation: Path, tmp_path: Path) -> None:
    constant = onnx.helper.make_node("Constant", [], ["output"], value_string=b"/home/example/path")
    nested = onnx.helper.make_graph([constant], "nested", [], [])
    conditional = onnx.helper.make_node("If", ["condition"], ["output"], then_branch=nested)
    graph = onnx.helper.make_graph([conditional], "outer", [], [])
    content = onnx.helper.make_model(graph).SerializeToString()
    _assert_pack_refuses_path(strength_generation, tmp_path, "extra.onnx", content)


def test_pack_reads_strings_in_torch_archive(strength_generation: Path, tmp_path: Path) -> None:
    archive_path = tmp_path / "checkpoint.pt"
    with ZipFile(archive_path, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("archive/data.pkl", pickle.dumps({"source": r"D:\code\checkpoint"}))
    _assert_pack_refuses_path(
        strength_generation, tmp_path, archive_path.name, archive_path.read_bytes()
    )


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
        return httpx.Response(200, stream=httpx.ByteStream(payload))

    install = tmp_path / "installed"
    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    try:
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
    finally:
        asyncio.run(client.aclose())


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
    _write_sums(archive)
    install = tmp_path / "installed"
    monkeypatch.setattr(models_cli, "fetch_models", partial(fetch_models, artifacts_dir=install))
    result = CliRunner().invoke(
        app, ["models", "fetch", "--trust-local-bundle", "--from", str(archive)]
    )
    assert result.exit_code == 1
    assert "deserialized with joblib" in result.stderr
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
    _write_sums(tampered)
    with pytest.raises(BundleError, match=r"SHA-256 mismatch for pipeline\.joblib"):
        fetch_models(
            ("strength",),
            source=tampered,
            trust_local_bundle=True,
            artifacts_dir=tmp_path / "installed",
        )
    assert not list((tmp_path / "installed").glob("*/model/current.json"))


@pytest.mark.parametrize("compressed", [False, True])
def test_fetch_rejects_large_files_and_compression(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, compressed: bool
) -> None:
    archive = tmp_path / "oversized.zip"
    with ZipFile(archive, "w") as package:
        package.writestr("bundle.json", b"{}")
        package.writestr(
            MODEL_PATH, b"0" * 4096, compress_type=ZIP_DEFLATED if compressed else None
        )
    _write_sums(archive)
    monkeypatch.setattr(models, "MAX_FILE_BYTES", 2048)
    install = tmp_path / "installed"
    message = "unsafe archive entry" if compressed else "exceeds the per-file size limit"
    with pytest.raises(BundleError, match=message):
        fetch_models(("strength",), source=archive, trust_local_bundle=True, artifacts_dir=install)
    assert list(install.iterdir()) == []


def test_offline_release_requires_committed_digest_and_generation(
    strength_generation: Path, tmp_path: Path
) -> None:
    out = tmp_path / "bundles"
    (archive,) = pack_models(
        ("strength",), out, artifacts_dir=tmp_path / "trained", write_manifest="v0.1.0"
    )
    manifest = out / "models.yaml"
    release_yaml = manifest.read_text(encoding="utf-8")
    valid = sha256(archive.read_bytes()).hexdigest()
    fetch = partial(
        fetch_models,
        ("strength",),
        source=archive,
        manifest_path=manifest,
        artifacts_dir=tmp_path / "installed",
    )
    manifest.write_text(release_yaml.replace(valid, "b" * 64), encoding="utf-8")
    for tag in (None, "v0.1.0"):
        with pytest.raises(BundleError, match="SHA-256 mismatch for archive"):
            fetch(tag=tag)
    manifest.write_text(release_yaml.replace(strength_generation.name, "b" * 32), encoding="utf-8")
    with pytest.raises(BundleError, match="generation ID does not match"):
        fetch()
    manifest.write_text(
        release_yaml.replace(valid, "TODO-to-fill-at-release").replace(
            strength_generation.name, "TODO-to-fill-at-release"
        ),
        encoding="utf-8",
    )
    with pytest.raises(BundleError, match="pending publication"):
        fetch()
    renamed = archive.with_name("unlisted.zip")
    renamed.write_bytes(archive.read_bytes())
    _write_sums(renamed)
    with pytest.raises(BundleError, match="is not listed"):
        fetch(source=renamed)
    (installed,) = fetch(source=renamed, trust_local_bundle=True)
    assert installed.name == strength_generation.name

    manifest.write_text(release_yaml, encoding="utf-8")
    (out / "SHA256SUMS").write_text("irrelevant to release verification", encoding="utf-8")
    (installed,) = fetch()
    assert installed.name == strength_generation.name


def test_fetch_rejects_zip_unicode_path_extra(tmp_path: Path) -> None:
    archive = tmp_path / "ambiguous.zip"
    entry = ZipInfo("original.txt")
    alternate_name = b"alternate.txt"
    entry.extra = pack("<HHBI", 0x7075, 5 + len(alternate_name), 1, crc32(b"original.txt"))
    entry.extra += alternate_name
    with ZipFile(archive, "w") as package:
        package.writestr("bundle.json", b"{}")
        package.writestr(entry, b"payload")
    _write_sums(archive)
    install = tmp_path / "installed"
    with pytest.raises(BundleError, match="unsafe archive entry"):
        fetch_models(("strength",), source=archive, trust_local_bundle=True, artifacts_dir=install)
    assert list(install.iterdir()) == []


@pytest.mark.parametrize("size_limit", [True, False])
def test_zip_directory_is_bounded_before_zipfile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, size_limit: bool
) -> None:
    archive = tmp_path / "directory.zip"
    with ZipFile(archive, "w") as package:
        package.writestr("bundle.json", b"{}")
        package.writestr("metadata.json", b"{}")
    if size_limit:
        monkeypatch.setattr(models, "MAX_CENTRAL_DIRECTORY_BYTES", 50)
        message = "central directory exceeds"
    else:
        contents = archive.read_bytes()
        # Both EOCD count fields claim one record, but two are present.
        archive.write_bytes(contents[:-14] + pack("<HH", 1, 1) + contents[-10:])
        message = "does not match its declared record count"
    _write_sums(archive)

    def unexpected_zipfile(*args: object) -> None:
        pytest.fail("ZipFile should only open after the central directory preflight")

    monkeypatch.setattr(models, "ZipFile", unexpected_zipfile)
    with pytest.raises(BundleError, match=message):
        fetch_models(
            ("strength",),
            source=archive,
            trust_local_bundle=True,
            artifacts_dir=tmp_path / "installed",
        )


def _mock_download(path: Path, respond: Callable[[httpx.Request], httpx.Response]) -> None:
    async def download() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            await models._download_release(httpx.URL("https://github.com/asset"), path, client)

    asyncio.run(download())


def test_download_checks_redirects_and_closes_their_bodies_unread(tmp_path: Path) -> None:
    class RedirectBody(httpx.AsyncByteStream):
        closed = False
        read = False

        async def __aiter__(self) -> AsyncIterator[bytes]:
            self.read = True
            yield b"redirect body must not be read"

        async def aclose(self) -> None:
            self.closed = True

    bodies: list[RedirectBody] = []
    seen: list[str] = []
    hosts = ["github.com", "objects.githubusercontent.com", "release-assets.githubusercontent.com"]

    def respond(request: httpx.Request) -> httpx.Response:
        assert all(body.closed for body in bodies)
        assert request.headers["Accept-Encoding"] == "identity"
        seen.append(request.url.host)
        if len(seen) == len(hosts):
            return httpx.Response(200, stream=httpx.ByteStream(b"asset"))
        body = RedirectBody()
        bodies.append(body)
        return httpx.Response(
            302, headers={"Location": f"https://{hosts[len(seen)]}/asset"}, stream=body
        )

    archive = tmp_path / "download.zip"
    _mock_download(archive, respond)
    assert seen == hosts
    assert not any(body.read for body in bodies)
    assert archive.read_bytes() == b"asset"


@pytest.mark.parametrize(
    ("location", "requests", "message"),
    [
        ("http://github.com/asset", 1, "allowed GitHub HTTPS hosts"),
        ("https://example.org/asset", 1, "allowed GitHub HTTPS hosts"),
        ("https://github.com:444/asset", 1, "allowed GitHub HTTPS hosts"),
        ("/asset", models.MAX_REDIRECTS + 1, "redirect limit"),
    ],
)
def test_download_rejects_disallowed_redirects(
    tmp_path: Path, location: str, requests: int, message: str
) -> None:
    seen = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal seen
        seen += 1
        assert request.url == httpx.URL("https://github.com/asset")
        return httpx.Response(302, headers={"Location": location}, stream=httpx.ByteStream(b""))

    archive = tmp_path / "download.zip"
    with pytest.raises(BundleError, match=message):
        _mock_download(archive, respond)
    assert seen == requests
    assert not archive.exists()


def test_download_limits_final_body(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(models, "MAX_BUNDLE_BYTES", 4)
    archive = tmp_path / "download.zip"
    with pytest.raises(BundleError, match="archive exceeds the size limit"):
        _mock_download(
            archive, lambda request: httpx.Response(200, stream=httpx.ByteStream(b"12345"))
        )
    assert archive.stat().st_size <= 4


def test_download_deadline_interrupts_stalled_body(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class StalledBody(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b"first chunk"
            await asyncio.Event().wait()

        async def aclose(self) -> None:
            self.closed = True

    monkeypatch.setattr(models, "DOWNLOAD_DEADLINE_SECONDS", 0.25)
    body = StalledBody()
    archive = tmp_path / "download.zip"
    with pytest.raises(TimeoutError):
        _mock_download(archive, lambda request: httpx.Response(200, stream=body))
    assert body.closed


@pytest.mark.parametrize("linked", ["module", "model"])
def test_fetch_refuses_links_on_install_path(
    strength_generation: Path,
    tmp_path: Path,
    linked: str,
    link_directory: Callable[[Path, Path], None],
) -> None:
    (archive,) = pack_models(
        ("strength",), tmp_path / "bundles", artifacts_dir=tmp_path / "trained"
    )
    outside = tmp_path / "outside"
    outside.mkdir()
    install = tmp_path / "installed"
    module_dir = install / "strength"
    if linked == "module":
        install.mkdir()
        link_directory(module_dir, outside)
    else:
        module_dir.mkdir(parents=True)
        link_directory(module_dir / "model", outside)
    with pytest.raises(BundleError, match="through a link"):
        fetch_models(("strength",), source=archive, trust_local_bundle=True, artifacts_dir=install)
    assert not any(outside.iterdir())
