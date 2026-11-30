"""Build and install checksum-verified bundles of immutable model generations."""

import asyncio
import json
import pickletools
import re
import shutil
import stat
from codecs import BOM_UTF16_BE, BOM_UTF16_LE
from collections.abc import Iterable
from contextlib import nullcontext, suppress
from hashlib import file_digest
from pathlib import Path
from struct import Struct
from tempfile import TemporaryDirectory
from typing import Annotated, BinaryIO, Literal, Self
from zipfile import ZIP_STORED, BadZipFile, ZipFile, ZipInfo, is_zipfile

import httpx
import yaml
from filelock import FileLock
from pydantic import BaseModel, ConfigDict, StringConstraints, TypeAdapter, model_validator

from baulens.artifacts import (
    CURRENT_FILE,
    GENERATIONS_DIR,
    MANIFEST_FILE,
    current_generations,
    generation_lock,
    staging_directory,
    write_json_atomic,
)
from baulens.config import load_config
from baulens.data.download import DOWNLOAD_TIMEOUT, Sha256, verify_checksum
from baulens.paths import ARTIFACTS_DIR, CONFIG_DIR
from baulens.strength.artifacts import CV_SUMMARY_PATH, FIT_FILES, METADATA_PATH, MODEL_PATH

type Module = Literal["strength", "cracks"]
type GenerationId = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{32}$")]
type ReleaseTag = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")]
type Unpublished = Literal["TODO-to-fill-at-release"]

MODULES: tuple[Module, ...] = ("strength", "cracks")
RELEASE_MANIFEST = CONFIG_DIR / "models.yaml"
RELEASE_URL = "https://github.com/Timerk/BauLens/releases/download"
BUNDLE_METADATA = "bundle.json"
SUMS_FILE = "SHA256SUMS"
MAX_BUNDLE_BYTES = 512 * 1024**2
MAX_FILE_BYTES = 256 * 1024**2
MAX_METADATA_BYTES = 1024**2
MAX_FILES = 64
MAX_CENTRAL_DIRECTORY_BYTES = 64 * 1024
CHUNK_BYTES = 1024**2
MAX_REDIRECTS = 5
DOWNLOAD_DEADLINE_SECONDS = 300.0
RELEASE_HOSTS = {
    "github.com",
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
}
# Standard ZIP end record and central directory header, with unused header fields skipped.
ZIP_END_RECORD = Struct("<4s4H2LH")
ZIP_DIRECTORY_HEADER = Struct("<4s24x3H12x")
CHECKSUMS = TypeAdapter(dict[str, Sha256])
TAG = TypeAdapter(ReleaseTag)
LOCAL_PATH = re.compile(
    r"(?<!\w)[a-z]:[\\/]|\\users\\|(?<![\w./-])(?:file://)?/(?:home|users)/", re.I
)


class BundleError(RuntimeError):
    """A model bundle could not be verified, packed or installed."""


def _asset_name(module: Module) -> str:
    return f"baulens-{module}.zip"


class PublishedBundle(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tag: ReleaseTag
    module: Module
    asset: str
    url: str
    sha256: Sha256 | Unpublished
    generation_id: GenerationId | Unpublished

    @model_validator(mode="after")
    def check_release(self) -> Self:
        if self.asset != _asset_name(self.module) or self.url != (
            f"{RELEASE_URL}/{self.tag}/{self.asset}"
        ):
            raise ValueError("bundle URL and asset must match the BauLens release tag and module")
        pending = "TODO-to-fill-at-release"
        if (self.sha256 == pending) != (self.generation_id == pending):
            raise ValueError("release SHA-256 and generation ID must be filled together")
        return self


class ReleaseManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    default_tag: ReleaseTag
    bundles: list[PublishedBundle]

    @model_validator(mode="after")
    def check_bundles(self) -> Self:
        keys = {(bundle.tag, bundle.module) for bundle in self.bundles}
        if len(keys) != len(self.bundles) or not any(tag == self.default_tag for tag, _ in keys):
            raise ValueError(
                "release manifest needs unique tag/module pairs and a valid default tag"
            )
        return self


class BundleManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    module: Module
    generation_id: GenerationId
    model_name: str
    model_version: str
    data_checksum: Sha256
    split_checksum: Sha256 | None
    created_at: str | None
    files: dict[str, Sha256]


def _read_metadata(path: Path) -> bytes:
    with path.open("rb") as source:
        data = source.read(MAX_METADATA_BYTES + 1)
    if len(data) > MAX_METADATA_BYTES:
        raise BundleError(f"{path.name} exceeds the metadata size limit")
    return data


def _safe_name(name: str) -> bool:
    # Flat names also exclude paths, alternate data streams and device names on Windows.
    return (
        re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}", name) is not None
        and not name.endswith(".")
        and re.fullmatch(r"CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9]", name.split(".")[0].upper()) is None
    )


def _regular_file(path: Path) -> bool:
    return not path.is_symlink() and path.is_file()


def _describe_generation(directory: Path, module: Module, generation_id: str) -> BundleManifest:
    """Check the full native manifest and derive the bundle metadata from verified files."""
    if directory.is_symlink() or directory.is_junction():
        raise BundleError(f"unsafe model generation directory {directory}")
    paths = list(directory.iterdir())
    names = {path.name for path in paths}
    if (
        len(paths) >= MAX_FILES
        or len({name.casefold() for name in names}) != len(names)
        or any(not _safe_name(path.name) or not _regular_file(path) for path in paths)
        or BUNDLE_METADATA in {name.casefold() for name in names}
    ):
        raise BundleError(f"unsafe files in {module} generation {generation_id}")
    sizes = [path.stat().st_size for path in paths]
    if any(size > MAX_FILE_BYTES for size in sizes):
        raise BundleError(f"{module} generation exceeds the per-file size limit")
    if sum(sizes) > MAX_BUNDLE_BYTES:
        raise BundleError(f"{module} generation exceeds the bundle size limit")

    manifest_path = directory / MANIFEST_FILE
    raw_manifest = _read_metadata(manifest_path)
    checksums = CHECKSUMS.validate_json(raw_manifest, strict=True)
    required = set(FIT_FILES) if module == "strength" else {"model.pt", METADATA_PATH}
    if names != checksums.keys() | {MANIFEST_FILE} or not required <= checksums.keys():
        raise BundleError(f"files do not match the {module} generation manifest")
    for name, checksum in checksums.items():
        if not verify_checksum(directory / name, checksum):
            raise BundleError(f"SHA-256 mismatch for {name} in {module} generation {generation_id}")

    metadata = _read_metadata(directory / METADATA_PATH)
    if module == "cracks":
        from baulens.cracks.metadata import ModelMetadata

        cracks = ModelMetadata.parse(metadata)
        if cracks.weights_sha256 != checksums["model.pt"]:
            raise BundleError("model.pt does not match metadata weights_sha256")
        if cracks.onnx.get("sha256") != checksums.get("model.onnx"):
            raise BundleError("model.onnx does not match metadata onnx.sha256")
        fields = cracks.model_dump(
            include={"model_name", "model_version", "data_checksum", "split_checksum", "created_at"}
        )
    else:
        strength = json.loads(metadata)
        cv_summary = json.loads(_read_metadata(directory / CV_SUMMARY_PATH))
        if not isinstance(strength, dict) or not isinstance(cv_summary, dict):
            raise BundleError("invalid strength training metadata")
        if any(
            sidecar.get("fitted_artifact_sha256") != checksums[MODEL_PATH]
            or sidecar.get("model_version") != strength.get("model_version")
            for sidecar in (strength, cv_summary)
        ):
            raise BundleError("strength model and training metadata do not match")
        fields = {
            "model_name": strength.get("model_name"),
            "model_version": strength.get("model_version"),
            "data_checksum": strength.get("data_sha256"),
            "split_checksum": strength.get("split_checksum"),
            "created_at": strength.get("created_at"),
        }
    return BundleManifest.model_validate(
        {
            **fields,
            "module": module,
            "generation_id": generation_id,
            "files": {**checksums, MANIFEST_FILE: _sha256(manifest_path)},
        }
    )


def _sha256(path: Path) -> str:
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def _json_strings(value: object) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        yield from value.keys()
        for item in value.values():
            yield from _json_strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _json_strings(item)


def _artifact_strings(path: Path) -> Iterable[str]:
    if path.suffix.casefold() == ".onnx":
        import onnx
        from google.protobuf.message import DecodeError  # type: ignore[import-untyped]

        from baulens.onnx_utils import iter_strings

        try:
            model = onnx.load(path, load_external_data=False)
        except DecodeError as error:
            raise BundleError(f"could not inspect {path.name}; re-export the generation") from error
        yield from iter_strings(model)
    elif path.suffix.casefold() == ".pt" and is_zipfile(path):
        # torch.save stores pickle strings alongside separate binary tensor members.
        with ZipFile(path) as archive:
            for entry in archive.infolist():
                yield entry.filename
                if entry.filename.endswith(".pkl"):
                    if entry.file_size > MAX_FILE_BYTES:
                        raise BundleError(f"serialized metadata in {path.name} exceeds size limit")
                    for _, value, _ in pickletools.genops(archive.read(entry)):
                        if isinstance(value, str):
                            yield value
    elif path.suffix.casefold() == ".json":
        yield from _json_strings(json.loads(path.read_bytes()))
    else:
        raw = path.read_bytes()
        encoding = "utf-16" if raw.startswith((BOM_UTF16_LE, BOM_UTF16_BE)) else "utf-8-sig"
        # Binary weights have no text encoding.
        with suppress(UnicodeDecodeError):
            yield raw.decode(encoding)


def _check_release_paths(directory: Path, manifest: BundleManifest) -> None:
    for name in manifest.files:
        try:
            leaked = any(LOCAL_PATH.search(value) for value in _artifact_strings(directory / name))
        except BadZipFile as error:
            raise BundleError(f"could not inspect {name}; re-export the generation") from error
        if leaked:
            hint = (
                " Run 'baulens cracks export --sanitize-existing' for an existing ONNX graph."
                if manifest.module == "cracks"
                else ""
            )
            raise BundleError(
                f"absolute local path in {name} of {manifest.module} generation "
                f"{manifest.generation_id}; re-export the generation before packing.{hint}"
            )


def _json_bytes(manifest: BundleManifest) -> bytes:
    return (json.dumps(manifest.model_dump(), indent=2, sort_keys=True) + "\n").encode("utf-8")


def _write_bundle(path: Path, directory: Path, manifest: BundleManifest) -> bytes:
    metadata = _json_bytes(manifest)
    with ZipFile(path, "w", compression=ZIP_STORED, allowZip64=False) as archive:
        for name in sorted([*manifest.files, BUNDLE_METADATA]):
            entry = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = (stat.S_IFREG | 0o644) << 16
            if name == BUNDLE_METADATA:
                archive.writestr(entry, metadata)
            else:
                with (directory / name).open("rb") as source, archive.open(entry, "w") as target:
                    shutil.copyfileobj(source, target, length=CHUNK_BYTES)
    if path.stat().st_size > MAX_BUNDLE_BYTES:
        raise BundleError("archive exceeds the bundle size limit")
    return metadata


def pack_models(
    modules: tuple[Module, ...],
    out: Path,
    *,
    artifacts_dir: Path = ARTIFACTS_DIR,
    manifest_path: Path = RELEASE_MANIFEST,
    write_manifest: str | None = None,
) -> list[Path]:
    """Pack verified current generations and optionally prepare updated release YAML."""
    tag = TAG.validate_python(write_manifest) if write_manifest is not None else None
    out.mkdir(parents=True, exist_ok=True)
    entries: list[PublishedBundle] = []
    names: list[str] = []
    sums: dict[str, str] = {}
    with (
        FileLock(str(out / ".pack.lock"), timeout=300),
        TemporaryDirectory(prefix=".pack-", dir=out) as temp,
    ):
        staging = Path(temp)
        for module in modules:
            model_dir = artifacts_dir / module / "model"
            if not model_dir.is_dir():
                raise BundleError(f"no published {module} generation in {model_dir}")
            with generation_lock(model_dir):
                ids = current_generations(model_dir)
                if not ids:
                    raise BundleError(f"no published {module} generation in {model_dir}")
                directory = model_dir / GENERATIONS_DIR / ids[0]
                manifest = _describe_generation(directory, module, ids[0])
                _check_release_paths(directory, manifest)
                asset = _asset_name(module)
                metadata = _write_bundle(staging / asset, directory, manifest)
            (staging / Path(asset).with_suffix(".json")).write_bytes(metadata)
            digest = _sha256(staging / asset)
            names.append(asset)
            sums[asset] = digest
            if tag is not None:
                entries.append(
                    PublishedBundle(
                        tag=tag,
                        module=module,
                        asset=asset,
                        url=f"{RELEASE_URL}/{tag}/{asset}",
                        sha256=digest,
                        generation_id=ids[0],
                    )
                )
        output_files = [*names, *(Path(name).with_suffix(".json").name for name in names)]
        if tag is not None:
            existing = load_config(manifest_path, ReleaseManifest).bundles
            bundles = [item for item in existing if item.tag != tag or item.module not in modules]
            release = ReleaseManifest(
                default_tag=tag,
                bundles=sorted([*bundles, *entries], key=lambda b: (b.tag, b.module)),
            )
            (staging / RELEASE_MANIFEST.name).write_text(
                yaml.safe_dump(release.model_dump(), sort_keys=False), encoding="utf-8"
            )
            output_files.append(RELEASE_MANIFEST.name)
        checksums = "".join(f"{digest}  {asset}\n" for asset, digest in sorted(sums.items()))
        (staging / SUMS_FILE).write_bytes(checksums.encode("utf-8"))
        for name in [*output_files, SUMS_FILE]:
            (staging / name).replace(out / name)
    return [out / name for name in names]


def _check_zip_directory(source: BinaryIO) -> None:
    """Bound the actual central directory before ZipFile allocates its entries."""
    end_offset = source.seek(0, 2) - ZIP_END_RECORD.size
    if end_offset < 0:
        raise BundleError("missing ZIP end record")
    source.seek(end_offset)
    signature, disk, start_disk, disk_count, count, size, offset, comment = ZIP_END_RECORD.unpack(
        source.read(ZIP_END_RECORD.size)
    )
    if signature != b"PK\x05\x06" or disk or start_disk or disk_count != count or comment:
        raise BundleError("expected a single-disk ZIP without an archive comment")
    if not 1 <= count <= MAX_FILES or not 1 <= size <= MAX_CENTRAL_DIRECTORY_BYTES:
        raise BundleError("ZIP central directory exceeds the size or file count limit")
    if offset + size != end_offset:
        raise BundleError("invalid ZIP central directory offset or size")
    source.seek(offset)
    directory = source.read(size)
    # zipfile consults the ZIP64 locator even when the classic end record is present.
    if directory[-20:-16] == b"PK\x06\x07":
        raise BundleError("ZIP64 bundles are unsupported")

    position = 0
    for _ in range(count):
        if position + ZIP_DIRECTORY_HEADER.size > len(directory):
            raise BundleError("truncated ZIP central directory")
        signature, name_size, extra_size, comment_size = ZIP_DIRECTORY_HEADER.unpack_from(
            directory, position
        )
        if signature != b"PK\x01\x02":
            raise BundleError("invalid ZIP central directory record")
        position += ZIP_DIRECTORY_HEADER.size + name_size + extra_size + comment_size
    if position != len(directory):
        raise BundleError("ZIP central directory does not match its declared record count")


def _extract_bundle(archive_path: Path, staging: Path) -> BundleManifest:
    with archive_path.open("rb") as source:
        _check_zip_directory(source)
        with ZipFile(source) as archive:
            _extract_entries(archive, staging)
    bundle_path = staging / BUNDLE_METADATA
    bundle = BundleManifest.model_validate_json(_read_metadata(bundle_path))
    bundle_path.unlink()
    return bundle


def _extract_entries(archive: ZipFile, staging: Path) -> None:
    entries = archive.infolist()
    if sum(entry.file_size for entry in entries) > MAX_BUNDLE_BYTES:
        raise BundleError("archive exceeds the extraction size limit")
    seen: set[str] = set()
    validated: dict[str, ZipInfo] = {}
    for entry in entries:
        name = entry.orig_filename
        mode = stat.S_IFMT(entry.external_attr >> 16)
        if (
            name != entry.filename
            or not _safe_name(name)
            or name.casefold() in seen
            or mode not in (0, stat.S_IFREG)
            or entry.external_attr & 0x10  # DOS directory flag
            or entry.flag_bits
            or entry.extra
            or entry.comment
            or entry.compress_type != ZIP_STORED
            or entry.compress_size != entry.file_size
        ):
            raise BundleError(f"unsafe archive entry {name!r}")
        seen.add(name.casefold())
        if entry.file_size > MAX_FILE_BYTES:
            raise BundleError(f"{name} exceeds the per-file size limit")
        if name in {BUNDLE_METADATA, MANIFEST_FILE, METADATA_PATH, CV_SUMMARY_PATH} and (
            entry.file_size > MAX_METADATA_BYTES
        ):
            raise BundleError(f"{name} exceeds the metadata size limit")
        validated[name] = entry
    if BUNDLE_METADATA not in validated:
        raise BundleError(f"archive is missing {BUNDLE_METADATA}")
    for name, entry in validated.items():
        with archive.open(entry) as source, (staging / name).open("xb") as target:
            size = _copy_bounded(
                iter(lambda: source.read(CHUNK_BYTES), b""), target, entry.file_size
            )
            if size != entry.file_size:
                raise BundleError(f"incorrect extracted size for {name}")


def _copy_bounded(chunks: Iterable[bytes], target: BinaryIO, limit: int) -> int:
    written = 0
    for chunk in chunks:
        written += len(chunk)
        if written > limit:
            raise BundleError("archive exceeds the size limit")
        target.write(chunk)
    return written


def _get_archive(
    archive: Path,
    spec: PublishedBundle | None,
    source: Path | None,
    client: httpx.AsyncClient | None,
) -> None:
    if source is not None:
        with source.open("rb") as local, archive.open("wb") as target:
            _copy_bounded(iter(lambda: local.read(CHUNK_BYTES), b""), target, MAX_BUNDLE_BYTES)
    else:
        assert spec is not None
        try:
            asyncio.run(_download_release(httpx.URL(spec.url), archive, client))
        except TimeoutError as error:
            raise BundleError("model download exceeded its transfer deadline") from error


async def _download_release(
    url: httpx.URL, archive: Path, client: httpx.AsyncClient | None
) -> None:
    connection = nullcontext(client) if client is not None else httpx.AsyncClient()
    loop = asyncio.get_running_loop()
    deadline = loop.time() + DOWNLOAD_DEADLINE_SECONDS
    async with asyncio.timeout_at(deadline), connection as http:
        for _ in range(MAX_REDIRECTS + 1):
            if (
                url.scheme != "https"
                or url.host not in RELEASE_HOSTS
                or url.userinfo
                or url.port not in (None, 443)
            ):
                raise BundleError(
                    "model download redirected outside the allowed GitHub HTTPS hosts"
                )
            async with http.stream(
                "GET",
                url,
                follow_redirects=False,
                timeout=DOWNLOAD_TIMEOUT,
                headers={"Accept-Encoding": "identity"},
            ) as response:
                if response.next_request is not None:
                    url = response.next_request.url
                    continue
                response.raise_for_status()
                if response.headers.get("Content-Encoding", "identity").lower() != "identity":
                    raise BundleError("unexpected HTTP content encoding for model archive")
                written = 0
                with archive.open("wb") as target:
                    async for chunk in response.aiter_raw():
                        if loop.time() >= deadline:
                            raise TimeoutError
                        written += len(chunk)
                        if written > MAX_BUNDLE_BYTES:
                            raise BundleError("archive exceeds the size limit")
                        target.write(chunk)
                if loop.time() >= deadline:
                    raise TimeoutError
                return
        raise BundleError("model download exceeded the redirect limit")


def _offline_checksum(source: Path) -> str:
    sums_path = source.with_name(SUMS_FILE)
    try:
        matches = [
            parts[0]
            for line in _read_metadata(sums_path).decode("utf-8").splitlines()
            if len(parts := line.split(maxsplit=1)) == 2 and parts[1] == source.name
        ]
    except FileNotFoundError as error:
        raise BundleError(
            f"put the {SUMS_FILE} from your own pack next to {source.name}"
        ) from error
    if len(matches) != 1 or re.fullmatch(r"[0-9a-fA-F]{64}", matches[0]) is None:
        raise BundleError(f"{sums_path} needs one valid SHA-256 entry for {source.name}")
    return matches[0]


def _check_install_path(artifacts_dir: Path, model_dir: Path) -> None:
    """Refuse links on the install path before any lock or write can follow them.

    A pre-existing symlink or Windows junction at the artifact root, module or model directory
    would redirect locking, staging and publication outside the artifact tree.
    """
    root = artifacts_dir.resolve()
    for path in (artifacts_dir, model_dir.parent, model_dir):
        if path.is_symlink() or path.is_junction():
            raise BundleError(f"refusing to install through a link: {path}")
    if model_dir.exists() and not model_dir.resolve().is_relative_to(root):
        raise BundleError(f"model directory resolves outside {root}: {model_dir}")


def _install_generation(staging: Path, model_dir: Path, bundle: BundleManifest) -> Path:
    with generation_lock(model_dir):
        previous = current_generations(model_dir)
        generations = model_dir / GENERATIONS_DIR
        generations.mkdir(exist_ok=True)
        if generations.is_symlink() or generations.is_junction():
            raise BundleError(f"unsafe generations directory {generations}")
        destination = generations / bundle.generation_id
        if destination.exists() or destination.is_symlink():
            if _describe_generation(destination, bundle.module, bundle.generation_id) != bundle:
                raise BundleError(f"installed generation differs from bundle: {destination}")
        else:
            staging.rename(destination)
        if previous[:1] != [bundle.generation_id]:
            retained = [generation for generation in previous if generation != bundle.generation_id]
            write_json_atomic(
                model_dir / CURRENT_FILE, {"generations": [bundle.generation_id, *retained[:1]]}
            )
        return destination


def _fetch_bundle(
    modules: tuple[Module, ...],
    artifacts_dir: Path,
    spec: PublishedBundle | None,
    source: Path | None,
    client: httpx.AsyncClient | None,
) -> Path:
    if spec is None:
        assert source is not None
        digest = _offline_checksum(source)
        name = source.name
    else:
        digest = spec.sha256
        name = spec.asset
        if digest == "TODO-to-fill-at-release":
            raise BundleError(f"{spec.module} bundle is pending publication in configs/models.yaml")
    for module in modules:
        _check_install_path(artifacts_dir, artifacts_dir / module / "model")
    with TemporaryDirectory(prefix=".bundle-") as temp:
        archive = Path(temp) / "download.zip"
        _get_archive(archive, spec, source, client)
        if not verify_checksum(archive, digest):
            raise BundleError(f"SHA-256 mismatch for archive {name}")
        # Stage on the destination filesystem so publishing is a single rename.
        with staging_directory(artifacts_dir) as unpacked:
            bundle = _extract_bundle(archive, unpacked)
            if bundle.module not in modules:
                raise BundleError(f"bundle module {bundle.module} does not match --module")
            if spec is not None and (bundle.module, bundle.generation_id) != (
                spec.module,
                spec.generation_id,
            ):
                raise BundleError(
                    "bundle module or generation ID does not match the release manifest"
                )
            if _describe_generation(unpacked, bundle.module, bundle.generation_id) != bundle:
                raise BundleError(
                    "bundle metadata or file SHA-256 values do not match its generation"
                )
            model_dir = artifacts_dir / bundle.module / "model"
            _check_install_path(artifacts_dir, model_dir)
            model_dir.mkdir(parents=True, exist_ok=True)
            _check_install_path(artifacts_dir, model_dir)
            return _install_generation(unpacked, model_dir, bundle)


def fetch_models(
    modules: tuple[Module, ...],
    *,
    tag: str | None = None,
    source: Path | None = None,
    trust_local_bundle: bool = False,
    artifacts_dir: Path = ARTIFACTS_DIR,
    manifest_path: Path = RELEASE_MANIFEST,
    client: httpx.AsyncClient | None = None,
) -> list[Path]:
    """Fetch release assets or verify and install one local archive."""
    if trust_local_bundle:
        if source is None or tag is not None:
            raise BundleError("--trust-local-bundle requires --from and cannot be used with --tag")
        return [_fetch_bundle(modules, artifacts_dir, None, source, None)]

    release = load_config(manifest_path, ReleaseManifest)
    release_tag = release.default_tag if tag is None else tag
    selected = [item for item in release.bundles if item.tag == release_tag]
    if source is not None:
        spec = next((item for item in selected if item.asset == source.name), None)
        if spec is None:
            raise BundleError(f"{source.name} is not listed for release {release_tag}")
        return [_fetch_bundle(modules, artifacts_dir, spec, source, client)]

    by_module = {item.module: item for item in selected}
    for module in modules:
        if module not in by_module:
            raise BundleError(f"{module} has no bundle listed for release {release_tag}")
        if by_module[module].sha256 == "TODO-to-fill-at-release":
            raise BundleError(f"{module} bundle is pending publication in configs/models.yaml")
    return [
        _fetch_bundle(modules, artifacts_dir, by_module[module], None, client) for module in modules
    ]
