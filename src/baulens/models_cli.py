"""CLI for packaging and fetching trained model generations."""

from enum import StrEnum
from pathlib import Path
from typing import Annotated
from zipfile import BadZipFile

import httpx
import typer
from filelock import Timeout
from yaml import YAMLError

from baulens.artifacts import ArtifactError
from baulens.models import MODULES, BundleError, Module, fetch_models, pack_models
from baulens.paths import project_path

models_app = typer.Typer(help="Pack and fetch trained models.", no_args_is_help=True)


class ModuleSelection(StrEnum):
    STRENGTH = "strength"
    CRACKS = "cracks"
    ALL = "all"

    @property
    def modules(self) -> tuple[Module, ...]:
        match self:
            case ModuleSelection.STRENGTH:
                return ("strength",)
            case ModuleSelection.CRACKS:
                return ("cracks",)
            case ModuleSelection.ALL:
                return MODULES


ModuleOption = Annotated[ModuleSelection, typer.Option(help="Model module to select.")]


@models_app.command("pack")
def pack(
    module: ModuleOption = ModuleSelection.ALL,
    out: Annotated[Path, typer.Option(help="Bundle output directory.")] = Path("dist/models"),
    write_manifest: Annotated[
        str | None, typer.Option(help="Write models.yaml for this release tag.")
    ] = None,
) -> None:
    """Pack the verified current generations into reproducible ZIPs."""
    try:
        paths = pack_models(module.modules, project_path(out), write_manifest=write_manifest)
    except (BundleError, ArtifactError, OSError, ValueError, YAMLError, Timeout) as error:
        typer.echo(f"Model pack error: {error}", err=True)
        raise typer.Exit(code=1) from error
    for path in paths:
        typer.echo(f"Packed {path}")


@models_app.command("fetch")
def fetch(
    module: ModuleOption = ModuleSelection.ALL,
    tag: Annotated[
        str | None, typer.Option(help="Release tag listed in configs/models.yaml.")
    ] = None,
    source: Annotated[
        Path | None,
        typer.Option("--from", help="Install one local ZIP.", exists=True, dir_okay=False),
    ] = None,
    trust_local_bundle: Annotated[
        bool,
        typer.Option(help="Install a bundle you packed yourself using its adjacent SHA256SUMS."),
    ] = False,
) -> None:
    """Verify and install published bundles or a local ZIP."""
    if trust_local_bundle and source is not None and tag is None:
        typer.echo(
            "Only trust bundles you made yourself. Strength models are deserialized with joblib, "
            "which can execute code from the bundle when the model is loaded.",
            err=True,
        )
    try:
        paths = fetch_models(
            module.modules, tag=tag, source=source, trust_local_bundle=trust_local_bundle
        )
    except (
        BundleError,
        ArtifactError,
        OSError,
        ValueError,
        EOFError,
        BadZipFile,
        NotImplementedError,
        YAMLError,
        Timeout,
        httpx.HTTPError,
        httpx.InvalidURL,
    ) as error:
        typer.echo(f"Model fetch error: {error}", err=True)
        raise typer.Exit(code=1) from error
    for path in paths:
        typer.echo(f"Model ready at {path}")
