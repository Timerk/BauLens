"""Command-line entry point for the BauLens pipelines."""

import json
import logging
from dataclasses import asdict
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer
from pydantic import ValidationError
from rich.console import Console

from baulens.artifacts import ArtifactError
from baulens.config import (
    ApiConfig,
    CracksConfig,
    GenerationMode,
    ReportConfig,
    SensorConfig,
    Settings,
    StrengthConfig,
    load_config,
)
from baulens.data.download import DatasetError, DatasetName, download_dataset
from baulens.models_cli import models_app
from baulens.paths import project_path
from baulens.report.cases import CASES_SEED, generate_cases, load_cases, save_cases
from baulens.report.clients import LLMClient, OllamaClient
from baulens.report.compare import run_comparison
from baulens.report.facts import build_facts
from baulens.report.faithfulness import check_text
from baulens.report.generate import generate_report, generate_template
from baulens.report.metrics import metrics_table
from baulens.report.replay import ReplayClient
from baulens.report.schemas import NumberCheck, ReportResult
from baulens.retrieval_cli import retrieval_app
from baulens.schemas import InspectionInput

app = typer.Typer(help="Run the BauLens inspection pipelines.", no_args_is_help=True)
data_app = typer.Typer(help="Fetch verified copies of the public datasets.", no_args_is_help=True)
strength_app = typer.Typer(help="Predict concrete compressive strength.", no_args_is_help=True)
cracks_app = typer.Typer(help="Classify cracks in concrete images.", no_args_is_help=True)
sensor_app = typer.Typer(
    help="Detect structural damage in monitoring time series.", no_args_is_help=True
)
report_app = typer.Typer(help="Draft German inspection reports.", no_args_is_help=True)
api_app = typer.Typer(help="Serve the HTTP API.", no_args_is_help=True)
app.add_typer(data_app, name="data")
app.add_typer(strength_app, name="strength")
app.add_typer(cracks_app, name="cracks")
app.add_typer(sensor_app, name="sensor")
app.add_typer(models_app, name="models")
app.add_typer(report_app, name="report")
app.add_typer(retrieval_app, name="retrieval")
app.add_typer(api_app, name="api")


class DatasetSelection(StrEnum):
    CONCRETE = "concrete"
    CRACKS = "cracks"
    LUMO = "lumo"
    DOCUMENTS = "documents"
    ALL = "all"


@data_app.command("download")
def data_download(
    dataset: Annotated[DatasetSelection, typer.Argument(help="Dataset to fetch.")],
) -> None:
    """Download, verify and extract a dataset into data/raw/."""
    names: tuple[DatasetName, ...]
    match dataset:
        case DatasetSelection.CONCRETE:
            names = ("concrete",)
        case DatasetSelection.CRACKS:
            names = ("cracks",)
        case DatasetSelection.LUMO:
            names = ("lumo",)
        case DatasetSelection.DOCUMENTS:
            names = ("documents",)
        case DatasetSelection.ALL:
            names = ("concrete", "cracks", "lumo", "documents")
    console = Console()
    for name in names:
        try:
            path = download_dataset(name, console=console)
        except DatasetError as error:
            typer.echo(f"Dataset error: {error}", err=True)
            raise typer.Exit(code=1) from error
        typer.echo(f"{name}: ready at {path}")


@strength_app.command("train")
def strength_train(
    config: Annotated[Path, typer.Option(help="YAML training configuration.")] = Path(
        "configs/strength.yaml"
    ),
) -> None:
    """Train concrete compressive strength models."""
    from baulens.strength import train

    try:
        result = train(load_config(config, StrengthConfig))
    except (OSError, ValueError, ArtifactError) as error:
        typer.echo(f"Strength training error: {error}", err=True)
        raise typer.Exit(code=1) from error
    typer.echo(
        f"{result.model_name} ({result.model_version}), CV MAE {result.grouped_cv_mae:.2f} MPa"
    )
    typer.echo(f"Model saved to {result.model_dir}")


@strength_app.command("evaluate")
def strength_evaluate(
    config: Annotated[Path, typer.Option(help="YAML training configuration.")] = Path(
        "configs/strength.yaml"
    ),
) -> None:
    """Evaluate the frozen winner on unseen concrete mix designs."""
    from baulens.strength import evaluate

    try:
        result = evaluate(load_config(config, StrengthConfig))
    except (OSError, ValueError, ArtifactError) as error:
        typer.echo(f"Strength evaluation error: {error}", err=True)
        raise typer.Exit(code=1) from error
    typer.echo(
        f"{result.model_name} ({result.model_version}), test MAE {result.scores.mae:.2f} MPa"
    )
    typer.echo(f"Interval coverage {result.coverage:.1%}. Results saved to {result.results_path}")


@strength_app.command("predict")
def strength_predict(
    mix_json: Annotated[Path, typer.Option(help="JSON file containing a ConcreteMix.")],
    config: Annotated[Path, typer.Option(help="YAML training configuration.")] = Path(
        "configs/strength.yaml"
    ),
) -> None:
    """Predict strength and return the prediction as JSON."""
    from baulens.schemas import ConcreteMix
    from baulens.strength.inference import StrengthPredictor

    try:
        settings = load_config(config, StrengthConfig)
        mix = ConcreteMix.model_validate_json(mix_json.read_text(encoding="utf-8"))
        predictor = StrengthPredictor.load(project_path(settings.artifacts_dir) / "model")
        result = predictor.predict(mix)
    except (OSError, ValueError, ArtifactError) as error:
        typer.echo(f"Strength prediction error: {error}", err=True)
        raise typer.Exit(code=1) from error
    typer.echo(result.model_dump_json(indent=2))


CracksConfigOption = Annotated[
    Path, typer.Option("--config", help="YAML settings validated by CracksConfig.")
]
DEFAULT_CRACKS_CONFIG = Path("configs/cracks.yaml")


def _cracks_config(path: Path) -> CracksConfig:
    logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)
    return load_config(path, CracksConfig)


def _echo_json(payload: object) -> None:
    typer.echo(json.dumps(payload, indent=2, default=str))


@cracks_app.command("split")
def cracks_split(config: CracksConfigOption = DEFAULT_CRACKS_CONFIG) -> None:
    """Index the images, check near-duplicates and write the group-aware split manifest."""
    from baulens.cracks.splits import build_splits, split_files

    settings = _cracks_config(config)
    build_splits(settings)
    _echo_json(json.loads(split_files(settings).leakage.read_text(encoding="utf-8")))


@cracks_app.command("train")
def cracks_train(config: CracksConfigOption = DEFAULT_CRACKS_CONFIG) -> None:
    """Train a concrete crack classifier."""
    from baulens.cracks.train import train

    try:
        result = train(_cracks_config(config))
    except ArtifactError as error:
        typer.echo(f"Cracks training error: {error}", err=True)
        raise typer.Exit(code=1) from error
    _echo_json(asdict(result))


@cracks_app.command("evaluate")
def cracks_evaluate(config: CracksConfigOption = DEFAULT_CRACKS_CONFIG) -> None:
    """Evaluate the concrete crack classifier."""
    from baulens.cracks.evaluate import evaluate
    from baulens.cracks.metadata import TrainingDataMismatchError

    try:
        result = asdict(evaluate(_cracks_config(config)))
    except (TrainingDataMismatchError, ArtifactError) as error:
        typer.echo(f"Evaluation refused: {error}", err=True)
        raise typer.Exit(code=1) from error
    _echo_json({key: value for key, value in result.items() if key != "robustness"})


@cracks_app.command("export")
def cracks_export(
    config: CracksConfigOption = DEFAULT_CRACKS_CONFIG,
    sanitize_existing: Annotated[
        bool, typer.Option(help="Strip and verify the current ONNX graph without re-exporting it.")
    ] = False,
) -> None:
    """Export the concrete crack classifier as ONNX."""
    from baulens.cracks.export import ExportError, export
    from baulens.cracks.metadata import TrainingDataMismatchError

    try:
        result = export(_cracks_config(config), sanitize_existing=sanitize_existing)
    except (ExportError, TrainingDataMismatchError, ArtifactError) as error:
        typer.echo(f"Export error: {error}", err=True)
        raise typer.Exit(code=1) from error
    _echo_json(asdict(result))


@cracks_app.command("migrate")
def cracks_migrate(config: CracksConfigOption = DEFAULT_CRACKS_CONFIG) -> None:
    """Publish a pre-generation checkpoint after verifying its provenance (one-off)."""
    from baulens.cracks.metadata import LegacyMigrationError, TrainingDataMismatchError
    from baulens.cracks.migrate import migrate_legacy

    try:
        record = migrate_legacy(_cracks_config(config))
    except (LegacyMigrationError, TrainingDataMismatchError, ArtifactError) as error:
        typer.echo(f"Migration refused: {error}", err=True)
        raise typer.Exit(code=1) from error
    _echo_json(record)


@cracks_app.command("benchmark")
def cracks_benchmark(config: CracksConfigOption = DEFAULT_CRACKS_CONFIG) -> None:
    """Benchmark CPU inference latency of PyTorch and ONNX Runtime."""
    from baulens.cracks.benchmark import BenchmarkError, benchmark
    from baulens.cracks.metadata import TrainingDataMismatchError

    try:
        result = benchmark(_cracks_config(config))
    except (BenchmarkError, TrainingDataMismatchError, ArtifactError) as error:
        typer.echo(f"Benchmark refused: {error}", err=True)
        raise typer.Exit(code=1) from error
    _echo_json(asdict(result))


SensorConfigOption = Annotated[
    Path, typer.Option("--config", help="YAML settings validated by SensorConfig.")
]
DEFAULT_SENSOR_CONFIG = Path("configs/sensor.yaml")


@sensor_app.command("train")
def sensor_train(config: SensorConfigOption = DEFAULT_SENSOR_CONFIG) -> None:
    """Select a damage detector on validation data, refit it and freeze its threshold."""
    from baulens.sensor import train

    try:
        result = train(load_config(config, SensorConfig))
    except (OSError, ValueError, ArtifactError, ImportError) as error:
        typer.echo(f"Sensor training error: {error}", err=True)
        raise typer.Exit(code=1) from error
    typer.echo(
        f"{result.winner.label} ({result.model_version}), "
        f"validation detection rate {result.validation_detection_rate:.1%}"
    )
    typer.echo(f"Model saved to {result.model_dir}")


@sensor_app.command("evaluate")
def sensor_evaluate(config: SensorConfigOption = DEFAULT_SENSOR_CONFIG) -> None:
    """Score the frozen detector once on the test period and write the results page."""
    from baulens.sensor import evaluate

    try:
        result = evaluate(load_config(config, SensorConfig))
    except (OSError, ValueError, ArtifactError, ImportError) as error:
        typer.echo(f"Sensor evaluation error: {error}", err=True)
        raise typer.Exit(code=1) from error
    summary = result.test
    false_alarms, detection = (
        "n/a" if rate is None else f"{rate:.1%}"
        for rate in (summary.false_alarm_rate, summary.mean_detection_rate)
    )
    typer.echo(
        f"{result.winner.label} ({result.model_version}): test false-alarm rate "
        f"{false_alarms}, mean detection rate {detection}"
    )
    typer.echo(f"Results saved to {result.results_path}")


class NarrativeOption(StrEnum):
    TEMPLATE = "template"
    LLM = "llm"


class GenerationChoice(StrEnum):
    NARRATIVE = "narrative"
    FREE = "free"


class CompareSource(StrEnum):
    LIVE = "live"
    REPLAY = "replay"


class ReportMode(StrEnum):
    LIVE = "live"
    REPLAY = "replay"
    TEMPLATE = "template"


ReportConfigOption = Annotated[
    Path, typer.Option("--config", help="Report settings (YAML).", dir_okay=False)
]
CaseOption = Annotated[
    Path, typer.Option("--input", help="InspectionInput as JSON.", exists=True, dir_okay=False)
]


def _read_case(path: Path) -> InspectionInput:
    try:
        return InspectionInput.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError) as error:
        typer.echo(f"Invalid input {path}: {error}", err=True)
        raise typer.Exit(code=2) from error


def _say(console: Console, text: str) -> None:
    console.print(text, markup=False, highlight=False, soft_wrap=True)


def _print_checks(console: Console, checks: list[NumberCheck]) -> None:
    for check in checks:
        _say(console, f"{check.status:>13}  {check.section}: {check.text!r} - {check.reason}")


@report_app.command("generate")
def report_generate(
    input_path: CaseOption,
    model: Annotated[
        str | None, typer.Option(help="Model tag; default: default_model in config.")
    ] = None,
    mode: Annotated[
        ReportMode | None, typer.Option(help="live, replay or template; default BAULENS_LLM_MODE.")
    ] = None,
    narrative: Annotated[
        NarrativeOption | None,
        typer.Option(
            help="template (default: no language model) or llm (experimental: checked model "
            "narrative, template fallback); default narrative_source in config."
        ),
    ] = None,
    generation: Annotated[
        GenerationChoice | None,
        typer.Option(
            help="With --narrative llm: narrative (findings by code) or free (experimental "
            "baseline); default from config."
        ),
    ] = None,
    config_path: ReportConfigOption = Path("configs/report.yaml"),
    as_json: Annotated[bool, typer.Option("--json", help="Print the full ReportResult.")] = False,
) -> None:
    """Generate a German inspection report draft behind the faithfulness gate."""
    config = load_config(config_path, ReportConfig)
    settings = Settings()
    case = _read_case(input_path)
    selected = mode or ReportMode(settings.llm_mode)
    model_name = model or config.default_model
    chosen: GenerationMode = generation.value if generation else config.generation_mode
    use_llm = (narrative.value if narrative else config.narrative_source) == "llm"
    if generation is not None and not use_llm:
        typer.echo("--generation applies only with --narrative llm.", err=True)
        raise typer.Exit(code=2)
    result: ReportResult
    if selected is ReportMode.TEMPLATE or not use_llm:
        result = generate_template(case, config=config)
    elif selected is ReportMode.REPLAY:
        replay = ReplayClient.from_directory(project_path(config.replay_dir), model_name)
        result = generate_report(case, replay, config, narrative_source="llm", mode=chosen)
    else:
        client = OllamaClient(
            str(settings.ollama_host),
            model_name,
            timeout_s=config.request_timeout_s,
            keep_alive=config.keep_alive,
        )
        try:
            result = generate_report(case, client, config, narrative_source="llm", mode=chosen)
        finally:
            client.close()
    console = Console()
    if as_json:
        typer.echo(result.model_dump_json(indent=2))
        return
    if result.source != "template" and chosen == "free":
        _say(console, "EXPERIMENTELL: Freitext-Modus, Zahlenprüfung nach bestem Bemühen.")
    elif result.source == "live" and config.narrative_checker == 5:
        _say(
            console,
            "EXPERIMENTELL: Sprachmodell-Bewertung, geprüft auf Zahlen, Befunde und erkannte "
            "Aussagen zu Rissbefund, Trainingsbereich und Prognoseintervall, die nur der Code "
            "machen darf (Prüfung v5); Wahrheitsgehalt nicht geprüft.",
        )
    elif result.source != "template":
        _say(
            console,
            "EXPERIMENTELL: Sprachmodell-Bewertung, geprüft auf Zahlen und Befunde; "
            "Wahrheitsgehalt nicht geprüft.",
        )
    _say(console, result.delivered.to_markdown())
    _say(
        console,
        f"status: {result.status} | source: {result.source} | "
        f"narrative: {result.narrative_source} | model: {result.model or '-'} | "
        f"prompt: {result.prompt_version} | latency: {result.latency_s:.1f} s",
    )
    if result.note:
        _say(console, f"note: {result.note}")
    if result.faithfulness is not None and result.faithfulness.violations:
        _say(console, "violations in the last model draft:")
        _print_checks(console, result.faithfulness.violations)
    if result.completeness is not None:
        missing = ", ".join(result.completeness.missing) or "none"
        _say(console, f"completeness: {result.completeness.score:.2f} (missing: {missing})")


@report_app.command("check")
def report_check(
    input_path: CaseOption,
    text_path: Annotated[
        Path, typer.Option("--text", help="Report text to check.", exists=True, dir_okay=False)
    ],
    show_all: Annotated[bool, typer.Option("--all", help="Also list accepted numbers.")] = False,
) -> None:
    """Run the numeric faithfulness checker on a text; exit 1 if any number is unfaithful."""
    case = _read_case(input_path)
    result = check_text(text_path.read_text(encoding="utf-8"), build_facts(case))
    console = Console()
    _print_checks(console, result.checks if show_all else result.violations)
    counts = ", ".join(f"{kind} {count}" for kind, count in result.violation_counts().items())
    _say(
        console,
        f"{len(result.checks)} numbers checked, {len(result.violations)} violations ({counts})",
    )
    if not result.faithful:
        raise typer.Exit(code=1)


@report_app.command("compare")
def report_compare(
    config_path: ReportConfigOption = Path("configs/report.yaml"),
    models: Annotated[
        list[str] | None, typer.Option("--model", help="Restrict to these models (repeatable).")
    ] = None,
    limit: Annotated[int | None, typer.Option(min=1, help="Use only the first N cases.")] = None,
    record_replays: Annotated[
        bool,
        typer.Option("--replays/--no-replays", help="Record replies in the config's replay dir."),
    ] = True,
    update_docs: Annotated[
        bool | None,
        typer.Option(
            "--docs/--no-docs",
            help="Publish the table and figure. Live --no-replays skips default publication "
            "and conflicts with explicit --docs.",
        ),
    ] = None,
    source: Annotated[
        CompareSource,
        typer.Option(help="live: query Ollama; replay: re-score the recorded replies offline."),
    ] = CompareSource.LIVE,
    modes: Annotated[
        list[GenerationChoice] | None,
        typer.Option("--mode", help="Generation modes to compare (repeatable); default config."),
    ] = None,
    resume: Annotated[
        Path | None,
        typer.Option(help="Earlier run directory; reuse its complete models.", file_okay=False),
    ] = None,
) -> None:
    """Compare the configured local models on all evaluation cases."""
    if source is CompareSource.LIVE and not record_replays and update_docs is not False:
        if update_docs is True:
            raise typer.BadParameter("--docs requires --replays for a live comparison.")
        typer.echo("Skipping live publication because --no-replays was selected.")
        update_docs = False
    config = load_config(config_path, ReportConfig)
    partial = limit is not None or (modes is not None and set(modes) != set(config.compare_modes))
    if modes:
        config = config.model_copy(update={"compare_modes": [mode.value for mode in modes]})
    if update_docs is False:
        config = config.model_copy(update={"results_doc": None, "figures_dir": None})
    host = str(Settings().ollama_host)
    cases = load_cases(project_path(config.cases_path))[:limit]
    console = Console()
    replay_dir = project_path(config.replay_dir)

    def live(model: str) -> LLMClient:
        return OllamaClient(
            host, model, timeout_s=config.request_timeout_s, keep_alive=config.keep_alive
        )

    def replayed(model: str) -> LLMClient:
        return ReplayClient.from_directory(replay_dir, model)

    version: str | None = None
    if source is CompareSource.LIVE:
        probe = OllamaClient(host, config.models[0])
        version = probe.version()
        probe.close()
        if version is None:
            typer.echo(f"Ollama is not reachable at {host}", err=True)
            raise typer.Exit(code=1)
    run = run_comparison(
        config,
        cases,
        models=models,
        partial=partial,
        client_factory=live if source is CompareSource.LIVE else replayed,
        ollama_version=version,
        record_replays=record_replays and source is CompareSource.LIVE,
        source=source.value,
        resume_dir=project_path(resume) if resume is not None else None,
        progress=lambda line: _say(console, line),
    )
    _say(console, metrics_table(run.metrics))
    _say(console, f"results: {run.run_dir}")


@report_app.command("recheck")
def report_recheck(
    config_path: ReportConfigOption = Path("configs/report.yaml"),
    update_docs: Annotated[
        bool,
        typer.Option("--docs/--no-docs", help="Write the re-check section of the results page."),
    ] = True,
) -> None:
    """Re-check the recorded accepted narratives with checker v5 and the claim audit (offline).

    The results page is updated only for the published run (same models, cases and recorded
    replies as its comparison.json); any other configuration is written to a scratch file.
    """
    from baulens.report.recheck import (
        claim_set_block,
        publication_mismatch,
        recheck_block,
        recheck_marker,
        recheck_recorded,
        render_blocks,
        scratch_path,
    )

    config = load_config(config_path, ReportConfig)
    cases = load_cases(project_path(config.cases_path))
    block = recheck_block(recheck_recorded(config, cases), config_path)
    console = Console()
    _say(console, block)
    if not update_docs or config.results_doc is None:
        return
    marker = recheck_marker(config)
    blocks = {marker: block, "claim-set": claim_set_block()}
    mismatch = publication_mismatch(config, cases)
    if mismatch is not None:
        scratch = scratch_path(config)
        scratch.parent.mkdir(parents=True, exist_ok=True)
        scratch.write_bytes("\n".join(blocks.values()).encode("utf-8"))
        typer.echo(
            f"not published to {config.results_doc}: {mismatch}. Re-check written to {scratch}.",
            err=True,
        )
        return
    path = project_path(config.results_doc)
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    rendered = render_blocks(text, blocks)
    if rendered is None:
        typer.echo(
            f"{config.results_doc} needs exactly one <!-- {marker}:begin/end --> and one "
            "<!-- claim-set:begin/end --> block.",
            err=True,
        )
        raise typer.Exit(code=1)
    if rendered != text:
        path.write_bytes(rendered.encode("utf-8"))
    _say(console, f"updated {config.results_doc}")


@report_app.command("make-cases")
def report_make_cases(
    output: Annotated[Path, typer.Option(help="Destination JSONL.")] = Path(
        "data/report_cases/cases.jsonl"
    ),
    seed: Annotated[int, typer.Option(help="Generator seed.")] = CASES_SEED,
) -> None:
    """Regenerate the synthetic evaluation cases deterministically."""
    cases = generate_cases(seed)
    save_cases(project_path(output), cases)
    typer.echo(f"wrote {len(cases)} cases to {output}")


@api_app.command("serve")
def api_serve(
    config: Annotated[Path, typer.Option(help="YAML settings validated by ApiConfig.")] = Path(
        "configs/api.yaml"
    ),
    host: Annotated[str | None, typer.Option(help="Override the configured host.")] = None,
    port: Annotated[int | None, typer.Option(help="Override the configured port.")] = None,
) -> None:
    """Serve the inspection API with uvicorn (models are loaded once at startup)."""
    import uvicorn

    from baulens.api import create_app
    from baulens.api.observability import configure_logging

    try:
        settings = load_config(config, ApiConfig)
    except (OSError, ValueError) as error:
        typer.echo(f"API configuration error: {error}", err=True)
        raise typer.Exit(code=1) from error
    configure_logging(settings.log_level)
    uvicorn.run(
        create_app(settings),
        host=host or settings.host,
        port=port or settings.port,
        log_level=settings.log_level.lower(),
        access_log=False,
        proxy_headers=False,
    )
