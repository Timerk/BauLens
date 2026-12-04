"""Typed configuration for pipeline runs."""

from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, PositiveInt, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from baulens.paths import PROJECT_ROOT, project_path


class PipelineConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seed: int = Field(ge=0, le=2**32 - 1)
    artifacts_dir: Path


class StrengthConfig(PipelineConfig):
    data_path: Path
    test_fraction: float = Field(gt=0, lt=1)
    cv_splits: int = Field(ge=2)
    cv_repeats: PositiveInt
    calibration_fraction: float = Field(default=0.25, gt=0, lt=1)
    inner_splits: int = Field(default=3, ge=2)
    bootstrap_resamples: int = Field(default=2000, ge=2000)
    threads: PositiveInt = 2
    results_path: Path = Path("docs/results/strength.md")
    figures_dir: Path = Path("docs/figures/strength")


class CracksConfig(PipelineConfig):
    """Crack classification run: data split, transfer learning, evaluation and export.

    ``epochs`` is the maximum number of fine-tuning epochs after ``head_epochs`` epochs with
    a frozen backbone; early stopping on validation loss usually ends training sooner.
    """

    data_dir: Path
    architecture: Literal["resnet18", "efficientnet_b0"]
    image_size: PositiveInt
    batch_size: PositiveInt
    epochs: PositiveInt
    pretrained: bool

    # Data split and leakage handling
    val_fraction: float = Field(default=0.15, gt=0, lt=0.5)
    test_fraction: float = Field(default=0.15, gt=0, lt=0.5)
    near_duplicate_max_distance: int = Field(default=10, ge=0, le=32)
    near_duplicate_min_correlation: float = Field(default=0.85, ge=-1, le=1)
    train_fraction: float = Field(default=1.0, gt=0, le=1)

    # Compute
    device: Literal["auto", "cpu", "cuda"] = "auto"
    num_threads: PositiveInt | None = None
    num_workers: int = Field(default=0, ge=0)
    eval_batch_size: PositiveInt = 128

    # Optimisation
    head_epochs: int = Field(default=2, ge=0)
    finetune_blocks: int = Field(default=1, ge=0, le=4)
    lr_head: float = Field(default=1e-3, gt=0)
    lr_finetune: float = Field(default=2e-4, gt=0)
    weight_decay: float = Field(default=1e-4, ge=0)
    patience: PositiveInt = 2
    resumable: bool = False

    # Augmentation
    crop_scale_min: float = Field(default=0.6, gt=0, le=1)
    color_jitter: float = Field(default=0.2, ge=0, lt=1)

    # Evaluation
    threshold_strategy: Literal["f1", "youden"] = "f1"
    bootstrap_resamples: PositiveInt = 2000
    calibration_bins: int = Field(default=15, ge=2)
    robustness_max_images: PositiveInt = 2000
    gallery_size: PositiveInt = 8
    docs_figures_dir: Path | None = None

    # Export and benchmark
    onnx_opset: int = Field(default=18, ge=17)
    parity_images: PositiveInt = 256
    parity_tolerance: float = Field(default=1e-4, gt=0)
    benchmark_warmup: int = Field(default=5, ge=0)
    benchmark_iterations: PositiveInt = 50

    @model_validator(mode="after")
    def _splits_leave_training_data(self) -> Self:
        if self.val_fraction + self.test_fraction >= 0.8:
            raise ValueError("val_fraction + test_fraction must leave at least 20 % for training")
        return self


class SensorPeriods(BaseModel):
    """Time-ordered partition boundaries (UTC block end times, start inclusive).

    Selection fits on healthy blocks in ``[start, selection_fit_end)`` and validates on
    ``[selection_fit_end, test_start)``. The final fit uses healthy blocks in
    ``[start, threshold_start)``, its threshold healthy blocks in
    ``[threshold_start, test_start)``, and the test is ``[test_start, end)``.
    """

    model_config = ConfigDict(extra="forbid")

    start: datetime
    selection_fit_end: datetime
    threshold_start: datetime
    test_start: datetime
    end: datetime

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if not (
            self.start < self.selection_fit_end < self.test_start
            and self.start < self.threshold_start < self.test_start < self.end
        ):
            raise ValueError("periods must satisfy start < fits < threshold < test start < end")
        if self.test_start != datetime(self.test_start.year, self.test_start.month, 1):
            # Training then reads whole monthly files only and never opens a test-period file.
            raise ValueError("test_start must be the first day of a month at 00:00")
        return self


SensorDetector = Literal["mahalanobis", "linear_eov", "mlp_eov"]
SensorFeatures = Literal["accel", "accel_strain"]


def _all_detectors() -> list[SensorDetector]:
    return ["mahalanobis", "linear_eov", "mlp_eov"]


def _all_feature_sets() -> list[SensorFeatures]:
    return ["accel", "accel_strain"]


class SensorConfig(PipelineConfig):
    """Damage detection on LUMO 10-minute monitoring statistics (ADR 0006)."""

    data_dir: Path
    periods: SensorPeriods
    detectors: list[SensorDetector] = Field(default_factory=_all_detectors, min_length=1)
    feature_sets: list[SensorFeatures] = Field(default_factory=_all_feature_sets, min_length=1)
    windows: list[PositiveInt] = Field(default_factory=lambda: [1, 6, 36], min_length=1)
    false_alarm_target: float = Field(default=0.01, gt=0, lt=0.5)
    descriptive_false_alarm_targets: list[float] = Field(
        default_factory=lambda: [0.05, 0.1],
        description="Extra budgets reported for the winner on test; they change no choice",
    )
    selection_tie_tolerance: float = Field(default=0.005, ge=0)
    mlp_hidden: list[PositiveInt] = Field(default_factory=lambda: [32, 32], min_length=1)
    mlp_alpha: float = Field(default=1e-3, ge=0)
    mlp_max_iter: PositiveInt = 300
    leakage_fit_fraction: float = Field(default=0.8, gt=0, lt=1)
    bootstrap_resamples: PositiveInt = 2000
    threads: PositiveInt = 2
    results_path: Path = Path("docs/results/sensor.md")
    figures_dir: Path = Path("docs/figures/sensor")


GenerationMode = Literal["free", "narrative"]
NarrativeChoice = Literal["template", "llm"]
NarrativeCheckerVersion = Literal[4, 5]
"""Narrative check: 4 (numerals and findings lexicon) or 5 (4 plus the claim check)."""
DEFAULT_CRACK_NEAR_THRESHOLD_LOGIT_DELTA = 1.0


def _both_modes() -> list[GenerationMode]:
    return ["free", "narrative"]


class ReportConfig(PipelineConfig):
    """Report generation and model comparison; ``seed`` is passed to the model as well."""

    models: list[str] = Field(min_length=1)
    temperature: float = Field(ge=0, le=2)
    max_tokens: PositiveInt
    num_ctx: PositiveInt = 4096
    narrative_source: NarrativeChoice = Field(
        default="template",
        description="Delivered narrative: 'template' (default) or 'llm' (experimental, gated); "
        "small local models did not write acceptable narratives in the evaluation",
    )
    generation_mode: GenerationMode = "narrative"
    narrative_checker: NarrativeCheckerVersion = Field(
        default=5,
        description="Narrative check for new live LLM narratives: 5 adds the claim check "
        "(ADR 0008), 4 is the check of the published comparison; replays and "
        "`report compare` always use 4, the version the replies were recorded with",
    )
    crack_near_threshold_logit_delta: float = Field(
        default=DEFAULT_CRACK_NEAR_THRESHOLD_LOGIT_DELTA,
        gt=0,
        allow_inf_nan=False,
        description="Exclusive distance in log-odds for the crack finding's near-threshold note",
    )
    compare_modes: list[GenerationMode] = Field(default_factory=_both_modes, min_length=1)
    prompt_template: str = Field(default="report_v2", pattern=r"^[a-z0-9_]+$")
    narrative_prompt_template: str = Field(default="report_narrative_v1", pattern=r"^[a-z0-9_]+$")
    default_model: str = Field(
        default="gemma3:4b", description="Model for `report generate`; `models` is compared"
    )
    max_schema_retries: int = Field(default=1, ge=0, le=3)
    max_correction_retries: int = Field(default=1, ge=0, le=3)
    request_timeout_s: float = Field(default=600.0, gt=0)
    keep_alive: str = "10m"
    cases_path: Path = Path("data/report_cases/cases.jsonl")
    labelled_path: Path | None = Path("data/report_cases/labelled_sentences.yaml")
    replay_dir: Path = Path("data/report_replays")
    results_doc: Path | None = Path("docs/results/report.md")
    results_section: str | None = Field(default=None, pattern=r"^[a-z0-9-]+$")
    figures_dir: Path | None = Path("docs/figures/report")


class EmbeddingModelConfig(BaseModel):
    """A local embedding model and the instruction prefixes its model card asks for."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=r"^[A-Za-z0-9._:/-]{1,64}$")
    query_prefix: str = ""
    document_prefix: str = ""


class ChunkingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_chars: int = Field(ge=100, le=8000)
    min_chars: int = Field(ge=0)

    @model_validator(mode="after")
    def _min_below_max(self) -> Self:
        if self.min_chars >= self.max_chars:
            raise ValueError("min_chars must be smaller than max_chars")
        return self

    @property
    def label(self) -> str:
        return f"{self.max_chars} chars"


RetrievalMethod = Literal["bm25", "dense", "hybrid"]


class RetrievalConfig(PipelineConfig):
    """Document retrieval and citation-checked answering (M8); ``seed`` also seeds models.

    ``chunking`` and ``embedding_model`` are the frozen choices made on the dev split;
    ``tune_chunking`` and ``embedding_models`` span the dev comparison.
    """

    corpus: Literal["documents"] = "documents"
    questions_path: Path = Path("data/retrieval/questions.yaml")
    test_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    chunking: ChunkingConfig
    tune_chunking: list[ChunkingConfig] = Field(min_length=1)
    embedding_models: list[EmbeddingModelConfig] = Field(min_length=1)
    embedding_model: str
    embed_batch_size: PositiveInt = 16
    bm25_k1: float = Field(default=1.5, gt=0)
    bm25_b: float = Field(default=0.75, ge=0, le=1)
    rrf_k: PositiveInt = 60
    candidates: PositiveInt = Field(
        default=50, description="Ranks kept per method; hybrid fuses these candidate lists"
    )
    max_rank: PositiveInt = Field(default=20, description="MRR counts ranks up to this")
    ks: list[PositiveInt] = Field(default_factory=lambda: [1, 3, 5, 10])
    bootstrap_resamples: int = Field(default=2000, ge=200)
    answer_method: RetrievalMethod = "hybrid"
    answer_top_k: PositiveInt = 5
    answer_models: list[str] = Field(min_length=1)
    default_answer_model: str
    prompt_template: str = Field(default="answer_v1", pattern=r"^[a-z0-9_]+$")
    checker_version: Literal[1, 2] = Field(
        default=1,
        description="Answer checker; 1 produced the recorded replies, 2 is the reviewed fix "
        "(reported only as a post-hoc re-check of the recorded replies)",
    )
    temperature: float = Field(default=0.0, ge=0, le=2)
    max_tokens: PositiveInt = 512
    num_ctx: PositiveInt = 4096
    max_schema_retries: int = Field(default=1, ge=0, le=3)
    max_correction_retries: int = Field(default=1, ge=0, le=3)
    request_timeout_s: float = Field(default=600.0, gt=0)
    keep_alive: str = "10m"
    replay_dir: Path = Path("data/retrieval_replays")
    review_path: Path | None = Path("data/retrieval/review.yaml")
    results_doc: Path | None = Path("docs/results/retrieval.md")
    figures_dir: Path | None = Path("docs/figures/retrieval")

    @model_validator(mode="after")
    def _choices_are_known(self) -> Self:
        names = [model.name for model in self.embedding_models]
        if self.embedding_model not in names:
            raise ValueError("embedding_model must be one of embedding_models")
        if self.default_answer_model not in self.answer_models:
            raise ValueError("default_answer_model must be one of answer_models")
        if self.chunking not in self.tune_chunking:
            raise ValueError("chunking must be one of tune_chunking")
        if self.max_rank > self.candidates:
            raise ValueError("max_rank cannot exceed candidates")
        if max(self.ks) > self.candidates:
            raise ValueError("every recall k must be at most candidates")
        return self

    def embedding(self, name: str | None = None) -> EmbeddingModelConfig:
        wanted = name or self.embedding_model
        return next(model for model in self.embedding_models if model.name == wanted)


class ApiConfig(BaseModel):
    """HTTP service settings.

    ``artifacts_dir`` follows the pipeline layout: the service loads ``strength/model`` and
    ``cracks/model`` below it and reports a missing model as an unavailable component.
    """

    model_config = ConfigDict(extra="forbid")

    host: str
    port: int = Field(ge=1, le=65535)
    artifacts_dir: Path
    cracks_backend: Literal["onnx", "torch"] = "onnx"
    inference_threads: PositiveInt | None = 2
    max_upload_bytes: PositiveInt = 10 * 1024 * 1024
    max_image_pixels: PositiveInt = 40_000_000
    gradcam_max_side: int = Field(default=512, ge=64, le=2048)
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:8501"])
    report_config: Path = Path("configs/report.yaml")
    live_max_concurrent: PositiveInt = Field(
        default=1, description="Experimental live narratives served at once; others get 429"
    )
    live_deadline_s: float = Field(
        default=240.0,
        gt=0,
        le=290,
        description="Total time for one report's model calls; below the dashboard's 300 s",
    )
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    @property
    def strength_model_dir(self) -> Path:
        return project_path(self.artifacts_dir) / "strength" / "model"

    @property
    def strength_metrics_path(self) -> Path:
        """Test metrics written by ``strength evaluate``; shown only if the version matches."""
        return project_path(self.artifacts_dir) / "strength" / "test_metrics.json"

    @property
    def cracks_model_dir(self) -> Path:
        return project_path(self.artifacts_dir) / "cracks" / "model"


class Settings(BaseSettings):
    """Local service settings with environment variables overriding .env."""

    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", extra="ignore")

    ollama_host: HttpUrl = HttpUrl("http://localhost:11434")
    llm_mode: Literal["live", "replay"] = Field(default="live", validation_alias="BAULENS_LLM_MODE")
    llm_model: str | None = Field(
        default=None,
        validation_alias="BAULENS_LLM_MODEL",
        pattern=r"^[A-Za-z0-9._:/-]{1,64}$",
        description="Live narrative model; must be in the report config (default: default_model)",
    )


class _UniqueKeyLoader(yaml.SafeLoader):
    """Safe YAML loader that rejects duplicate mapping keys instead of keeping the last one."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        seen: set[Any] = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            if key in seen:
                raise yaml.constructor.ConstructorError(
                    "while constructing a mapping",
                    node.start_mark,
                    f"found duplicate key {key!r}",
                    key_node.start_mark,
                )
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def load_config[ConfigT: BaseModel](path: Path, model: type[ConfigT]) -> ConfigT:
    """Read a checkout-relative or absolute YAML file and validate it against a model.

    Duplicate keys raise ``yaml.YAMLError`` with the line of the repeated key.
    """
    with project_path(path).open(encoding="utf-8") as config_file:
        return model.model_validate(yaml.load(config_file, Loader=_UniqueKeyLoader))
