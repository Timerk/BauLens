"""Request and response bodies of the HTTP API.

Analysis payloads reuse :mod:`baulens.schemas` unchanged. The models here only add what the
transport needs: health and model summaries, upload metadata and the report envelope. The
report envelope is owned by the API rather than by ``baulens.report`` so that the dashboard
depends on one stable contract while the report module evolves behind
:mod:`baulens.api.report_service`.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from baulens.schemas import CrackPrediction, ImageMetadata, InspectionInput

API_PREFIX = "/api/v1"

ComponentName = Literal["strength", "cracks", "report"]
ReportSource = Literal["live", "replay", "template"]
ReportStatus = Literal["accepted", "rejected", "invalid", "error", "replay_miss", "template"]


class _Response(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ErrorResponse(_Response):
    """Body of every 4xx/5xx response produced by the API itself."""

    detail: str | list[dict[str, Any]] = Field(
        description="Message, or the list of validation errors for a 422"
    )
    request_id: str | None = None


class ComponentStatus(_Response):
    ready: bool
    detail: str = Field(description="Why a component is unavailable, or what is loaded")
    model_name: str | None = None
    model_version: str | None = None


class HealthResponse(_Response):
    status: Literal["ok", "degraded"]
    version: str
    llm_mode: Literal["live", "replay"]
    components: dict[ComponentName, ComponentStatus]


class FeatureRange(_Response):
    feature: str
    minimum: float
    maximum: float
    unit: str


class StrengthModelInfo(_Response):
    model_name: str
    model_version: str
    interval_coverage: float
    interval_method: str
    interval_half_width_mpa: float
    training_rows: int | None = None
    training_ranges: list[FeatureRange]
    test_metrics: dict[str, float] = Field(
        default_factory=dict,
        description="MAE, RMSE and R² on unseen ingredient tuples, if evaluated for this version",
    )
    model_card: str = "docs/model_cards/strength.md"


class CrackModelInfo(_Response):
    model_name: str
    model_version: str
    architecture: str
    image_size: int
    threshold: float
    threshold_strategy: str | None
    backend: str
    test_metrics: dict[str, float] = Field(default_factory=dict)
    model_card: str = "docs/model_cards/cracks.md"


class ModelsResponse(_Response):
    strength: StrengthModelInfo | None
    cracks: CrackModelInfo | None


class CrackAnalysis(_Response):
    prediction: CrackPrediction
    image: ImageMetadata
    input_size_px: int = Field(description="The image is resized to this square for the model")
    preview_jpeg_base64: str | None = Field(
        default=None,
        description="Upright (EXIF-normalised) RGB preview as JPEG, only with gradcam=true",
    )
    gradcam_png_base64: str | None = Field(
        default=None,
        description="Grad-CAM overlay as PNG at the preview's size, only with gradcam=true",
    )


class ReportRequest(BaseModel):
    """A report for one inspection case.

    Every report contains the findings rendered by code from the input. ``source`` selects
    who writes the short narrative (assessment, limitations, recommendation):

    - ``template`` (default): the deterministic template text, no language model.
    - ``live``: **experimental** narrative from the local Ollama model, checked for numbers
      and findings and replaced by the template text if it fails. Refused (403) when the
      deployment runs with ``BAULENS_LLM_MODE=replay``.
    - ``replay``: **recorded** experimental narrative for one of the cases listed by
      ``GET /report/cases``; any other input falls back to the template text.

    The free-text mode of the report module is evaluation-only and never served here.
    """

    model_config = ConfigDict(extra="forbid")

    case: InspectionInput
    source: ReportSource = "template"
    model: str | None = Field(
        default=None,
        pattern=r"^[A-Za-z0-9._:/-]{1,64}$",
        description="Model tag for live/replay; must be in the report config's model list. "
        "Defaults to the config's default_model",
    )


CheckStatus = Literal["ok", "invented", "misattributed", "inexact", "unbound", "restated"]


class NumberVerdict(_Response):
    """Check verdict for one number or finding in a report text."""

    section: str
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    text: str
    status: CheckStatus
    reason: str
    matched_fields: list[str] = Field(default_factory=list)


SectionOrigin = Literal["code", "template", "llm_experimental"]
NarrativeSource = Literal["template", "llm_experimental"]
NarrativeCheck = Literal["not_run", "passed", "failed", "no_output"]


class ReportSection(_Response):
    name: str
    title: str
    text: str = Field(description="Plain text; never render it as Markdown or HTML unescaped")
    origin: SectionOrigin = Field(
        description="code: findings rendered from the input; template: template narrative; "
        "llm_experimental: checked narrative written by a language model"
    )


class ReportResponse(_Response):
    """The delivered report and how it was produced.

    The labels (``narrative_source``, ``experimental``, ``replayed``, ``narrative_check``) are
    set by code and must be shown outside the report text. ``checks`` are computed on the
    delivered text; ``rejected_violations`` belong to a model narrative that was **not**
    delivered and refer to that candidate's text, not to ``sections``.
    """

    case_id: str
    requested_source: ReportSource
    narrative_source: NarrativeSource
    experimental: bool = Field(description="True if the delivered narrative is model-written")
    replayed: bool = Field(description="True if the delivered narrative is recorded output")
    narrative_check: NarrativeCheck
    status: ReportStatus
    model: str | None
    prompt_version: str | None
    sections: list[ReportSection]
    markdown: str = Field(description="Escaped Markdown rendered by the report module")
    disclaimer: str
    provenance: str
    checks: list[NumberVerdict] = Field(description="Checks of the delivered text")
    rejected_violations: list[NumberVerdict] = Field(default_factory=list)
    latency_s: float = Field(ge=0)
    fallback_used: bool
    note: str | None = None


class RecordedCase(_Response):
    case: InspectionInput
    models: list[str] = Field(description="Models with recorded output for this case")
