"""Request and response formats of the API (Pydantic models).

FastAPI uses these classes to:
  * validate incoming JSON (wrong input -> automatic 422 error with details),
  * convert responses to JSON,
  * generate the interactive documentation at /docs.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.backend.classifiers.base import ConfidenceType
from app.backend.settings import MAX_BODY_LENGTH, MAX_SUBJECT_LENGTH

# Allow field names that start with "model_" (model_key, model_name, ...).
_ALLOW_MODEL_FIELDS = ConfigDict(protected_namespaces=())


# ----------------------------------------------------------------- requests
class EmailInput(BaseModel):
    """Subject + body with the validation rules shared by every email endpoint."""

    model_config = ConfigDict(protected_namespaces=())

    subject: str | None = Field(default=None, max_length=MAX_SUBJECT_LENGTH, description="Email subject (may be empty).")
    body: str | None = Field(default=None, max_length=MAX_BODY_LENGTH, description="Email body.")

    @model_validator(mode="after")
    def require_some_text(self):
        if not (self.subject or "").strip() and not (self.body or "").strip():
            raise ValueError("Provide a non-empty email subject or body.")
        return self


class ClassifyRequest(EmailInput):
    model_config = ConfigDict(
        protected_namespaces=(),
        json_schema_extra={"examples": [{
            "subject": "Wrong item",
            "body": "I received the wrong product and would like to request a refund.",
            "model_key": "distilbert",
        }]},
    )

    model_key: str | None = Field(default=None, description="Model to use (see GET /models). Empty = default model.")


class CompareRequest(EmailInput):
    model_config = ConfigDict(
        protected_namespaces=(),
        json_schema_extra={"examples": [{
            "subject": "Enterprise plan pricing",
            "body": "Could you send pricing details for 50 users and arrange a product demo?",
            "model_keys": None,
        }]},
    )

    model_keys: list[str] | None = Field(
        default=None, max_length=20, description="Models to compare. Empty = every ready model.")


class BenchmarkRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_keys: list[str] | None = Field(default=None, max_length=20, description="Empty = every ready model.")
    samples: int = Field(default=64, ge=8, le=200, description="Validation emails to time after 8 warm-up emails.")


# ---------------------------------------------------------------- responses
class PredictionOut(BaseModel):
    model_config = _ALLOW_MODEL_FIELDS

    model_key: str
    model_name: str
    model_family: str
    predicted_category: str
    label_id: int
    confidence: float | None = Field(description="Null when the model provides no score.")
    confidence_type: ConfidenceType
    class_probabilities: dict[str, float] | None
    inference_time_ms: float


class RoutingOut(BaseModel):
    suggested_department: str
    suggested_queue: str
    sla_hours: float
    needs_human_review: bool
    assigned_queue: str = Field(description="Department queue, or the review queue if a human must check.")
    reason: str
    confidence_threshold: float


class ClassifyResponse(BaseModel):
    prediction: PredictionOut
    routing: RoutingOut
    review_id: int | None = Field(default=None, description="Human review ticket ID (added in Phase 5).")


class ModelInfo(BaseModel):
    key: str
    display_name: str
    family: str
    status: str = Field(description="ready | unavailable | disabled")
    is_default: bool
    error: str | None = None
    load_time_s: float | None = None


class ModelsResponse(BaseModel):
    default_model: str | None
    models: list[ModelInfo]


class HealthResponse(BaseModel):
    status: str = Field(description="ok = at least one model ready; degraded = none ready")
    models_ready: int
    models_configured: int
    confidence_threshold: float
    categories: list[str] = Field(description="The five categories, in label_id order.")


# ------------------------------------------------------------- comparison
class CompareItem(BaseModel):
    model_config = _ALLOW_MODEL_FIELDS

    model_key: str
    model_name: str
    ok: bool
    prediction: PredictionOut | None = None
    routing: RoutingOut | None = None
    error: str | None = Field(default=None, description="Why this model gave no prediction.")


class CompareResponse(BaseModel):
    results: list[CompareItem]
    all_agree: bool = Field(description="True when every successful model predicted the same category.")
    votes: dict[str, list[str]] = Field(description="Predicted category -> names of the models that chose it.")


# ---------------------------------------------------------------- metrics
class ClassMetricsOut(BaseModel):
    label_id: int
    label: str
    precision: float
    recall: float
    f1: float
    support: int


class LatencyOut(BaseModel):
    median_ms: float
    p95_ms: float
    samples: int


class ModelMetrics(BaseModel):
    model_config = _ALLOW_MODEL_FIELDS

    model_key: str
    display_name: str
    family: str
    source: str | None = Field(description="Folder the results were read from.")
    available: bool
    error: str | None = None
    accuracy: float | None = None
    macro_precision: float | None = None
    macro_recall: float | None = None
    macro_f1: float | None = None
    test_rows: int | None = None
    no_prediction: int | None = Field(default=None, description="Test emails the model gave no valid answer for.")
    per_class: list[ClassMetricsOut] = []
    confusion_labels: list[str] = []
    confusion_matrix: list[list[int]] = []
    latency: LatencyOut | None = None
    latency_note: str | None = None


class MetricsResponse(BaseModel):
    models: list[ModelMetrics]


# -------------------------------------------------------------- benchmark
class BenchmarkItem(BaseModel):
    model_config = _ALLOW_MODEL_FIELDS

    model_key: str
    model_name: str
    ok: bool
    latency: LatencyOut | None = None
    error: str | None = None


class BenchmarkResponse(BaseModel):
    hardware: str
    warmup_emails: int
    results: list[BenchmarkItem]


# ----------------------------------------------------------- human review
class ReviewOut(BaseModel):
    model_config = _ALLOW_MODEL_FIELDS

    id: int
    created_at: str
    subject: str
    body: str
    model_key: str
    model_name: str
    predicted_category: str
    confidence: float | None
    confidence_type: str
    suggested_department: str
    reason: str
    status: str = Field(description="pending | approved | corrected")
    final_category: str | None
    final_department: str | None
    reviewer_note: str | None
    reviewed_at: str | None


class ReviewListResponse(BaseModel):
    counts: dict[str, int] = Field(description="Number of tickets per status.")
    reviews: list[ReviewOut]


class ReviewDecision(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [
        {"action": "approve", "note": None},
        {"action": "correct", "final_category": "Sales and Pre-Sales", "note": "Customer asks for pricing."},
    ]})

    action: Literal["approve", "correct"]
    final_category: str | None = Field(default=None, description="Required when action is 'correct'.")
    note: str | None = Field(default=None, max_length=1000)

    @model_validator(mode="after")
    def correct_needs_category(self):
        if self.action == "correct" and not (self.final_category or "").strip():
            raise ValueError("final_category is required when action is 'correct'.")
        return self
