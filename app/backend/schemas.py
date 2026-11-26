"""Request and response formats of the API (Pydantic models).

FastAPI uses these classes to:
  * validate incoming JSON (wrong input -> automatic 422 error with details),
  * convert responses to JSON,
  * generate the interactive documentation at /docs.
"""

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.backend.classifiers.base import ConfidenceType
from app.backend.settings import MAX_BODY_LENGTH, MAX_SUBJECT_LENGTH

# Allow field names that start with "model_" (model_key, model_name, ...).
_ALLOW_MODEL_FIELDS = ConfigDict(protected_namespaces=())


# ----------------------------------------------------------------- requests
class ClassifyRequest(BaseModel):
    model_config = ConfigDict(
        protected_namespaces=(),
        json_schema_extra={"examples": [{
            "subject": "Wrong item",
            "body": "I received the wrong product and would like to request a refund.",
            "model_key": "distilbert",
        }]},
    )

    subject: str | None = Field(default=None, max_length=MAX_SUBJECT_LENGTH, description="Email subject (may be empty).")
    body: str | None = Field(default=None, max_length=MAX_BODY_LENGTH, description="Email body.")
    model_key: str | None = Field(default=None, description="Model to use (see GET /models). Empty = default model.")

    @model_validator(mode="after")
    def require_some_text(self):
        if not (self.subject or "").strip() and not (self.body or "").strip():
            raise ValueError("Provide a non-empty email subject or body.")
        return self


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
