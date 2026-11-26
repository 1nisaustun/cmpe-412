"""The common interface every classifier in the system implements.

Each team member's model is wrapped in an *adapter*: a small subclass of
BaseClassifier. The API, routing and UI only talk to this interface, so a new
model is added by writing one adapter, without changing the rest of the system.

An adapter implements two methods:
    load()          load weights/files once at startup
    _predict(text)  return the model's own output as a RawPrediction

Timing and conversion to the shared PredictionResult format happen once, here,
so every model is measured the same way.
"""

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum


class ConfidenceType(str, Enum):
    """Where a confidence score comes from, so the UI can label it honestly."""

    SOFTMAX = "softmax"              # Transformer softmax output (uncalibrated)
    PREDICT_PROBA = "predict_proba"  # scikit-learn predict_proba
    LLM_REPORTED = "llm_reported"    # score stated by an LLM in its answer
    NONE = "none"                    # model provides no score


@dataclass(frozen=True)
class RawPrediction:
    """What an adapter returns: only what the model really produced.

    Leave confidence / class_probabilities as None when the model has none.
    Never fill them with an invented value.
    """

    label_id: int
    label: str
    confidence: float | None = None
    class_probabilities: dict[str, float] | None = None


@dataclass(frozen=True)
class PredictionResult:
    """The shared output format for every model in the system."""

    model_key: str
    model_name: str
    model_family: str
    predicted_category: str
    label_id: int
    confidence: float | None
    confidence_type: ConfidenceType
    class_probabilities: dict[str, float] | None
    inference_time_ms: float


class BaseClassifier(ABC):
    """Base class for all model adapters."""

    #: "transformer", "classical_ml" or "llm"; set by each adapter class.
    family: str = "unknown"
    #: What kind of confidence this model family produces.
    confidence_type: ConfidenceType = ConfidenceType.NONE

    def __init__(self, key: str, display_name: str):
        self.key = key
        self.display_name = display_name

    @abstractmethod
    def load(self) -> None:
        """Load the model once. Raise an exception if it cannot be loaded."""

    @abstractmethod
    def _predict(self, text: str) -> RawPrediction:
        """Classify one preprocessed email text (subject + newline + body)."""

    def predict(self, text: str) -> PredictionResult:
        """Classify `text`, measure the time, and return the shared format."""
        start = time.perf_counter()
        raw = self._predict(text)
        elapsed_ms = (time.perf_counter() - start) * 1000

        return PredictionResult(
            model_key=self.key,
            model_name=self.display_name,
            model_family=self.family,
            predicted_category=raw.label,
            label_id=raw.label_id,
            confidence=raw.confidence,
            # A model family that normally has scores may still return none.
            confidence_type=self.confidence_type if raw.confidence is not None else ConfidenceType.NONE,
            class_probabilities=raw.class_probabilities,
            inference_time_ms=round(elapsed_ms, 3),
        )
