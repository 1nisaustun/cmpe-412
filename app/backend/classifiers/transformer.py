"""Adapter for Person 3's fine-tuned Transformer models (DistilBERT, BERT).

Reuses src/nlp/inference.py unchanged: load_email_classifier() loads the model
and checks its class IDs against the packaged label mapping, and
EmailClassifier.predict() returns label_id, label, confidence (raw softmax
maximum, uncalibrated) and class_probabilities.
"""

from pathlib import Path

from app.backend.classifiers.base import BaseClassifier, ConfidenceType, RawPrediction
from app.backend.settings import resolve_path


class TransformerClassifier(BaseClassifier):
    family = "transformer"
    confidence_type = ConfidenceType.SOFTMAX

    def __init__(self, key: str, display_name: str, bundle_dir: str | Path,
                 model_name: str, device: str | None = None):
        super().__init__(key, display_name)
        self.bundle_dir = resolve_path(bundle_dir)
        self.model_name = model_name
        self.device = device
        self._router = None

    def load(self) -> None:
        if not self.bundle_dir.is_dir():
            raise FileNotFoundError(
                f"Model bundle not found at {self.bundle_dir}. Download "
                "CMPE412_Group9_Transformer_Models.zip and extract it under artifacts/nlp/."
            )
        # Imported here rather than at the top of the file: if torch or
        # transformers are missing, only this model becomes unavailable and the
        # API still starts.
        from src.nlp.inference import load_email_classifier

        self._router = load_email_classifier(self.bundle_dir, model_name=self.model_name, device=self.device)
        # Warm-up: PyTorch's first prediction is several times slower than later ones.
        # Doing it here keeps that delay out of the first real request (and the demo).
        self._router.predict("Warm-up\nThis text only initializes the model.")

    def _predict(self, text: str) -> RawPrediction:
        output = self._router.predict(text)
        return RawPrediction(
            label_id=output["label_id"],
            label=output["label"],
            confidence=output["confidence"],
            class_probabilities=output["class_probabilities"],
        )
