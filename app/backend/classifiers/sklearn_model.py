"""Adapter for Person 2's classical ML models (notebooks/klasik_ml_modelleri.ipynb).

Each model is one scikit-learn Pipeline (TF-IDF + classifier) saved with joblib
in models/ml/, trained on the `text` column. It is used unchanged: the
pipeline receives the same text as every other model.

Confidence:
  * Naive Bayes, Logistic Regression, Random Forest have predict_proba: the
    highest class probability is the confidence (confidence_type "predict_proba").
    For Random Forest it is the share of trees voting for the class.
  * Linear SVM has no predict_proba. Its decision scores are not
    probabilities, so confidence stays None and the email goes to human review.
"""

import json
from pathlib import Path

from app.backend import settings
from app.backend.classifiers.base import BaseClassifier, ConfidenceType, RawPrediction
from app.backend.settings import resolve_path


class SklearnClassifier(BaseClassifier):
    family = "classical_ml"
    confidence_type = ConfidenceType.PREDICT_PROBA

    def __init__(self, key: str, display_name: str, model_path: str | Path):
        super().__init__(key, display_name)
        self.model_path = resolve_path(model_path)
        self._pipeline = None
        self._labels: list[str] = []
        self._class_ids: list[int] = []

    def load(self) -> None:
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        # Imported here: if scikit-learn is missing, only these models become unavailable.
        import joblib

        # joblib files are pickles and can run code when loaded: load only the
        # team's own model files from this repository.
        pipeline = joblib.load(self.model_path)

        mapping = json.loads(settings.LABEL_MAPPING.read_text(encoding="utf-8"))
        id_to_label = {i: name for name, i in mapping.items()}
        class_ids = [int(c) for c in pipeline.classes_]
        if sorted(class_ids) != sorted(id_to_label):
            raise ValueError(f"Model classes {class_ids} do not match label_mapping.json ids {sorted(id_to_label)}.")

        self._pipeline = pipeline
        self._class_ids = class_ids
        self._labels = [id_to_label[i] for i in sorted(id_to_label)]

    def _predict(self, text: str) -> RawPrediction:
        if hasattr(self._pipeline, "predict_proba"):
            scores = self._pipeline.predict_proba([text])[0]
            by_id = {class_id: float(score) for class_id, score in zip(self._class_ids, scores)}
            label_id = max(by_id, key=by_id.get)
            return RawPrediction(
                label_id=label_id,
                label=self._labels[label_id],
                confidence=by_id[label_id],
                class_probabilities={self._labels[i]: by_id[i] for i in sorted(by_id)},
            )
        # No probabilities (Linear SVM): label only, no invented confidence.
        label_id = int(self._pipeline.predict([text])[0])
        return RawPrediction(label_id=label_id, label=self._labels[label_id])
