"""Offline inference from a fine-tuned, self-contained checkpoint directory."""

import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer


class EmailClassifier:
    """Create once at service startup and reuse for every request."""

    def __init__(self, model_dir, device=None):
        directory = Path(model_dir)
        if not directory.is_dir():
            raise FileNotFoundError(f"Missing exported model directory: {directory}")
        self.device = torch.device(device or ("mps" if torch.backends.mps.is_available() else "cpu"))
        config = AutoConfig.from_pretrained(directory, local_files_only=True)
        deberta = config.model_type == "deberta-v2"
        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, use_fast=not deberta)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            directory, config=config, local_files_only=True, use_safetensors=True,
            attn_implementation="eager" if deberta else "sdpa",
        ).to(self.device).eval()
        self.max_length = self.model.config.email_max_length
        self.labels = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]

    @torch.inference_mode()
    def probabilities(self, texts):
        batch = self.tokenizer(texts, padding=True, truncation=True, max_length=self.max_length,
                               return_tensors="pt").to(self.device)
        return self.model(**batch).logits.softmax(dim=-1).cpu().numpy()

    def predict(self, text):
        """Classify a combined subject and body. Confidence is a raw softmax probability."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Supply a non-empty email subject or body.")
        scores = self.probabilities([text])[0]
        index = int(scores.argmax())
        return {
            "label_id": index, "label": self.labels[index], "confidence": float(scores[index]),
            "class_probabilities": dict(zip(self.labels, map(float, scores), strict=True)),
        }

    def predict_email(self, subject: str | None, body: str | None) -> dict:
        """Classify one incoming email. Either field may be missing."""
        return self.predict(f"{(subject or '').strip()}\n{(body or '').strip()}".strip())


def load_email_classifier(bundle_dir, model_name=None, device=None):
    """Load one router from the extracted team ZIP. Reuse the returned instance."""
    root = Path(bundle_dir)
    selection = json.loads((root / "selection.json").read_text(encoding="utf-8"))
    name = selection["integration_model"] if model_name is None else model_name
    if name not in selection["models"]:
        raise ValueError(f"Choose one of the packaged models: {', '.join(selection['models'])}.")
    router = EmailClassifier(root / selection["models"][name]["bundle_subdir"], device)
    mapping = json.loads((root / "label_mapping.json").read_text(encoding="utf-8"))
    if {label: i for i, label in enumerate(router.labels)} != mapping:
        raise ValueError("The model class IDs differ from the packaged label mapping.")
    return router


@torch.inference_mode()
def reference_probabilities(model, tokenizer, texts, device):
    model.eval()
    batch = tokenizer(texts, truncation=True, padding=True, max_length=model.config.email_max_length,
                      return_tensors="pt").to(device)
    return model(**batch).logits.softmax(dim=-1).cpu().numpy()


def verify_reload(directory, texts, expected, mapping, device):
    restored = EmailClassifier(directory, device)
    observed = restored.probabilities(texts)
    np.testing.assert_allclose(observed, expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(observed.argmax(axis=1), expected.argmax(axis=1))
    expected_labels = sorted(mapping, key=mapping.get)
    if restored.labels != expected_labels:
        raise ValueError("Exported class order differs from the source mapping.")
    prediction = restored.predict(texts[0])
    scores = prediction["class_probabilities"]
    assert list(scores) == expected_labels and np.isclose(sum(scores.values()), 1.0)
    assert mapping[prediction["label"]] == prediction["label_id"]
    assert np.isclose(prediction["confidence"], max(scores.values()))
    return {"examples": len(texts), "max_abs_probability_error": float(np.abs(expected - observed).max()),
            "labels_matched": True, "prediction_api_checked": True}
