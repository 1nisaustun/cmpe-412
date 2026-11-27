"""Adapter for Person 4's LLM classifier (Qwen2.5 via a local Ollama server).

Reuses src/llm/classifier.py unchanged: same prompts, few-shot examples,
temperature 0 and JSON-constrained answer as the evaluated experiments
(docs/llm/README.md). The LLM gives no probabilities, so confidence and
class_probabilities stay None and routing sends the email to human review.
"""

import json
import urllib.request

from app.backend.classifiers.base import BaseClassifier, ConfidenceType, RawPrediction


class LLMClassifier(BaseClassifier):
    family = "llm"
    confidence_type = ConfidenceType.NONE

    def __init__(self, key: str, display_name: str, mode: str, model: str = "qwen2.5:3b"):
        super().__init__(key, display_name)
        if mode not in ("zero_shot", "few_shot"):
            raise ValueError(f"mode must be 'zero_shot' or 'few_shot', got {mode!r}")
        self.mode = mode
        self.model = model
        self._llm = None
        self._examples = None

    def load(self) -> None:
        from src.llm import classifier as llm

        # Fail at startup (model shown as unavailable) if Ollama is down or the model is not pulled.
        try:
            with urllib.request.urlopen(f"{llm.OLLAMA_URL}/api/tags", timeout=5) as resp:
                pulled = {m["name"] for m in json.loads(resp.read())["models"]}
        except OSError as exc:
            raise RuntimeError(f"Ollama is not reachable at {llm.OLLAMA_URL}. Start Ollama first.") from exc
        if self.model not in pulled:
            raise RuntimeError(f"Ollama model '{self.model}' is not pulled. Run: ollama pull {self.model}")
        self._llm = llm
        if self.mode == "few_shot":
            self._examples = llm.select_few_shot(llm.read_split("train"))

    def _predict(self, text: str) -> RawPrediction:
        result = self._llm.classify(text, self.mode, self._examples, self.model)
        if result["label_id"] is None:
            raise RuntimeError(f"LLM returned no valid category after retry: {result['raw']}")
        return RawPrediction(label_id=result["label_id"], label=self._llm.LABELS[result["label_id"]])
