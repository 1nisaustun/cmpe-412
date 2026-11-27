"""Model registry: reads app/config/models.yaml, loads every model, and hands
the API a model by its key.

A model that fails to load does not stop the application. It is kept in the
registry with status "unavailable" and the reason, so GET /models can show it.
"""

import importlib
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import yaml

from app.backend.classifiers.base import BaseClassifier

logger = logging.getLogger(__name__)

# adapter name in models.yaml -> "module.ClassName".
# Classes are imported only when a model uses them, so a missing library
# (e.g. scikit-learn) only affects the models that need it.
ADAPTERS: dict[str, str] = {
    "transformer": "app.backend.classifiers.transformer.TransformerClassifier",
    # "sklearn": "app.backend.classifiers.sklearn_model.SklearnClassifier",   # Person 2
    "llm": "app.backend.classifiers.llm.LLMClassifier",                       # Person 4
}

READY = "ready"
UNAVAILABLE = "unavailable"
DISABLED = "disabled"


class ModelNotFoundError(KeyError):
    """No model with this key is configured."""


class ModelUnavailableError(RuntimeError):
    """The model is configured but could not be loaded (or is disabled)."""


@dataclass
class ModelEntry:
    key: str
    display_name: str
    adapter: str
    params: dict
    enabled: bool = True
    is_default: bool = False
    evaluation_dir: str | None = None
    latency_note: str | None = None
    family: str = "unknown"
    status: str = UNAVAILABLE
    error: str | None = None
    load_time_s: float | None = None
    classifier: BaseClassifier | None = None


class ModelRegistry:
    def __init__(self, entries: list[ModelEntry]):
        keys = [e.key for e in entries]
        duplicates = {k for k in keys if keys.count(k) > 1}
        if duplicates:
            raise ValueError(f"Duplicate model keys in models.yaml: {sorted(duplicates)}")
        self._entries = {e.key: e for e in entries}

    @classmethod
    def from_yaml(cls, path: Path) -> "ModelRegistry":
        config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        entries = [
            ModelEntry(
                key=item["key"],
                display_name=item.get("display_name", item["key"]),
                adapter=item["adapter"],
                params=item.get("params") or {},
                enabled=item.get("enabled", True),
                is_default=item.get("default", False),
                evaluation_dir=item.get("evaluation_dir"),
                latency_note=item.get("latency_note"),
            )
            for item in config.get("models") or []
        ]
        return cls(entries)

    def load_all(self) -> None:
        """Load every enabled model; record failures instead of raising."""
        for entry in self._entries.values():
            if not entry.enabled:
                entry.status = DISABLED
                continue
            start = time.perf_counter()
            try:
                adapter_class = self._adapter_class(entry.adapter)
                entry.family = adapter_class.family
                classifier = adapter_class(entry.key, entry.display_name, **entry.params)
                classifier.load()
            except Exception as exc:  # any failure -> model unavailable, app keeps running
                entry.status = UNAVAILABLE
                entry.error = f"{type(exc).__name__}: {exc}"
                logger.error("Model '%s' could not be loaded: %s", entry.key, entry.error)
                continue
            entry.classifier = classifier
            entry.status = READY
            entry.load_time_s = round(time.perf_counter() - start, 2)
            logger.info("Model '%s' loaded in %.2f s", entry.key, entry.load_time_s)

    @staticmethod
    def _adapter_class(name: str) -> type[BaseClassifier]:
        if name not in ADAPTERS:
            raise ValueError(f"Unknown adapter '{name}'. Known adapters: {', '.join(ADAPTERS)}")
        module_name, class_name = ADAPTERS[name].rsplit(".", 1)
        return getattr(importlib.import_module(module_name), class_name)

    def entries(self) -> list[ModelEntry]:
        return list(self._entries.values())

    def entry(self, key: str) -> ModelEntry:
        if key not in self._entries:
            raise ModelNotFoundError(key)
        return self._entries[key]

    def ready_keys(self) -> list[str]:
        return [e.key for e in self._entries.values() if e.status == READY]

    @property
    def default_key(self) -> str | None:
        """The configured default model if it is ready, otherwise the first ready model."""
        ready = self.ready_keys()
        for entry in self._entries.values():
            if entry.is_default and entry.key in ready:
                return entry.key
        return ready[0] if ready else None

    def get(self, key: str) -> BaseClassifier:
        entry = self._entries.get(key)
        if entry is None:
            raise ModelNotFoundError(key)
        if entry.status != READY:
            reason = entry.error or "the model is disabled in models.yaml"
            raise ModelUnavailableError(f"Model '{key}' is not available: {reason}")
        return entry.classifier
