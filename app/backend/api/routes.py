"""API endpoints.

Phase 3: GET /health, GET /models, POST /classify.
Later phases add /compare, /metrics and /reviews.
"""

import logging
from dataclasses import asdict

from fastapi import APIRouter, HTTPException, Request

from app.backend.classifiers.registry import ModelNotFoundError, ModelRegistry, ModelUnavailableError
from app.backend.schemas import (
    ClassifyRequest, ClassifyResponse, HealthResponse, ModelInfo, ModelsResponse, PredictionOut, RoutingOut,
)
from app.backend.services.preprocessing import build_email_text
from app.backend.services.routing import RoutingService

logger = logging.getLogger(__name__)
router = APIRouter()


def _registry(request: Request) -> ModelRegistry:
    return request.app.state.registry


def _routing(request: Request) -> RoutingService:
    return request.app.state.routing


@router.get("/health", response_model=HealthResponse, tags=["system"])
def health(request: Request):
    """Is the service running, and how many models are ready?"""
    registry = _registry(request)
    ready = len(registry.ready_keys())
    return HealthResponse(
        status="ok" if ready else "degraded",
        models_ready=ready,
        models_configured=len(registry.entries()),
        confidence_threshold=_routing(request).threshold,
    )


@router.get("/models", response_model=ModelsResponse, tags=["system"])
def list_models(request: Request):
    """All configured models with their status (and the reason if unavailable)."""
    registry = _registry(request)
    default = registry.default_key
    return ModelsResponse(
        default_model=default,
        models=[
            ModelInfo(key=e.key, display_name=e.display_name, family=e.family, status=e.status,
                      is_default=e.key == default, error=e.error, load_time_s=e.load_time_s)
            for e in registry.entries()
        ],
    )


@router.post("/classify", response_model=ClassifyResponse, tags=["classification"])
def classify(payload: ClassifyRequest, request: Request):
    """Classify one email with one model and decide where it is routed."""
    registry = _registry(request)

    key = payload.model_key or registry.default_key
    if key is None:
        raise HTTPException(status_code=503, detail="No classification model is available. Check GET /models.")
    try:
        classifier = registry.get(key)
    except ModelNotFoundError:
        raise HTTPException(status_code=404, detail=f"Unknown model '{key}'. See GET /models for valid keys.")
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    text = build_email_text(payload.subject, payload.body)
    try:
        result = classifier.predict(text)
    except Exception:
        logger.exception("Model '%s' failed during prediction", key)
        raise HTTPException(status_code=500, detail=f"Model '{key}' failed to classify this email. See the server log.")

    decision = _routing(request).route(result)
    return ClassifyResponse(prediction=PredictionOut(**asdict(result)), routing=RoutingOut(**asdict(decision)))
