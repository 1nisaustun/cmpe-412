"""API endpoints.

System:          GET /health, GET /models
Classification:  POST /classify, POST /compare
Evaluation:      GET /metrics, POST /benchmark
Human review:    GET /reviews, GET /reviews/{id}, POST /reviews/{id}
"""

import logging
from dataclasses import asdict

from fastapi import APIRouter, HTTPException, Query, Request

from app.backend.classifiers.registry import ModelNotFoundError, ModelRegistry, ModelUnavailableError
from app.backend.schemas import (
    BenchmarkItem, BenchmarkRequest, BenchmarkResponse, ClassifyRequest, ClassifyResponse, CompareItem,
    CompareRequest, CompareResponse, HealthResponse, LatencyOut, ModelInfo, ModelMetrics, ModelsResponse,
    MetricsResponse, PredictionOut, ReviewDecision, ReviewListResponse, ReviewOut, RoutingOut,
)
from app.backend.services import benchmark
from app.backend.services.evaluation import load_evaluation
from app.backend.services.preprocessing import build_email_text
from app.backend.services.review import (
    APPROVED, CORRECTED, PENDING, ReviewAlreadyResolvedError, ReviewNotFoundError, ReviewStore,
)
from app.backend.services.routing import RoutingService
from app.backend.settings import resolve_path

logger = logging.getLogger(__name__)
router = APIRouter()


def _registry(request: Request) -> ModelRegistry:
    return request.app.state.registry


def _routing(request: Request) -> RoutingService:
    return request.app.state.routing


def _reviews(request: Request) -> ReviewStore:
    return request.app.state.reviews


def _check_keys_exist(registry: ModelRegistry, keys: list[str]) -> None:
    """404 for a model key that is not configured at all (a typo, not a loading problem)."""
    for key in keys:
        try:
            registry.entry(key)
        except ModelNotFoundError:
            raise HTTPException(status_code=404, detail=f"Unknown model '{key}'. See GET /models for valid keys.")


def _predict_and_route(request: Request, key: str, text: str) -> tuple[PredictionOut, RoutingOut]:
    """Run one model and the routing rule. Raises ModelUnavailableError or the model's own error."""
    result = _registry(request).get(key).predict(text)
    decision = _routing(request).route(result)
    return PredictionOut(**asdict(result)), RoutingOut(**asdict(decision))


# ------------------------------------------------------------------ system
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
        categories=list(_routing(request).departments),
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


# ---------------------------------------------------------- classification
@router.post("/classify", response_model=ClassifyResponse, tags=["classification"])
def classify(payload: ClassifyRequest, request: Request):
    """Classify one email with one model and decide where it is routed."""
    registry = _registry(request)

    key = payload.model_key or registry.default_key
    if key is None:
        raise HTTPException(status_code=503, detail="No classification model is available. Check GET /models.")
    _check_keys_exist(registry, [key])

    text = build_email_text(payload.subject, payload.body)
    try:
        prediction, routing = _predict_and_route(request, key, text)
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception:
        logger.exception("Model '%s' failed during prediction", key)
        raise HTTPException(status_code=500, detail=f"Model '{key}' failed to classify this email. See the server log.")

    # Human-in-the-Loop: an uncertain prediction opens a ticket in the review queue.
    review_id = None
    if routing.needs_human_review:
        review_id = _reviews(request).create(
            subject=(payload.subject or "").strip(), body=(payload.body or "").strip(),
            model_key=prediction.model_key, model_name=prediction.model_name,
            predicted_category=prediction.predicted_category, confidence=prediction.confidence,
            confidence_type=prediction.confidence_type.value,
            suggested_department=routing.suggested_department, reason=routing.reason,
        )
    return ClassifyResponse(prediction=prediction, routing=routing, review_id=review_id)


@router.post("/compare", response_model=CompareResponse, tags=["classification"])
def compare(payload: CompareRequest, request: Request):
    """Classify the same email with several models. One failing model does not fail the request.

    This is an analysis tool: it does not open review tickets (only POST /classify does).
    """
    registry = _registry(request)
    keys = payload.model_keys or registry.ready_keys()
    if not keys:
        raise HTTPException(status_code=503, detail="No classification model is available. Check GET /models.")
    keys = list(dict.fromkeys(keys))  # drop duplicates, keep order
    _check_keys_exist(registry, keys)

    text = build_email_text(payload.subject, payload.body)
    results, votes = [], {}
    for key in keys:
        name = registry.entry(key).display_name
        try:
            prediction, routing = _predict_and_route(request, key, text)
        except ModelUnavailableError as exc:
            results.append(CompareItem(model_key=key, model_name=name, ok=False, error=str(exc)))
            continue
        except Exception:
            logger.exception("Model '%s' failed during comparison", key)
            results.append(CompareItem(model_key=key, model_name=name, ok=False,
                                       error="The model failed on this email. See the server log."))
            continue
        results.append(CompareItem(model_key=key, model_name=name, ok=True, prediction=prediction, routing=routing))
        votes.setdefault(prediction.predicted_category, []).append(name)

    return CompareResponse(results=results, all_agree=len(votes) == 1, votes=votes)


# -------------------------------------------------------------- evaluation
@router.get("/metrics", response_model=MetricsResponse, tags=["evaluation"])
def metrics(request: Request):
    """Test-set results exported in the Evaluation phase, one entry per configured model.

    Works even when a model's weights are not loaded, because it only reads result files.
    """
    items = []
    for entry in _registry(request).entries():
        base = dict(model_key=entry.key, display_name=entry.display_name, family=entry.family,
                    source=entry.evaluation_dir, latency_note=entry.latency_note)
        if not entry.evaluation_dir:
            items.append(ModelMetrics(**base, available=False, error="No evaluation_dir in models.yaml."))
            continue
        try:
            result = load_evaluation(resolve_path(entry.evaluation_dir))
        except Exception as exc:
            items.append(ModelMetrics(**base, available=False, error=f"{type(exc).__name__}: {exc}"))
            continue
        items.append(ModelMetrics(**base, available=True, **asdict(result)))
    return MetricsResponse(models=items)


@router.post("/benchmark", response_model=BenchmarkResponse, tags=["evaluation"])
def run_benchmark(payload: BenchmarkRequest, request: Request):
    """Measure latency on this machine with Person 3's protocol (8 warm-up + N timed validation emails)."""
    registry = _registry(request)
    keys = list(dict.fromkeys(payload.model_keys or registry.ready_keys()))
    _check_keys_exist(registry, keys)

    results = []
    for key in keys:
        name = registry.entry(key).display_name
        try:
            stats = benchmark.measure(registry.get(key), payload.samples)
        except ModelUnavailableError as exc:
            results.append(BenchmarkItem(model_key=key, model_name=name, ok=False, error=str(exc)))
            continue
        except Exception:
            logger.exception("Benchmark failed for model '%s'", key)
            results.append(BenchmarkItem(model_key=key, model_name=name, ok=False,
                                         error="Benchmark failed. See the server log."))
            continue
        results.append(BenchmarkItem(model_key=key, model_name=name, ok=True, latency=LatencyOut(**asdict(stats))))

    return BenchmarkResponse(hardware=benchmark.hardware_description(),
                             warmup_emails=benchmark.WARMUP_EMAILS, results=results)


# ------------------------------------------------------------ human review
@router.get("/reviews", response_model=ReviewListResponse, tags=["human review"])
def list_reviews(request: Request,
                 status: str | None = Query(default=None, pattern=f"^({PENDING}|{APPROVED}|{CORRECTED})$"),
                 limit: int = Query(default=100, ge=1, le=500)):
    """Review tickets (pending: oldest first; others: newest first) and the count per status."""
    store = _reviews(request)
    return ReviewListResponse(counts=store.counts(),
                              reviews=[ReviewOut(**asdict(r)) for r in store.list(status, limit)])


@router.get("/reviews/{review_id}", response_model=ReviewOut, tags=["human review"])
def get_review(review_id: int, request: Request):
    try:
        return ReviewOut(**asdict(_reviews(request).get(review_id)))
    except ReviewNotFoundError:
        raise HTTPException(status_code=404, detail=f"Review {review_id} not found.")


@router.post("/reviews/{review_id}", response_model=ReviewOut, tags=["human review"])
def decide_review(review_id: int, decision: ReviewDecision, request: Request):
    """A support agent approves the model's category or corrects it. The final category sets the department."""
    store, routing = _reviews(request), _routing(request)
    try:
        ticket = store.get(review_id)
    except ReviewNotFoundError:
        raise HTTPException(status_code=404, detail=f"Review {review_id} not found.")

    if decision.action == "approve":
        status, final_category = APPROVED, ticket.predicted_category
    else:
        status, final_category = CORRECTED, decision.final_category.strip()
        if final_category not in routing.departments:
            raise HTTPException(status_code=422, detail=f"Unknown category '{final_category}'. "
                                f"Valid categories: {', '.join(routing.departments)}")
        if final_category == ticket.predicted_category:
            raise HTTPException(status_code=422, detail="This is the model's own category; use 'approve' instead.")

    try:
        resolved = store.resolve(review_id, status=status, final_category=final_category,
                                 final_department=routing.departments[final_category].name,
                                 note=(decision.note or "").strip() or None)
    except ReviewAlreadyResolvedError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return ReviewOut(**asdict(resolved))
