"""FastAPI application entry point.

Run from the repository root:
    .\\.venv\\Scripts\\python.exe -m uvicorn app.backend.main:app --port 8000

Then open http://127.0.0.1:8000/docs for the interactive API documentation.
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import RedirectResponse

from app.backend import settings
from app.backend.api.routes import router
from app.backend.classifiers.registry import ModelRegistry
from app.backend.services.review import ReviewStore
from app.backend.services.routing import RoutingService

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs once at startup: load configuration and models, then serve requests."""
    # Routing config first: it is cheap and a mistake there should stop startup.
    app.state.routing = RoutingService.from_yaml(
        settings.ROUTING_CONFIG, settings.LABEL_MAPPING, settings.CONFIDENCE_THRESHOLD,
    )
    app.state.reviews = ReviewStore(settings.REVIEW_DB)   # creates the SQLite file on first run
    registry = ModelRegistry.from_yaml(settings.MODELS_CONFIG)
    registry.load_all()  # models are loaded once and reused for every request
    app.state.registry = registry
    logger.info("Ready: %d of %d models loaded. HITL threshold = %.2f",
                len(registry.ready_keys()), len(registry.entries()), settings.CONFIDENCE_THRESHOLD)
    yield


app = FastAPI(
    title="Intelligent Customer Support Email Router",
    description=(
        "Classifies customer support emails into five categories, routes them to a "
        "support department, and flags uncertain predictions for human review. "
        "CMPE412 Group 9 – CRISP-DM Deployment phase."
    ),
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(router)


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")
