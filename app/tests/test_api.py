"""Phase 3 backend tests.

Run from the repository root:
    .\\.venv\\Scripts\\python.exe -m pytest app -v

Tests that need the Transformer weights are skipped when the extracted
model bundle is missing (e.g. on a teammate's machine without the ZIP).
"""

import pytest
from fastapi.testclient import TestClient

from app.backend import settings
from app.backend.classifiers.base import ConfidenceType, PredictionResult
from app.backend.main import app as fastapi_app
from app.backend.services.preprocessing import build_email_text
from app.backend.services.routing import RoutingService

BUNDLE = settings.ROOT / "artifacts" / "nlp" / "cmpe412_transformers"
needs_models = pytest.mark.skipif(not BUNDLE.is_dir(), reason="Transformer model bundle not extracted")

REFUND_EMAIL = {"subject": "Wrong item", "body": "I received the wrong product and would like to request a refund."}


@pytest.fixture(scope="module")
def client():
    # "with" runs the startup code (model loading) once for all tests.
    with TestClient(fastapi_app) as test_client:
        yield test_client


# ------------------------------------------------------------ unit tests
def test_preprocessing_matches_training_rule():
    assert build_email_text("  Invoice query ", " Charged twice. ") == "Invoice query\nCharged twice."
    assert build_email_text(None, "Body only") == "Body only"
    assert build_email_text("Subject only", None) == "Subject only"


def _prediction(confidence):
    return PredictionResult(
        model_key="x", model_name="X", model_family="test", predicted_category="Billing and Payments",
        label_id=1, confidence=confidence,
        confidence_type=ConfidenceType.NONE if confidence is None else ConfidenceType.SOFTMAX,
        class_probabilities=None, inference_time_ms=1.0,
    )


@pytest.fixture(scope="module")
def routing():
    return RoutingService.from_yaml(settings.ROUTING_CONFIG, settings.LABEL_MAPPING, threshold=0.6)


def test_confident_prediction_goes_to_department(routing):
    decision = routing.route(_prediction(0.9))
    assert not decision.needs_human_review
    assert decision.assigned_queue == "billing"
    assert decision.suggested_department == "Billing Department"


def test_low_confidence_goes_to_human_review(routing):
    decision = routing.route(_prediction(0.3))
    assert decision.needs_human_review
    assert decision.assigned_queue == "review"
    assert decision.suggested_department == "Billing Department"  # still shown to the reviewer


def test_missing_confidence_goes_to_human_review(routing):
    decision = routing.route(_prediction(None))
    assert decision.needs_human_review
    assert decision.assigned_queue == "review"


# ------------------------------------------------------------- API tests
def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["models_configured"] >= 2


@needs_models
def test_models_lists_both_transformers(client):
    body = client.get("/models").json()
    statuses = {m["key"]: m["status"] for m in body["models"]}
    assert statuses["distilbert"] == "ready"
    assert statuses["bert"] == "ready"
    assert body["default_model"] == "distilbert"


@needs_models
def test_classify_with_default_model(client):
    response = client.post("/classify", json=REFUND_EMAIL)
    assert response.status_code == 200
    body = response.json()
    prediction = body["prediction"]
    assert prediction["model_name"] == "DistilBERT"
    assert prediction["predicted_category"] == "Returns and Exchanges"
    assert prediction["confidence"] == pytest.approx(0.920048, abs=1e-4)  # verified value, Phase 3a
    assert prediction["confidence_type"] == "softmax"
    assert abs(sum(prediction["class_probabilities"].values()) - 1.0) < 1e-4
    assert prediction["inference_time_ms"] > 0
    assert body["routing"]["suggested_department"] == "Returns & Exchanges Team"
    assert body["routing"]["needs_human_review"] is False


@needs_models
def test_classify_with_bert_matches_person3_reference(client):
    response = client.post("/classify", json={
        "subject": "Invoice query", "body": "My subscription was charged twice this month.", "model_key": "bert",
    })
    prediction = response.json()["prediction"]
    assert prediction["model_name"] == "BERT"
    assert prediction["predicted_category"] == "Billing and Payments"
    # Reference value from results/nlp/bundle_verification.json
    assert prediction["confidence"] == pytest.approx(0.9515731334686279, abs=1e-5)


def test_empty_email_is_rejected(client):
    response = client.post("/classify", json={"subject": "   ", "body": ""})
    assert response.status_code == 422


def test_too_long_subject_is_rejected(client):
    response = client.post("/classify", json={"subject": "x" * 501, "body": "hello"})
    assert response.status_code == 422


def test_unknown_model_returns_404(client):
    response = client.post("/classify", json={**REFUND_EMAIL, "model_key": "does_not_exist"})
    assert response.status_code == 404


# ------------------------------------------------------- Phase 5a: compare
@needs_models
def test_compare_runs_every_ready_model(client):
    response = client.post("/compare", json=REFUND_EMAIL)
    assert response.status_code == 200
    body = response.json()
    assert [r["model_key"] for r in body["results"]] == ["distilbert", "bert"]
    assert all(r["ok"] for r in body["results"])
    voted = sorted(name for names in body["votes"].values() for name in names)
    assert voted == ["BERT", "DistilBERT"]
    assert body["all_agree"] == (len(body["votes"]) == 1)


@needs_models
def test_compare_selected_model_matches_classify(client):
    compared = client.post("/compare", json={**REFUND_EMAIL, "model_keys": ["distilbert"]}).json()
    single = client.post("/classify", json={**REFUND_EMAIL, "model_key": "distilbert"}).json()
    assert compared["results"][0]["prediction"]["confidence"] == pytest.approx(single["prediction"]["confidence"])


def test_compare_unknown_model_returns_404(client):
    response = client.post("/compare", json={**REFUND_EMAIL, "model_keys": ["distilbert", "nope"]})
    assert response.status_code == 404


def test_compare_rejects_empty_email(client):
    assert client.post("/compare", json={"subject": "", "body": " "}).status_code == 422


# ------------------------------------------------------- Phase 5a: metrics
def _person3_comparison():
    import csv
    path = settings.ROOT / "results" / "nlp" / "optimized" / "comparison.csv"
    with path.open(newline="", encoding="utf-8") as f:
        return {row["model"]: row for row in csv.DictReader(f)}


def test_metrics_match_person3_published_results(client):
    """Dashboard values must equal results/nlp/optimized/comparison.csv (Evaluation phase)."""
    published = _person3_comparison()
    metrics = {m["model_key"]: m for m in client.get("/metrics").json()["models"]}
    for key in ("distilbert", "bert"):
        ours, theirs = metrics[key], published[key]
        assert ours["available"], ours["error"]
        for field in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
            assert ours[field] == pytest.approx(float(theirs[field]), abs=1e-9), field
        assert ours["test_rows"] == int(theirs["test_rows"]) == 525
        assert ours["latency"]["median_ms"] == pytest.approx(float(theirs["latency_median_ms"]), abs=1e-9)
        assert ours["latency"]["p95_ms"] == pytest.approx(float(theirs["latency_p95_ms"]), abs=1e-9)
        assert len(ours["confusion_matrix"]) == 5 and sum(map(sum, ours["confusion_matrix"])) == 525


# ----------------------------------------------------- Phase 5a: benchmark
@needs_models
def test_benchmark_measures_each_model(client):
    response = client.post("/benchmark", json={"samples": 8})
    assert response.status_code == 200
    body = response.json()
    assert body["warmup_emails"] == 8
    for item in body["results"]:
        assert item["ok"]
        assert item["latency"]["samples"] == 8
        assert 0 < item["latency"]["median_ms"] <= item["latency"]["p95_ms"]


def test_benchmark_rejects_too_few_samples(client):
    assert client.post("/benchmark", json={"samples": 2}).status_code == 422
