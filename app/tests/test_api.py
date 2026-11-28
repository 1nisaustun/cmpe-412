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
def client(tmp_path_factory):
    # Use a throw-away review database, never the real app/data/reviews.db.
    original_db = settings.REVIEW_DB
    settings.REVIEW_DB = tmp_path_factory.mktemp("reviews") / "reviews.db"
    # "with" runs the startup code (model loading) once for all tests.
    with TestClient(fastapi_app) as test_client:
        yield test_client
    settings.REVIEW_DB = original_db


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
    ready = client.get("/models").json()
    ready_keys = [m["key"] for m in ready["models"] if m["status"] == "ready"]
    assert [r["model_key"] for r in body["results"]] == ready_keys   # LLMs too, if Ollama runs
    assert {"distilbert", "bert"} <= set(ready_keys)
    assert all(r["ok"] for r in body["results"])
    voted = [name for names in body["votes"].values() for name in names]
    assert len(voted) == len(ready_keys)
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
def _published(relative_path, key_column):
    import csv
    with (settings.ROOT / relative_path).open(newline="", encoding="utf-8") as f:
        return {row[key_column]: row for row in csv.DictReader(f)}


# model key in models.yaml -> (author's published comparison file, its key column, its row name)
PUBLISHED = {
    "distilbert": ("results/nlp/optimized/comparison.csv", "model", "distilbert"),
    "bert": ("results/nlp/optimized/comparison.csv", "model", "bert"),
    "llm_zero_shot": ("results/llm/comparison.csv", "method", "qwen2.5-3b_zero_shot"),
    "llm_few_shot": ("results/llm/comparison.csv", "method", "qwen2.5-3b_few_shot"),
}


@pytest.mark.parametrize("model_key", list(PUBLISHED))
def test_metrics_match_each_authors_published_results(client, model_key):
    """Dashboard values must equal the numbers each workstream published (Evaluation phase)."""
    path, key_column, row_name = PUBLISHED[model_key]
    theirs = _published(path, key_column)[row_name]
    ours = {m["model_key"]: m for m in client.get("/metrics").json()["models"]}[model_key]
    assert ours["available"], ours["error"]
    for field in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
        assert ours[field] == pytest.approx(float(theirs[field]), abs=1e-9), field
    assert ours["test_rows"] == int(theirs["test_rows"]) == 525
    assert ours["no_prediction"] == int(theirs.get("parse_errors") or 0)
    assert len(ours["confusion_matrix"]) == 5 and sum(map(sum, ours["confusion_matrix"])) == 525


def test_metrics_latency_matches_person3():
    published = _published("results/nlp/optimized/comparison.csv", "model")["distilbert"]
    from app.backend.services.evaluation import load_evaluation
    latency = load_evaluation(settings.ROOT / "results/nlp/optimized/distilbert").latency
    assert latency.median_ms == pytest.approx(float(published["latency_median_ms"]), abs=1e-9)
    assert latency.p95_ms == pytest.approx(float(published["latency_p95_ms"]), abs=1e-9)


def test_metrics_llm_latency_from_responses():
    """Person 4's per-email seconds (responses.jsonl) -> latency; mean matches their comparison.csv."""
    import json
    import statistics
    from app.backend.services.evaluation import load_evaluation
    folder = settings.ROOT / "results/llm/qwen2.5-3b_zero_shot"
    latency = load_evaluation(folder).latency
    assert latency.samples == 525
    with (folder / "responses.jsonl").open(encoding="utf-8") as f:
        seconds = [json.loads(line)["seconds"] for line in f if line.strip()]
    published = _published("results/llm/comparison.csv", "method")["qwen2.5-3b_zero_shot"]
    assert statistics.fmean(seconds) == pytest.approx(float(published["mean_seconds_per_email"]), abs=1e-9)
    assert latency.median_ms == pytest.approx(statistics.median(seconds) * 1000)


# ---------------------------------------------- Person 4: LLM adapter (no Ollama needed)
def test_llm_prediction_has_no_confidence_and_goes_to_review(routing, monkeypatch):
    from app.backend.classifiers.llm import LLMClassifier
    from src.llm import classifier as llm_module

    adapter = LLMClassifier("llm_zero_shot", "Qwen2.5-3B (zero-shot)", mode="zero_shot")
    adapter._llm = llm_module  # what load() sets after checking that Ollama is running
    monkeypatch.setattr(llm_module, "classify", lambda text, mode, examples, model: {"label_id": 1, "raw": []})

    result = adapter.predict("Invoice query\nMy card was charged twice.")
    assert result.predicted_category == "Billing and Payments"
    assert result.confidence is None and result.class_probabilities is None
    assert result.confidence_type == ConfidenceType.NONE
    decision = routing.route(result)
    assert decision.needs_human_review and decision.assigned_queue == "review"


def test_llm_unavailable_without_ollama_does_not_block_other_models(client):
    models = {m["key"]: m for m in client.get("/models").json()["models"]}
    for key in ("llm_zero_shot", "llm_few_shot"):
        assert models[key]["family"] == "llm"
        if models[key]["status"] != "ready":
            assert "Ollama" in models[key]["error"]
    assert client.get("/health").json()["models_ready"] >= 1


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


# ---------------------------------------------- Phase 5b: human review queue
VAGUE_EMAIL = {"subject": "Question about my order",
               "body": "Hi, I have a question about my recent order. Can someone contact me?"}


def test_default_threshold_is_validation_selected_value():
    import os
    if "HITL_CONFIDENCE_THRESHOLD" not in os.environ:
        assert settings.CONFIDENCE_THRESHOLD == 0.70


@needs_models
def test_confident_prediction_opens_no_ticket(client):
    body = client.post("/classify", json=REFUND_EMAIL).json()       # DistilBERT 0.92
    assert body["routing"]["needs_human_review"] is False
    assert body["review_id"] is None


@needs_models
def test_uncertain_prediction_opens_pending_ticket(client):
    body = client.post("/classify", json=VAGUE_EMAIL).json()        # DistilBERT ~0.51
    assert body["routing"]["needs_human_review"] is True
    ticket = client.get(f"/reviews/{body['review_id']}").json()
    assert ticket["status"] == "pending"
    assert ticket["predicted_category"] == body["prediction"]["predicted_category"]
    assert ticket["confidence"] == pytest.approx(body["prediction"]["confidence"])
    assert ticket["subject"] == VAGUE_EMAIL["subject"]
    pending = client.get("/reviews", params={"status": "pending"}).json()
    assert body["review_id"] in [r["id"] for r in pending["reviews"]]
    assert pending["counts"]["pending"] >= 1


@needs_models
def test_compare_opens_no_ticket(client):
    before = client.get("/reviews").json()["counts"]
    client.post("/compare", json=VAGUE_EMAIL)
    assert client.get("/reviews").json()["counts"] == before


@needs_models
def test_approve_keeps_model_category(client):
    review_id = client.post("/classify", json=VAGUE_EMAIL).json()["review_id"]
    ticket = client.post(f"/reviews/{review_id}", json={"action": "approve"}).json()
    assert ticket["status"] == "approved"
    assert ticket["final_category"] == ticket["predicted_category"]
    assert ticket["final_department"] and ticket["reviewed_at"]


@needs_models
def test_correct_sets_new_category_and_department(client):
    review_id = client.post("/classify", json=VAGUE_EMAIL).json()["review_id"]
    predicted = client.get(f"/reviews/{review_id}").json()["predicted_category"]
    new = "Sales and Pre-Sales" if predicted != "Sales and Pre-Sales" else "Technical Support"
    ticket = client.post(f"/reviews/{review_id}",
                         json={"action": "correct", "final_category": new, "note": "checked by agent"}).json()
    assert ticket["status"] == "corrected"
    assert ticket["final_category"] == new
    assert ticket["final_department"] == ("Sales Team" if new == "Sales and Pre-Sales" else "Technical Support Team")
    assert ticket["reviewer_note"] == "checked by agent"


@needs_models
def test_ticket_cannot_be_resolved_twice(client):
    review_id = client.post("/classify", json=VAGUE_EMAIL).json()["review_id"]
    assert client.post(f"/reviews/{review_id}", json={"action": "approve"}).status_code == 200
    assert client.post(f"/reviews/{review_id}", json={"action": "approve"}).status_code == 409


@needs_models
def test_invalid_corrections_are_rejected(client):
    review_id = client.post("/classify", json=VAGUE_EMAIL).json()["review_id"]
    predicted = client.get(f"/reviews/{review_id}").json()["predicted_category"]
    assert client.post(f"/reviews/{review_id}", json={"action": "correct"}).status_code == 422
    assert client.post(f"/reviews/{review_id}",
                       json={"action": "correct", "final_category": "Marketing"}).status_code == 422
    assert client.post(f"/reviews/{review_id}",
                       json={"action": "correct", "final_category": predicted}).status_code == 422
    assert client.get(f"/reviews/{review_id}").json()["status"] == "pending"   # still open


def test_unknown_review_returns_404(client):
    assert client.get("/reviews/999999").status_code == 404
    assert client.post("/reviews/999999", json={"action": "approve"}).status_code == 404


def test_review_list_rejects_unknown_status(client):
    assert client.get("/reviews", params={"status": "deleted"}).status_code == 422


# ------------------------------------------- Person 2: classical ML models
ML_MODELS = {  # model key -> (folder in results/ml, row name in ml_results.csv)
    "svm_linear": ("svm_linear", "SVM (Linear)"),
    "logistic_regression": ("logistic_regression", "Logistic Regression"),
    "random_forest": ("random_forest", "Random Forest"),
    "naive_bayes": ("naive_bayes", "Naive Bayes"),
}


@pytest.mark.parametrize("model_key", list(ML_MODELS))
def test_ml_metrics_match_person2_published_results(client, model_key):
    theirs = _published("results/ml/ml_results.csv", "Model")[ML_MODELS[model_key][1]]
    ours = {m["model_key"]: m for m in client.get("/metrics").json()["models"]}[model_key]
    assert ours["available"], ours["error"]
    pairs = {"accuracy": "Accuracy", "macro_precision": "Precision (macro)",
             "macro_recall": "Recall (macro)", "macro_f1": "F1 (macro)"}
    for field, column in pairs.items():
        assert ours[field] == pytest.approx(float(theirs[column]), abs=1e-9), field
    assert ours["test_rows"] == 525 and ours["no_prediction"] == 0


def test_ml_models_are_ready(client):
    models = {m["key"]: m for m in client.get("/models").json()["models"]}
    for key in ML_MODELS:
        assert models[key]["status"] == "ready", models[key]["error"]
        assert models[key]["family"] == "classical_ml"


def _test_texts():
    """Test emails as stored in git (LF line endings; a Windows checkout may add CR)."""
    import csv
    with (settings.ROOT / "data/processed/test.csv").open(newline="", encoding="utf-8") as f:
        return [row["text"].replace("\r\n", "\n") for row in csv.DictReader(f)]


@pytest.mark.parametrize("model_key", list(ML_MODELS))
def test_ml_adapter_reproduces_person2_test_predictions(model_key):
    """The app's own prediction path gives Person 2's exported label (and probability) for all 525 test emails."""
    import csv
    from app.backend.classifiers.sklearn_model import SklearnClassifier
    folder = ML_MODELS[model_key][0]
    adapter = SklearnClassifier(model_key, model_key, f"models/ml/{folder}.joblib")
    adapter.load()
    with (settings.ROOT / f"results/ml/{folder}/test_predictions.csv").open(newline="", encoding="utf-8") as f:
        exported = list(csv.DictReader(f))
    for text, row in zip(_test_texts(), exported, strict=True):
        result = adapter.predict(text)
        assert result.label_id == int(row["predicted_label_id"])
        if row["confidence"]:
            assert result.confidence == pytest.approx(float(row["confidence"]), abs=1e-9)
            assert result.confidence_type == ConfidenceType.PREDICT_PROBA
        else:
            assert result.confidence is None and result.class_probabilities is None
            assert result.confidence_type == ConfidenceType.NONE


def test_svm_prediction_goes_to_human_review(client):
    body = client.post("/classify", json={**REFUND_EMAIL, "model_key": "svm_linear"}).json()
    assert body["prediction"]["confidence"] is None
    assert body["prediction"]["confidence_type"] == "none"
    assert body["routing"]["needs_human_review"] is True
    assert body["review_id"] is not None


def test_logistic_regression_returns_probabilities(client):
    prediction = client.post("/classify", json={**REFUND_EMAIL, "model_key": "logistic_regression"}).json()["prediction"]
    assert prediction["confidence_type"] == "predict_proba"
    assert abs(sum(prediction["class_probabilities"].values()) - 1.0) < 1e-9
    assert prediction["confidence"] == pytest.approx(max(prediction["class_probabilities"].values()))
