"""Small HTTP client the Streamlit UI uses to talk to the FastAPI backend.

The UI never imports models directly: every prediction goes through the API,
exactly as another system (e.g. a mail server) would use it.
"""

import os

import requests

# Override with:  $env:BACKEND_URL = "http://127.0.0.1:9000"
BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")

# Seconds to wait for an answer. LLM models need ~3 s per email (the first
# few-shot request ~20 s), so prediction calls get more time than status calls.
STATUS_TIMEOUT_S = 15
PREDICT_TIMEOUT_S = 180
BENCHMARK_TIMEOUT_S = 1800


class ApiError(Exception):
    """A backend problem, with a message that can be shown to the user."""


def _request(method: str, path: str, timeout: float = STATUS_TIMEOUT_S, **kwargs) -> dict:
    try:
        response = requests.request(method, f"{BACKEND_URL}{path}", timeout=timeout, **kwargs)
    except requests.ConnectionError:
        raise ApiError(f"Cannot reach the backend at {BACKEND_URL}. Is the FastAPI server running?")
    except requests.Timeout:
        raise ApiError("The backend did not answer in time.")

    if response.ok:
        return response.json()
    raise ApiError(_error_message(response))


def _error_message(response: requests.Response) -> str:
    """Turn FastAPI's error JSON into one readable sentence."""
    try:
        detail = response.json().get("detail")
    except ValueError:
        return f"Backend error {response.status_code}."
    if isinstance(detail, list):  # 422 validation errors: a list of problems
        messages = [item.get("msg", str(item)).removeprefix("Value error, ") for item in detail]
        return "Invalid input: " + "; ".join(messages)
    return f"{detail} (HTTP {response.status_code})"


def get_health() -> dict:
    return _request("GET", "/health")


def get_models() -> dict:
    return _request("GET", "/models")


def classify(subject: str, body: str, model_key: str | None) -> dict:
    return _request("POST", "/classify", timeout=PREDICT_TIMEOUT_S,
                    json={"subject": subject, "body": body, "model_key": model_key})


def compare(subject: str, body: str, model_keys: list[str] | None) -> dict:
    return _request("POST", "/compare", timeout=PREDICT_TIMEOUT_S,
                    json={"subject": subject, "body": body, "model_keys": model_keys})


def get_metrics() -> dict:
    return _request("GET", "/metrics")


def list_reviews(status: str | None = None) -> dict:
    return _request("GET", "/reviews", params={"status": status} if status else None)


def decide_review(review_id: int, action: str, final_category: str | None = None, note: str | None = None) -> dict:
    return _request("POST", f"/reviews/{review_id}",
                    json={"action": action, "final_category": final_category, "note": note})


def run_benchmark(model_keys: list[str] | None = None, samples: int = 64) -> dict:
    return _request("POST", "/benchmark", timeout=BENCHMARK_TIMEOUT_S,
                    json={"model_keys": model_keys, "samples": samples})
