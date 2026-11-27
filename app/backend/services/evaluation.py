"""Read each model's test-set evaluation results for the Dashboard.

Source: `test_predictions.csv`, the row-level test predictions every workstream
exports in the same format (Person 3: results/nlp/optimized/<model>/,
Person 4: results/llm/<experiment>/):

    test_row_index, text_sha256, true_label_id, true_label,
    predicted_label_id, predicted_label, confidence, prob_0 .. prob_4

The app does not run the models on the test set again. It only counts the
exported predictions; the tests check that the resulting numbers equal each
author's published results (results/nlp/optimized/comparison.csv,
results/llm/comparison.csv).

Definitions (same as scikit-learn with zero_division=0):
  accuracy   = correct predictions / all test emails
  precision  = correct predictions of a class / predictions of that class
  recall     = correct predictions of a class / true emails of that class
  macro P/R/F1 = unweighted mean over the five classes
A row without a predicted label (e.g. an LLM answer that could not be parsed)
counts as wrong.

Latency (optional), measured by the model's author:
  latency.csv      column latency_ms, one row per timed email (Person 3)
  responses.jsonl  field "seconds" per email (Person 4's LLM runs)
"""

import csv
import json
import statistics
from dataclasses import dataclass
from pathlib import Path

from app.backend import settings

PREDICTIONS_FILE = "test_predictions.csv"
LATENCY_CSV = "latency.csv"
LATENCY_JSONL = "responses.jsonl"


@dataclass(frozen=True)
class ClassMetrics:
    label_id: int
    label: str
    precision: float
    recall: float
    f1: float
    support: int


@dataclass(frozen=True)
class LatencyStats:
    median_ms: float
    p95_ms: float
    samples: int


@dataclass(frozen=True)
class EvaluationResult:
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    test_rows: int
    no_prediction: int
    per_class: list[ClassMetrics]
    confusion_labels: list[str]
    confusion_matrix: list[list[int]]
    latency: LatencyStats | None


def latency_stats(values_ms: list[float]) -> LatencyStats:
    """Median and 95th percentile (linear interpolation, same as numpy's default)."""
    p95 = statistics.quantiles(values_ms, n=100, method="inclusive")[94] if len(values_ms) > 1 else values_ms[0]
    return LatencyStats(median_ms=statistics.median(values_ms), p95_ms=p95, samples=len(values_ms))


def _labels() -> list[str]:
    """Category names in label_id order, from Person 1's label mapping."""
    mapping = json.loads(settings.LABEL_MAPPING.read_text(encoding="utf-8"))
    return sorted(mapping, key=mapping.get)


def _safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


def _read_latency(directory: Path) -> LatencyStats | None:
    values: list[float] = []
    if (directory / LATENCY_CSV).is_file():
        with (directory / LATENCY_CSV).open(newline="", encoding="utf-8") as f:
            values = [float(row["latency_ms"]) for row in csv.DictReader(f)]
    elif (directory / LATENCY_JSONL).is_file():
        with (directory / LATENCY_JSONL).open(encoding="utf-8") as f:
            values = [json.loads(line)["seconds"] * 1000 for line in f if line.strip()]
    return latency_stats(values) if values else None


def load_evaluation(directory: Path) -> EvaluationResult:
    """Compute one model's test metrics from its exported predictions."""
    path = directory / PREDICTIONS_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{PREDICTIONS_FILE} not found in {directory}")

    labels = _labels()
    n = len(labels)
    matrix = [[0] * n for _ in range(n)]   # rows: true class, columns: predicted class
    no_prediction = 0
    support = [0] * n

    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            true_id = int(row["true_label_id"])
            support[true_id] += 1
            predicted = (row.get("predicted_label_id") or "").strip()
            if predicted == "":
                no_prediction += 1      # counted as wrong, not placed in any column
                continue
            matrix[true_id][int(predicted)] += 1

    total = sum(support)
    if total == 0:
        raise ValueError(f"{path} contains no predictions.")

    per_class = []
    for k in range(n):
        true_positive = matrix[k][k]
        predicted_k = sum(matrix[i][k] for i in range(n))
        precision = _safe_div(true_positive, predicted_k)
        recall = _safe_div(true_positive, support[k])
        f1 = _safe_div(2 * precision * recall, precision + recall)
        per_class.append(ClassMetrics(k, labels[k], precision, recall, f1, support[k]))

    return EvaluationResult(
        accuracy=sum(matrix[k][k] for k in range(n)) / total,
        macro_precision=statistics.fmean(c.precision for c in per_class),
        macro_recall=statistics.fmean(c.recall for c in per_class),
        macro_f1=statistics.fmean(c.f1 for c in per_class),
        test_rows=total,
        no_prediction=no_prediction,
        per_class=per_class,
        confusion_labels=labels,
        confusion_matrix=matrix,
        latency=_read_latency(directory),
    )
