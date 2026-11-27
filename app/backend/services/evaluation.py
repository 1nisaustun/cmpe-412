"""Read each model's test-set evaluation results for the Dashboard.

CRISP-DM: the Deployment phase shows the results produced in the Evaluation
phase; it does not re-run the evaluation. The values are read from the files
the model's author exported (Person 3: results/nlp/optimized/<model>/).

Only simple, exact derivations are made from those files:
  accuracy        = correct predictions (confusion-matrix diagonal) / all emails
  macro P / R / F1 = unweighted mean of the per-class values in the report
"""

import csv
import statistics
from dataclasses import dataclass
from pathlib import Path

REPORT_FILE = "classification_report.csv"
CONFUSION_FILE = "confusion_matrix.csv"
LATENCY_FILE = "latency.csv"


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
    per_class: list[ClassMetrics]
    confusion_labels: list[str]
    confusion_matrix: list[list[int]]
    latency: LatencyStats | None


def latency_stats(values_ms: list[float]) -> LatencyStats:
    """Median and 95th percentile (linear interpolation, same as numpy's default)."""
    p95 = statistics.quantiles(values_ms, n=100, method="inclusive")[94] if len(values_ms) > 1 else values_ms[0]
    return LatencyStats(median_ms=statistics.median(values_ms), p95_ms=p95, samples=len(values_ms))


def _read_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_evaluation(directory: Path) -> EvaluationResult:
    """Load one model's exported evaluation. Raises FileNotFoundError if files are missing."""
    for name in (REPORT_FILE, CONFUSION_FILE):
        if not (directory / name).is_file():
            raise FileNotFoundError(f"{name} not found in {directory}")

    per_class = sorted(
        (ClassMetrics(int(r["label_id"]), r["label"], float(r["precision"]), float(r["recall"]),
                      float(r["f1"]), int(r["support"]))
         for r in _read_rows(directory / REPORT_FILE)),
        key=lambda c: c.label_id,
    )

    with (directory / CONFUSION_FILE).open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        labels = next(reader)[1:]                      # header: true_label, <predicted labels...>
        rows = [(row[0], [int(v) for v in row[1:]]) for row in reader]
    if [true_label for true_label, _ in rows] != labels:
        raise ValueError(f"{CONFUSION_FILE}: row and column labels differ in {directory}")
    matrix = [counts for _, counts in rows]

    total = sum(map(sum, matrix))
    correct = sum(matrix[i][i] for i in range(len(matrix)))

    latency = None
    if (directory / LATENCY_FILE).is_file():
        values = [float(r["latency_ms"]) for r in _read_rows(directory / LATENCY_FILE)]
        if values:
            latency = latency_stats(values)

    return EvaluationResult(
        accuracy=correct / total,
        macro_precision=statistics.fmean(c.precision for c in per_class),
        macro_recall=statistics.fmean(c.recall for c in per_class),
        macro_f1=statistics.fmean(c.f1 for c in per_class),
        test_rows=total,
        per_class=per_class,
        confusion_labels=labels,
        confusion_matrix=matrix,
        latency=latency,
    )
