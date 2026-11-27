"""Measure model latency on the machine running the backend.

Uses the same protocol as Person 3's reported latencies (results/nlp/optimized/
evaluation.json), so the numbers are comparable apart from the hardware:
  * validation split, emails in file order
  * the first 8 emails are warm-up and are not measured
  * the next N emails are classified one at a time (batch size 1)
  * time covers tokenization through the returned prediction
"""

import csv
import platform

from app.backend import settings
from app.backend.classifiers.base import BaseClassifier
from app.backend.services.evaluation import LatencyStats, latency_stats

WARMUP_EMAILS = 8
VALIDATION_CSV = settings.ROOT / "data" / "processed" / "validation.csv"


def validation_texts(count: int) -> list[str]:
    """The first `count` prepared email texts of the validation split."""
    with VALIDATION_CSV.open(newline="", encoding="utf-8") as f:
        texts = [row["text"] for _, row in zip(range(count), csv.DictReader(f))]
    if len(texts) < count:
        raise ValueError(f"validation.csv has only {len(texts)} emails; {count} requested.")
    return texts


def measure(classifier: BaseClassifier, samples: int) -> LatencyStats:
    texts = validation_texts(WARMUP_EMAILS + samples)
    for text in texts[:WARMUP_EMAILS]:
        classifier.predict(text)
    # BaseClassifier.predict() measures the time itself, the same way as for live requests.
    times = [classifier.predict(text).inference_time_ms for text in texts[WARMUP_EMAILS:]]
    return latency_stats(times)


def hardware_description() -> str:
    return f"{platform.system()} {platform.release()}, {platform.processor() or platform.machine()}"
