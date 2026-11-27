"""Central configuration: file locations and tunable values.

Everything that might change between machines or demo runs lives here, so the
rest of the code never hard-codes a path or a threshold.
"""

import os
from pathlib import Path

# Repository root: app/backend/settings.py -> parents[2] == cmpe-412/
ROOT = Path(__file__).resolve().parents[2]

MODELS_CONFIG = ROOT / "app" / "config" / "models.yaml"
ROUTING_CONFIG = ROOT / "app" / "config" / "routing.yaml"

# Person 1's label mapping is the single source of truth for category names.
LABEL_MAPPING = ROOT / "data" / "processed" / "label_mapping.json"

# Human-in-the-Loop: predictions below this confidence go to human review.
#
# 0.70 was chosen on the VALIDATION split (never the test split) from the
# deployed DistilBERT's 525 validation predictions
# (results/nlp/deberta_v3_small/diagnosis/validation_rows.csv):
#   threshold 0.70 -> 42% of emails to review, auto-routed emails 82.0% correct,
#                     135 of 190 validation errors caught by a human.
#   (0.60: 30% to review, 77.3% correct, 56% of errors caught)
# Override without editing code:  $env:HITL_CONFIDENCE_THRESHOLD = "0.8"
CONFIDENCE_THRESHOLD = float(os.getenv("HITL_CONFIDENCE_THRESHOLD", "0.70"))
if not 0.0 <= CONFIDENCE_THRESHOLD <= 1.0:
    raise ValueError("HITL_CONFIDENCE_THRESHOLD must be between 0 and 1.")

# SQLite file holding the human review queue (git-ignored, see app/data/.gitignore).
REVIEW_DB = Path(os.getenv("REVIEW_DB_PATH", str(ROOT / "app" / "data" / "reviews.db")))

# Input limits enforced by the API schemas.
MAX_SUBJECT_LENGTH = 500
MAX_BODY_LENGTH = 10_000


def resolve_path(path: str | Path) -> Path:
    """Turn a path from a config file into an absolute path (relative = from ROOT)."""
    path = Path(path)
    return path if path.is_absolute() else ROOT / path
