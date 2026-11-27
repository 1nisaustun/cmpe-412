"""Decide which support department receives an email, and whether a human
must check the prediction first (Human-in-the-Loop).

Rules:
  * The predicted category selects the department (app/config/routing.yaml).
  * If the model's confidence is below the threshold, or the model gives no
    confidence at all, the email is assigned to the human review queue. The
    suggested department is still returned so the reviewer sees it.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import yaml

from app.backend.classifiers.base import PredictionResult


@dataclass(frozen=True)
class Department:
    category: str
    name: str
    queue: str
    sla_hours: float


@dataclass(frozen=True)
class RoutingDecision:
    suggested_department: str
    suggested_queue: str
    sla_hours: float
    needs_human_review: bool
    assigned_queue: str
    reason: str
    confidence_threshold: float


class RoutingService:
    def __init__(self, departments: dict[str, Department], review_name: str,
                 review_queue: str, threshold: float):
        self.departments = departments
        self.review_name = review_name
        self.review_queue = review_queue
        self.threshold = threshold

    @classmethod
    def from_yaml(cls, routing_path: Path, label_mapping_path: Path, threshold: float) -> "RoutingService":
        config = yaml.safe_load(routing_path.read_text(encoding="utf-8"))
        departments = {
            category: Department(category, d["name"], d["queue"], float(d["sla_hours"]))
            for category, d in config["departments"].items()
        }
        # Fail at startup, not during the demo, if a category has no department.
        categories = set(json.loads(label_mapping_path.read_text(encoding="utf-8")))
        if set(departments) != categories:
            raise ValueError(
                "routing.yaml categories do not match label_mapping.json. "
                f"Missing: {sorted(categories - set(departments))}; "
                f"unknown: {sorted(set(departments) - categories)}"
            )
        review = config["human_review"]
        return cls(departments, review["name"], review["queue"], threshold)

    def route(self, prediction: PredictionResult) -> RoutingDecision:
        department = self.departments[prediction.predicted_category]
        confidence = prediction.confidence

        if confidence is None:
            needs_review = True
            reason = "The model provides no confidence score, so a human must confirm the category."
        elif confidence < self.threshold:
            needs_review = True
            reason = f"Confidence {confidence:.3f} is below the threshold {self.threshold:.2f}."
        else:
            needs_review = False
            reason = f"Confidence {confidence:.3f} meets the threshold {self.threshold:.2f}."

        return RoutingDecision(
            suggested_department=department.name,
            suggested_queue=department.queue,
            sla_hours=department.sla_hours,
            needs_human_review=needs_review,
            assigned_queue=self.review_queue if needs_review else department.queue,
            reason=reason,
            confidence_threshold=self.threshold,
        )
