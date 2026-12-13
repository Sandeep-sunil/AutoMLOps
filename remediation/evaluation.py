
from pathlib import Path
import json

from mlops.models import MLModel


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = PROJECT_ROOT / "artifacts" / "models"
VERSIONS_DIR = MODEL_DIR / "versions"

# Minimum acceptable metrics.
MIN_RECALL = 0.68
MIN_F1_SCORE = 0.70
MIN_ROC_AUC = 0.75


def load_metrics(metrics_path):
    """Load model evaluation metrics from a JSON file."""

    if not metrics_path.exists():
        raise FileNotFoundError(
            f"Metrics file not found: {metrics_path}"
        )

    with open(metrics_path, "r") as file:
        return json.load(file)


def evaluate_candidate(candidate_version):
    """
    Compare a candidate against the currently active
    model registered in Django.
    """

    try:
        active_model = MLModel.objects.get(
            name="fraud_detection_random_forest",
            is_active=True,
        )
    except MLModel.DoesNotExist:
        raise RuntimeError("No active model found in registry.")

    candidate_metrics_path = (
        VERSIONS_DIR / candidate_version / "metrics.json"
    )

    active = active_model.metrics
    candidate = load_metrics(candidate_metrics_path)

    required_metrics = [
        "recall",
        "f1_score",
        "roc_auc",
    ]

    for metric in required_metrics:
        value = candidate.get(metric)

        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
        ):
            raise ValueError(
                f"Candidate metric '{metric}' is missing or invalid."
            )

        active_value = active.get(metric)

        if (
            not isinstance(active_value, (int, float))
            or isinstance(active_value, bool)
        ):
            raise ValueError(
                f"Active model metric '{metric}' is missing or invalid."
            )

    checks = {
        "recall_threshold": candidate["recall"] >= MIN_RECALL,
        "f1_threshold": candidate["f1_score"] >= MIN_F1_SCORE,
        "roc_auc_threshold": candidate["roc_auc"] >= MIN_ROC_AUC,

        "recall_not_regressed": (
            candidate["recall"] >= active["recall"]
        ),
        "f1_not_regressed": (
            candidate["f1_score"] >= active["f1_score"]
        ),
        "roc_auc_not_regressed": (
            candidate["roc_auc"] >= active["roc_auc"]
        ),

        "has_improvement": (
            candidate["recall"] > active["recall"]
            or candidate["f1_score"] > active["f1_score"]
            or candidate["roc_auc"] > active["roc_auc"]
        ),
    }

    approved = all(checks.values())

    return {
        "candidate_version": candidate_version,
        "approved": approved,
        "checks": checks,
        "active_metrics": active,
        "candidate_metrics": candidate,
    }
