
from django.utils import timezone

from .models import RemediationAction
from .evaluation import evaluate_candidate
from incidents.models import Incident

from src.automlops.models.train import train_model


def execute_retraining(incident_id):
    """
    Train a candidate model, evaluate it, and record
    whether it is eligible for promotion.
    """

    incident = Incident.objects.get(id=incident_id)

    action = RemediationAction.objects.create(
        incident=incident,
        action_type="retrain",
        status="running",
        description="Automatic candidate model retraining initiated.",
        started_at=timezone.now(),
    )

    try:
        # 1. Train and save a new candidate version.
        model, metrics = train_model()

        # 2. Identify the latest candidate version.
        from pathlib import Path
        from remediation.evaluation import VERSIONS_DIR

        candidate_versions = [
            path for path in VERSIONS_DIR.glob("v*")
            if path.is_dir() and path.name[1:].isdigit()
        ]

        if not candidate_versions:
            raise RuntimeError("No candidate model version was created.")

        candidate_version = max(
            candidate_versions,
            key=lambda path: int(path.name[1:])
        ).name

        # 3. Evaluate the candidate.
        evaluation = evaluate_candidate(candidate_version)

        action.metadata = {
            "candidate_version": candidate_version,
            "evaluation_checks": evaluation["checks"],
            "approved_for_promotion": evaluation["approved"],
            "candidate_metrics": metrics,
        }

        if evaluation["approved"]:
            action.status = "successful"
            action.execution_result = (
                f"Candidate {candidate_version} passed evaluation. "
                "It is eligible for promotion, but has not been activated."
            )

            # Do not resolve the incident yet.
            # Promotion and deployment verification are separate steps.

        else:
            action.status = "failed"
            action.execution_result = (
                f"Candidate {candidate_version} failed evaluation. "
                "The active model remains unchanged."
            )

        action.completed_at = timezone.now()
        action.save()

    except Exception as error:
        action.status = "failed"
        action.execution_result = str(error)
        action.completed_at = timezone.now()
        action.save()
        raise

    return action
