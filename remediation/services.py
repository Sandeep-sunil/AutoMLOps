
from django.utils import timezone

from .models import RemediationAction
from .evaluation import evaluate_candidate
from incidents.models import Incident

from src.automlops.models.train import train_model


def execute_retraining(incident_id , action =None):
    """
    Train a candidate model, evaluate it, and record
    whether it is eligible for promotion.
    """

    incident = Incident.objects.get(id=incident_id)

    if action is None:
        action = RemediationAction.objects.create(
        incident=incident,
        action_type="retrain",
        description="Automatic candidate model retraining initiated.",
    )

    if action.incident_id != incident.id:
        raise ValueError("Remediation action does not belong to this incident.")

    if action.action_type != "retrain":
        raise ValueError("Remediation action is not a retraining action.")

    if action.status != "pending":
        raise ValueError(
            f"Cannot execute retraining action with status: {action.status}"
        )

    action.status = "running"
    action.started_at = timezone.now()
    action.save(update_fields=["status", "started_at"])

    try:
        # 1. Train and save a new candidate version.
        model, metrics, candidate_version = train_model()



        # 2. Evaluate the candidate.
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
