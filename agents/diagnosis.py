
from django.db import transaction
from django.utils import timezone

from incidents.models import Incident
from operational_memory.models import OperationalMemory
from remediation.models import RemediationAction


def diagnose_incident(incident_id):
    """
    Analyse an incident, identify a likely root cause,
    retrieve relevant operational history, and recommend
    a remediation action.

    This agent does not execute remediation.
    """

    incident = Incident.objects.select_related("model").get(
        id=incident_id
    )

    details = incident.details or {}
    evidence = []
    confidence = "low"

    # 1. Retrieve previous incidents of the same type.
    previous_records = OperationalMemory.objects.filter(
        incident_type=incident.incident_type
    ).order_by("-created_at")[:5]

    successful_records = [
        record for record in previous_records
        if record.action_successful
    ]

    # 2. Diagnose based on incident type.
    if incident.incident_type == "data_drift":

        drift_score = details.get("drift_score")
        drift_threshold = details.get("drift_threshold")

        if drift_score is not None:
            evidence.append(
                f"Observed drift score: {drift_score}"
            )

        if drift_threshold is not None:
            evidence.append(
                f"Configured drift threshold: {drift_threshold}"
            )

        if (
            drift_score is not None
            and drift_threshold is not None
            and drift_score > drift_threshold
        ):
            root_cause = (
                "Input data distribution has shifted beyond "
                "the configured drift threshold."
            )
            recommended_action = "retrain"
            confidence = "high"
        else:
            root_cause = (
                "Data drift was reported, but the available "
                "evidence is insufficient to confirm its severity."
            )
            recommended_action = "escalate"

    elif incident.incident_type == "model_performance":

        metrics = details.get(
            "metrics",
            incident.model.metrics if incident.model else {}
        )

        if metrics:
            evidence.append(f"Available model metrics: {metrics}")

        if not metrics:
            root_cause = (
                "Model performance degradation was reported, "
                "but evaluation metrics are unavailable."
            )
            recommended_action = "escalate"

        else:
            from remediation.evaluation import (
                MIN_RECALL,
                MIN_F1_SCORE,
                MIN_ROC_AUC,
            )

            failures = []

            if metrics.get("recall", 1) < MIN_RECALL:
                failures.append("recall below threshold")

            if metrics.get("f1_score", 1) < MIN_F1_SCORE:
                failures.append("F1 score below threshold")

            if metrics.get("roc_auc", 1) < MIN_ROC_AUC:
                failures.append("ROC-AUC below threshold")

            if failures:
                root_cause = (
                    "Model evaluation metrics are below configured "
                    "thresholds: " + ", ".join(failures)
                )
                recommended_action = "retrain"
                confidence = "high"
            else:
                root_cause = (
                    "Available metrics do not confirm a threshold "
                    "violation. Further investigation is required."
                )
                recommended_action = "escalate"

    elif incident.incident_type == "pipeline_failure":

        root_cause = (
            "The ML pipeline has been reported as failed. "
            "Pipeline logs and execution details require inspection."
        )
        recommended_action = "retry"
        evidence.append(
            "Incident type indicates a pipeline failure."
        )

    elif incident.incident_type == "prediction_anomaly":

        probabilities = details.get("fraud_probabilities", [])
        threshold = details.get("anomaly_threshold")

        if probabilities:
            evidence.append(
                f"Observed prediction probabilities: {probabilities}"
            )

        if threshold is not None:
            evidence.append(
                f"Configured anomaly threshold: {threshold}"
            )

        if probabilities and threshold is not None:
            if any(
                probability > threshold or probability < 0
                for probability in probabilities
            ):
                root_cause = (
                    "One or more prediction probabilities exceeded "
                    "the configured anomaly bounds."
                )
                recommended_action = "escalate"
                confidence = "medium"
            else:
                root_cause = (
                    "The supplied probabilities do not violate "
                    "the configured anomaly threshold."
                )
                recommended_action = "escalate"
        else:
            root_cause = (
                "Prediction anomaly was reported, but sufficient "
                "prediction evidence is unavailable."
            )
            recommended_action = "escalate"

    else:
        root_cause = (
            "Unsupported incident type. Manual investigation is required."
        )
        recommended_action = "escalate"

    # 3. Include relevant operational history.
    history = [
        {
            "title": record.title,
            "root_cause": record.root_cause,
            "action_taken": record.action_taken,
            "lessons_learned": record.lessons_learned,
        }
        for record in successful_records
    ]

    if history:
        evidence.append(
            f"Found {len(history)} previously successful "
            "resolutions for this incident type."
        )
    else:
        evidence.append(
            "No previously successful resolution found "
            "for this incident type."
        )

    # 4. Prepare structured diagnosis.
    diagnosis = {
        "agent": "Incident Diagnosis Agent",
        "root_cause": root_cause,
        "confidence": confidence,
        "evidence": evidence,
        "recommended_action": recommended_action,
        "similar_incidents": history,
        "diagnosed_at": timezone.now().isoformat(),
    }

    # 5. Persist diagnosis and pending recommendation.
    with transaction.atomic():

        incident.details = {
            **details,
            "agent_diagnosis": diagnosis,
        }

        if incident.status == "open":
            incident.status = "investigating"

        incident.save(update_fields=["details", "status"])

        action = RemediationAction.objects.create(
            incident=incident,
            model=incident.model,
            action_type=recommended_action,
            status="pending",
            description=(
                f"Diagnosis Agent recommendation: "
                f"{recommended_action}. Root cause: {root_cause}"
            ),
            metadata=diagnosis,
        )

    return {
        "diagnosis": diagnosis,
        "remediation_action_id": action.id,
    }
