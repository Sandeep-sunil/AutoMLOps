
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
            evidence.append(f"Observed drift score: {drift_score}")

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

        # Incident metrics take priority over registry metrics.
        metrics = details.get("metrics")

        # Support the flat incident.details format too.
        if metrics is None:
            flat_metric_keys = (
                "recall",
                "f1_score",
                "roc_auc",
            )

            if any(key in details for key in flat_metric_keys):
                metrics = {
                    key: details[key]
                    for key in flat_metric_keys
                    if key in details
                }

        # Fall back to registered model metrics only if
        # the incident contains no observed metrics.
        if metrics is None:
            metrics = (
                incident.model.metrics
                if incident.model else {}
            )

        if not isinstance(metrics, dict):
            metrics = {}

        if metrics:
            evidence.append(
                f"Observed model metrics: {metrics}"
            )

        required_metrics = [
            "recall",
            "f1_score",
            "roc_auc",
        ]

        missing_metrics = [
            metric
            for metric in required_metrics
            if metric not in metrics
            or not isinstance(metrics[metric], (int, float))
            or isinstance(metrics[metric], bool)
        ]

        if missing_metrics:

            root_cause = (
                "Model performance cannot be reliably evaluated. "
                "Missing or invalid metrics: "
                + ", ".join(missing_metrics)
            )

            recommended_action = "escalate"

        else:

            from remediation.evaluation import (
                MIN_RECALL,
                MIN_F1_SCORE,
                MIN_ROC_AUC,
            )

            failures = []

            if metrics["recall"] < MIN_RECALL:
                failures.append("recall below threshold")

            if metrics["f1_score"] < MIN_F1_SCORE:
                failures.append("F1 score below threshold")

            if metrics["roc_auc"] < MIN_ROC_AUC:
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

        probabilities = details.get(
            "fraud_probabilities", []
        )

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

            invalid_probabilities = any(
                not isinstance(probability, (int, float))
                or isinstance(probability, bool)
                or probability < 0
                or probability > 1
                for probability in probabilities
            )

            threshold_violations = any(
                probability > threshold
                for probability in probabilities
                if isinstance(probability, (int, float))
                and not isinstance(probability, bool)
            )

            if invalid_probabilities:

                root_cause = (
                    "One or more prediction probabilities "
                    "are outside the valid range of 0 to 1."
                )

                recommended_action = "escalate"
                confidence = "high"

            elif threshold_violations:

                root_cause = (
                    "One or more prediction probabilities exceeded "
                    "the configured anomaly threshold."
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

        locked_incident = Incident.objects.select_for_update().get(
            id=incident_id
        )

        locked_incident.details = {
            **(locked_incident.details or {}),
            "agent_diagnosis": diagnosis,
        }

        if locked_incident.status == "open":
            locked_incident.status = "investigating"

        locked_incident.save(
            update_fields=["details", "status"]
        )

        existing_action = (
            RemediationAction.objects.filter(
                incident=locked_incident,
                status="pending",
                metadata__agent="Incident Diagnosis Agent",
            )
            .order_by("-created_at")
            .first()
        )

        if existing_action:

            if existing_action.action_type == recommended_action:

                action = existing_action
                action.description = (
                    f"Diagnosis Agent recommendation: "
                    f"{recommended_action}. Root cause: {root_cause}"
                )
                action.metadata = diagnosis
                action.save(
                    update_fields=["description", "metadata"]
                )

            else:

                existing_action.status = "cancelled"
                existing_action.execution_result = (
                    "Superseded by a new diagnosis recommendation."
                )
                existing_action.save(
                    update_fields=[
                        "status",
                        "execution_result",
                    ]
                )

                action = RemediationAction.objects.create(
                    incident=locked_incident,
                    model=locked_incident.model,
                    action_type=recommended_action,
                    status="pending",
                    description=(
                        f"Diagnosis Agent recommendation: "
                        f"{recommended_action}. Root cause: {root_cause}"
                    ),
                    metadata=diagnosis,
                )

        else:

            action = RemediationAction.objects.create(
                incident=locked_incident,
                model=locked_incident.model,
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
