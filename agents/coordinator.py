
from agents.diagnosis import diagnose_incident
from remediation.models import RemediationAction
from remediation.services import execute_retraining
from remediation.promotions import rollback_model


def coordinate_incident(incident_id):
    """
    Coordinate diagnosis and remediation for an incident.
    """

    # Step 1: Diagnose the incident.
    diagnosis_result = diagnose_incident(incident_id)

    # Step 2: Extract the diagnosis.
    diagnosis = diagnosis_result["diagnosis"]

    # Step 3: Retrieve the existing remediation action.
    action_id = diagnosis_result["remediation_action_id"]

    action = RemediationAction.objects.get(
        id=action_id,
        incident_id=incident_id,
    )

    # Step 4: Validate action status.
    if action.status != "pending":
        raise ValueError(
            f"Cannot coordinate action with status: {action.status}"
        )

    # Step 5: Route the remediation action.
    if action.action_type == "retrain":
        execute_retraining(
            incident_id,
            action=action,
        )

    elif action.action_type == "rollback":
        target_version = action.metadata.get("target_version")

        if not target_version:
            raise ValueError(
                "Rollback action is missing target_version metadata."
            )

        rollback_model(
            target_version,
            incident_id=incident_id,
            action=action,
        )

    elif action.action_type == "escalate":
    # Escalation requires manual intervention.
        pass

    else:
        raise ValueError(
            f"Unsupported remediation action: {action.action_type}"
        )

    return {
        "incident_id": incident_id,
        "diagnosis": diagnosis,
        "action_id": action.id,
        "recommended_action": action.action_type,
        "action_status": action.status,
    }
    action.refresh_from_db()
