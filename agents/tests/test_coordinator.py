
import pytest
from unittest.mock import patch

from agents.coordinator import coordinate_incident
from incidents.models import Incident
from mlops.models import MLModel
from remediation.models import RemediationAction


@pytest.mark.django_db
def test_coordinator_routes_retraining():

    incident = Incident.objects.create(
        title="Retraining test",
        incident_type="model_performance",
        severity="high",
        status="open",
        description="Model performance has degraded.",
    )

    action = RemediationAction.objects.create(
        incident=incident,
        action_type="retrain",
        description="Retrain the model.",
    )

    diagnosis_result = {
        "diagnosis": {"root_cause": "Performance degradation"},
        "remediation_action_id": action.id,
    }

    with patch(
        "agents.coordinator.diagnose_incident",
        return_value=diagnosis_result,
    ), patch(
        "agents.coordinator.execute_retraining"
    ) as mock_retrain:

        result = coordinate_incident(incident.id)

    mock_retrain.assert_called_once_with(
        incident.id,
        action=action,
    )

    assert result["recommended_action"] == "retrain"
    assert result["action_status"] == "pending"


@pytest.mark.django_db
def test_coordinator_routes_rollback():

    incident = Incident.objects.create(
        title="Rollback test",
        incident_type="model_performance",
        severity="high",
        status="open",
        description="Rollback required.",
    )

    action = RemediationAction.objects.create(
        incident=incident,
        action_type="rollback",
        description="Rollback to previous model.",
        metadata={"target_version": "v1"},
    )

    diagnosis_result = {
        "diagnosis": {"root_cause": "Model degradation"},
        "remediation_action_id": action.id,
    }

    with patch(
        "agents.coordinator.diagnose_incident",
        return_value=diagnosis_result,
    ), patch(
        "agents.coordinator.rollback_model"
    ) as mock_rollback:

        result = coordinate_incident(incident.id)

    mock_rollback.assert_called_once_with(
        "v1",
        incident_id=incident.id,
        action=action,
    )

    assert result["recommended_action"] == "rollback"
    assert result["action_status"] == "pending"


@pytest.mark.django_db
def test_coordinator_does_not_execute_escalation():

    incident = Incident.objects.create(
        title="Escalation test",
        incident_type="model_performance",
        severity="high",
        status="open",
        description="Manual intervention required.",
    )

    action = RemediationAction.objects.create(
        incident=incident,
        action_type="escalate",
        description="Escalate to human operator.",
    )

    diagnosis_result = {
        "diagnosis": {"root_cause": "Manual investigation required"},
        "remediation_action_id": action.id,
    }

    with patch(
        "agents.coordinator.diagnose_incident",
        return_value=diagnosis_result,
    ), patch(
        "agents.coordinator.execute_retraining"
    ) as mock_retrain, patch(
        "agents.coordinator.rollback_model"
    ) as mock_rollback:

        result = coordinate_incident(incident.id)

    mock_retrain.assert_not_called()
    mock_rollback.assert_not_called()

    assert result["recommended_action"] == "escalate"
    assert result["action_status"] == "pending"


@pytest.mark.django_db
def test_coordinator_rejects_rollback_without_target_version():

    incident = Incident.objects.create(
        title="Invalid rollback test",
        incident_type="model_performance",
        severity="high",
        status="open",
        description="Rollback metadata missing.",
    )

    action = RemediationAction.objects.create(
        incident=incident,
        action_type="rollback",
        description="Rollback without target version.",
        metadata={},
    )

    diagnosis_result = {
        "diagnosis": {"root_cause": "Rollback required"},
        "remediation_action_id": action.id,
    }

    with patch(
        "agents.coordinator.diagnose_incident",
        return_value=diagnosis_result,
    ), patch(
        "agents.coordinator.rollback_model"
    ) as mock_rollback:

        with pytest.raises(ValueError):
            coordinate_incident(incident.id)

    mock_rollback.assert_not_called()


@pytest.mark.django_db
def test_coordinator_rejects_unsupported_action():

    incident = Incident.objects.create(
        title="Unsupported action test",
        incident_type="model_performance",
        severity="high",
        status="open",
        description="Unsupported remediation action.",
    )

    action = RemediationAction.objects.create(
        incident=incident,
        action_type="reject",
        description="Unsupported action test.",
    )

    diagnosis_result = {
        "diagnosis": {"root_cause": "Unsupported action"},
        "remediation_action_id": action.id,
    }

    with patch(
        "agents.coordinator.diagnose_incident",
        return_value=diagnosis_result,
    ):

        with pytest.raises(ValueError):
            coordinate_incident(incident.id)


@pytest.mark.django_db
def test_coordinator_returns_updated_action_status():

    incident = Incident.objects.create(
        title="Action status test",
        incident_type="model_performance",
        severity="high",
        status="open",
        description="Check action status refresh.",
    )

    action = RemediationAction.objects.create(
        incident=incident,
        action_type="retrain",
        description="Test action status refresh.",
    )

    diagnosis_result = {
        "diagnosis": {"root_cause": "Performance degradation"},
        "remediation_action_id": action.id,
    }

    def complete_action(incident_id, action=None):
        action.status = "successful"
        action.save()

    with patch(
        "agents.coordinator.diagnose_incident",
        return_value=diagnosis_result,
    ), patch(
        "agents.coordinator.execute_retraining",
        side_effect=complete_action,
    ):

        result = coordinate_incident(incident.id)

    assert result["action_status"] == "successful"


@pytest.mark.django_db
def test_coordinator_executes_retraining_workflow():

    # 1. Create an active model.
    active_model = MLModel.objects.create(
        name="fraud_detection_random_forest",
        version="v1",
        status="healthy",
        is_active=True,
        metrics={
            "recall": 0.68,
            "f1_score": 0.70,
            "roc_auc": 0.75,
        },
    )

    # 2. Create an incident with degraded metrics.
    incident = Incident.objects.create(
        model=active_model,
        title="End-to-end retraining test",
        incident_type="model_performance",
        severity="high",
        status="open",
        description="Model performance has degraded.",
        details={
            "recall": 0.55,
            "f1_score": 0.62,
            "roc_auc": 0.70,
        },
    )

    candidate_metrics = {
        "recall": 0.75,
        "f1_score": 0.78,
        "roc_auc": 0.82,
    }

    # 3. Mock expensive training and candidate metric-file loading.
    with patch(
        "remediation.services.train_model",
        return_value=(None, candidate_metrics, "v2"),
    ), patch(
        "remediation.evaluation.load_metrics",
        return_value=candidate_metrics,
    ):

        # 4. Execute the real diagnosis, Coordinator and remediation workflow.
        result = coordinate_incident(incident.id)

    # 5. Print diagnosis to help debug unexpected recommendations.
    print("DIAGNOSIS:", result["diagnosis"])

    # 6. Verify the workflow.
    assert result["recommended_action"] == "retrain"
    assert result["action_status"] == "successful"

    action = RemediationAction.objects.get(
        id=result["action_id"]
    )

    assert action.status == "successful"
    assert action.metadata["candidate_version"] == "v2"
    assert action.metadata["approved_for_promotion"] is True

    # 7. Candidate evaluation must not activate the candidate automatically.
    active_model.refresh_from_db()

    assert active_model.is_active is True
    assert active_model.version == "v1"
