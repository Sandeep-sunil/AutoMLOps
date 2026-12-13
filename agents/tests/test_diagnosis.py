
import pytest

from unittest.mock import patch

from incidents.models import Incident
from mlops.models import MLModel
from operational_memory.models import OperationalMemory
from remediation.models import RemediationAction

from agents.diagnosis import diagnose_incident


@pytest.mark.django_db
class TestDiagnosisAgent:

    @pytest.fixture(autouse=True)
    def setup(self):
        self.model = MLModel.objects.create(
            name="fraud_detection_random_forest",
            version="v1",
            status="healthy",
            is_active=True,
            metrics={
                "recall": 0.75,
                "f1_score": 0.74,
                "roc_auc": 0.80,
            },
        )

    def create_incident(self, incident_type, details=None):
        return Incident.objects.create(
            model=self.model,
            title="Test incident",
            incident_type=incident_type,
            severity="high",
            description="Incident created for testing",
            details=details or {},
        )

    def test_performance_degradation_recommends_retraining(self):
        incident = self.create_incident(
            "model_performance",
            {
                "metrics": {
                    "recall": 0.55,
                    "f1_score": 0.62,
                    "roc_auc": 0.70,
                }
            },
        )

        result = diagnose_incident(incident.id)

        assert result["diagnosis"]["recommended_action"] == "retrain"
        assert result["diagnosis"]["confidence"] == "high"

        incident.refresh_from_db()

        assert incident.status == "investigating"
        assert "agent_diagnosis" in incident.details

    def test_missing_metrics_recommends_escalation(self):
        incident = self.create_incident(
            "model_performance",
            {
                "metrics": {
                    "recall": 0.75,
                }
            },
        )

        result = diagnose_incident(incident.id)

        assert result["diagnosis"]["recommended_action"] == "escalate"
        assert "f1_score" in result["diagnosis"]["root_cause"]
        assert "roc_auc" in result["diagnosis"]["root_cause"]

    def test_invalid_metric_type_recommends_escalation(self):
        incident = self.create_incident(
            "model_performance",
            {
                "metrics": {
                    "recall": "high",
                    "f1_score": 0.75,
                    "roc_auc": 0.80,
                }
            },
        )

        result = diagnose_incident(incident.id)

        assert result["diagnosis"]["recommended_action"] == "escalate"

    def test_data_drift_recommends_retraining(self):
        incident = self.create_incident(
            "data_drift",
            {
                "drift_score": 0.35,
                "drift_threshold": 0.20,
            },
        )

        result = diagnose_incident(incident.id)

        assert result["diagnosis"]["recommended_action"] == "retrain"
        assert result["diagnosis"]["confidence"] == "high"

    def test_pipeline_failure_recommends_retry(self):
        incident = self.create_incident(
            "pipeline_failure"
        )

        result = diagnose_incident(incident.id)

        assert result["diagnosis"]["recommended_action"] == "retry"

    def test_invalid_prediction_probability_recommends_escalation(self):
        incident = self.create_incident(
            "prediction_anomaly",
            {
                "fraud_probabilities": [0.5, 1.2],
                "anomaly_threshold": 0.9,
            },
        )

        result = diagnose_incident(incident.id)

        assert result["diagnosis"]["recommended_action"] == "escalate"
        assert "outside the valid range" in result["diagnosis"]["root_cause"]

    def test_successful_operational_history_is_retrieved(self):
        incident = self.create_incident("pipeline_failure")

        OperationalMemory.objects.create(
            incident=incident,
            title="Previous pipeline failure",
            incident_type="pipeline_failure",
            root_cause="Temporary pipeline interruption",
            action_taken="Pipeline retry",
            action_successful=True,
            lessons_learned="Retry resolved the issue",
        )

        result = diagnose_incident(incident.id)

        assert len(result["diagnosis"]["similar_incidents"]) == 1

    def test_repeated_diagnosis_does_not_duplicate_pending_action(self):
        incident = self.create_incident("pipeline_failure")

        first_result = diagnose_incident(incident.id)
        second_result = diagnose_incident(incident.id)

        assert (
            first_result["remediation_action_id"]
            == second_result["remediation_action_id"]
        )

        assert RemediationAction.objects.filter(
            incident=incident,
            status="pending",
        ).count() == 1


    def test_changed_recommendation_cancels_old_action(self):
        incident = self.create_incident("pipeline_failure")

        first_result = diagnose_incident(incident.id)

        incident.details = {
            "drift_score": 0.5,
            "drift_threshold": 0.2,
        }
        incident.incident_type = "data_drift"
        incident.save()

        second_result = diagnose_incident(incident.id)

        old_action = RemediationAction.objects.get(
            id=first_result["remediation_action_id"]
        )

        assert old_action.status == "cancelled"

        assert (
            second_result["remediation_action_id"]
            != old_action.id
        )

        assert RemediationAction.objects.filter(
            incident=incident,
            status="pending",
        ).count() == 1
