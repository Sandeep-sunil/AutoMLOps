
from unittest.mock import patch

from django.test import TestCase

from mlops.models import MLModel
from incidents.models import Incident
from remediation.models import RemediationAction
from remediation.services import execute_retraining


class RetrainingIntegrationTest(TestCase):

    def setUp(self):
        # Create the currently active model.
        self.active_model = MLModel.objects.create(
            name="fraud_detection_random_forest",
            version="v1",
            framework="scikit-learn",
            status="healthy",
            is_active=True,
            metrics={
                "recall": 0.68,
                "f1_score": 0.70,
                "roc_auc": 0.75,
            },
        )

        # Create an incident with degraded performance.
        self.incident = Incident.objects.create(
            model=self.active_model,
            title="Simulated model performance degradation",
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

    @patch("remediation.services.train_model")
    def test_retraining_candidate_passes_evaluation(self, mock_train):

        # Simulated candidate model metrics.
        candidate_metrics = {
            "recall": 0.75,
            "f1_score": 0.78,
            "roc_auc": 0.82,
        }

        # Simulate the training function's return value.
        mock_train.return_value = (
            None,
            candidate_metrics,
            "v2",
        )

        # Create a pending retraining action.
        action = RemediationAction.objects.create(
            incident=self.incident,
            action_type="retrain",
            description="Test automatic retraining.",
        )

        # Simulate loading candidate metrics from its JSON file.
        with patch(
            "remediation.evaluation.load_metrics",
            return_value=candidate_metrics,
        ):
            result = execute_retraining(
                self.incident.id,
                action=action,
            )

        result.refresh_from_db()

        # Verify remediation execution.
        self.assertEqual(result.status, "successful")

        self.assertEqual(
            result.metadata["candidate_version"],
            "v2",
        )

        self.assertTrue(
            result.metadata["approved_for_promotion"]
        )

        # Verify that the original active model remains unchanged.
        self.active_model.refresh_from_db()

        self.assertTrue(self.active_model.is_active)
        self.assertEqual(self.active_model.version, "v1")

        # Verify that training was called exactly once.
        mock_train.assert_called_once()

    @patch("remediation.services.train_model")
    def test_retraining_candidate_fails_evaluation(self, mock_train):

        # Candidate metrics are below the required thresholds.
        candidate_metrics = {
            "recall": 0.60,
            "f1_score": 0.65,
            "roc_auc": 0.72,
        }

        mock_train.return_value = (
            None,
            candidate_metrics,
            "v2",
        )

        action = RemediationAction.objects.create(
            incident=self.incident,
            action_type="retrain",
            description="Test failed candidate retraining.",
        )

        with patch(
            "remediation.evaluation.load_metrics",
            return_value=candidate_metrics,
        ):
            result = execute_retraining(
                self.incident.id,
                action=action,
            )

        result.refresh_from_db()

        # Candidate must be rejected.
        self.assertEqual(result.status, "failed")

        self.assertFalse(
            result.metadata["approved_for_promotion"]
        )

        self.assertEqual(
            result.metadata["candidate_version"],
            "v2",
        )

        # Original active model must remain active.
        self.active_model.refresh_from_db()

        self.assertTrue(self.active_model.is_active)
        self.assertEqual(self.active_model.version, "v1")

        mock_train.assert_called_once()
