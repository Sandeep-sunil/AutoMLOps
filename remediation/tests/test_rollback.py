
from django.test import TestCase

from mlops.models import MLModel
from remediation.models import RemediationAction
from remediation.promotions import rollback_model


class RollbackModelTests(TestCase):

    def setUp(self):
        self.v1 = MLModel.objects.create(
            name="fraud_detection_random_forest",
            version="v1",
            framework="scikit-learn",
            status="registered",
            description="Test model v1",
            artifact_path="artifacts/models/fraud_model.pkl",
            metrics={},
            is_active=True,
        )

        self.v2 = MLModel.objects.create(
            name="fraud_detection_random_forest",
            version="v2",
            framework="scikit-learn",
            status="registered",
            description="Test model v2",
            artifact_path="artifacts/models/versions/v2/fraud_model.pkl",
            metrics={},
            is_active=False,
        )

    def test_successful_rollback(self):
        # Simulate v2 being the currently active model.
        self.v1.is_active = False
        self.v1.save(update_fields=["is_active"])

        self.v2.is_active = True
        self.v2.save(update_fields=["is_active"])

        action = rollback_model("v1")

        self.v1.refresh_from_db()
        self.v2.refresh_from_db()

        self.assertTrue(self.v1.is_active)
        self.assertFalse(self.v2.is_active)
        self.assertEqual(action.status, "successful")
        self.assertEqual(action.action_type, "rollback")
        self.assertEqual(action.metadata["restored_version"], "v1")
