
from django.db import models
from incidents.models import Incident
from mlops.models import MLModel


class RemediationAction(models.Model):

    ACTION_TYPES = [
        ("retry", "Retry Pipeline"),
        ("retrain", "Retrain Model"),
        ("reject", "Reject"),
        ("rollback", "Rollback Model"),
        ("escalate", "Escalate"),
    ]

    STATUS_CHOICES = [
        ("pending", "Pending"),
        ("running", "Running"),
        ("successful", "Successful"),
        ("failed", "Failed"),
        ("cancelled", "Cancelled"),
    ]

    incident = models.ForeignKey(
        Incident,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="remediation_actions",
    )

    model = models.ForeignKey(
        MLModel,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="remediation_actions",
    )

    action_type = models.CharField(
        max_length=20,
        choices=ACTION_TYPES,
    )

    status = models.CharField(
        max_length=20,
        choices=STATUS_CHOICES,
        default="pending",
    )

    description = models.TextField()

    execution_result = models.TextField(blank=True)

    started_at = models.DateTimeField(null=True, blank=True)
    completed_at = models.DateTimeField(null=True, blank=True)

    metadata = models.JSONField(default=dict, blank=True)

    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"{self.action_type} - {self.status}"
