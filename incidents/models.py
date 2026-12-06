
from django.db import models
from mlops.models import MLModel


class Incident(models.Model):

    INCIDENT_TYPES = [
        ("data_drift", "Data Drift"),
        ("model_performance", "Model Performance"),
        ("pipeline_failure", "Pipeline Failure"),
        ("prediction_anomaly", "Prediction Anomaly"),
    ]

    SEVERITY_LEVELS = [
        ("low", "Low"),
        ("medium", "Medium"),
        ("high", "High"),
        ("critical", "Critical"),
    ]

    STATUS_CHOICES = [
        ("open", "Open"),
        ("investigating", "Investigating"),
        ("resolved", "Resolved"),
        ("ignored", "Ignored"),
    ]

    model = models.ForeignKey(
        MLModel,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="incidents",
    )

    title = models.CharField(max_length=200)

    incident_type = models.CharField(
        max_length=30,
        choices=INCIDENT_TYPES,
    )

    severity = models.CharField(
        max_length=20,
        choices=SEVERITY_LEVELS,
        default="medium",
    )

    status = models.CharField(
        max_length=20,
        choices=STATUS_CHOICES,
        default="open",
    )

    description = models.TextField()

    detected_at = models.DateTimeField(auto_now_add=True)
    resolved_at = models.DateTimeField(null=True, blank=True)

    details = models.JSONField(default=dict, blank=True)

    class Meta:
        ordering = ["-detected_at"]

    def __str__(self):
        return f"{self.title} ({self.severity})"
