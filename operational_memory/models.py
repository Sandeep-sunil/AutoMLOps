
from django.db import models
from incidents.models import Incident


class OperationalMemory(models.Model):

    incident = models.ForeignKey(
        Incident,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="memory_records",
    )

    title = models.CharField(max_length=200)

    incident_type = models.CharField(max_length=50)

    root_cause = models.TextField()

    action_taken = models.TextField()

    action_successful = models.BooleanField(default=False)

    lessons_learned = models.TextField(blank=True)

    metadata = models.JSONField(default=dict, blank=True)

    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return self.title
