
from django.contrib import admin
from .models import Incident


@admin.register(Incident)
class IncidentAdmin(admin.ModelAdmin):

    list_display = (
        "id",
        "title",
        "incident_type",
        "severity",
        "status",
        "detected_at",
    )

    list_filter = (
        "incident_type",
        "severity",
        "status",
    )

    search_fields = (
        "title",
        "description",
    )

    ordering = ("-detected_at",)
