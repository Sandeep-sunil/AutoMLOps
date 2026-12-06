
from django.contrib import admin
from .models import OperationalMemory


@admin.register(OperationalMemory)
class OperationalMemoryAdmin(admin.ModelAdmin):

    list_display = (
        "id",
        "title",
        "incident_type",
        "action_successful",
        "created_at",
    )

    list_filter = (
        "incident_type",
        "action_successful",
        "created_at",
    )

    search_fields = (
        "title",
        "root_cause",
        "lessons_learned",
    )

    ordering = ("-created_at",)
