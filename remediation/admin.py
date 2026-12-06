
from django.contrib import admin
from .models import RemediationAction


@admin.register(RemediationAction)
class RemediationActionAdmin(admin.ModelAdmin):

    list_display = (
        "id",
        "action_type",
        "status",
        "incident",
        "model",
        "created_at",
    )

    list_filter = (
        "action_type",
        "status",
        "created_at",
    )

    search_fields = (
        "description",
        "execution_result",
    )

    ordering = ("-created_at",)
