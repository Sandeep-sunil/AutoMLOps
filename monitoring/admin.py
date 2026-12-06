from django.contrib import admin
from .models import PredictionLog


@admin.register(PredictionLog)
class PredictionLogAdmin(admin.ModelAdmin):

    list_display = (
        "prediction_id",
        "prediction",
        "fraud_probability",
        "transaction_amount",
        "created_at",
    )

    list_filter = ("prediction", "created_at")

    search_fields = ("prediction_id",)

    ordering = ("-created_at",)