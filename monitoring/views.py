
from django.shortcuts import render
from .models import PredictionLog


def prediction_history(request):
    predictions = PredictionLog.objects.all()

    context = {
        "predictions": predictions,
    }

    return render(request, "monitoring/prediction_history.html", context)
