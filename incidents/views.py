
from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_POST

from .models import Incident
from agents.diagnosis import diagnose_incident


@login_required
def incident_list(request):
    incidents = Incident.objects.select_related(
        "model"
    ).all()

    context = {
        "incidents": incidents,
        "total_incidents": incidents.count(),
        "open_incidents": incidents.filter(
            status="open"
        ).count(),
        "investigating_incidents": incidents.filter(
            status="investigating"
        ).count(),
    }

    return render(
        request,
        "incidents/incident_list.html",
        context,
    )


@login_required
@require_POST
def run_diagnosis(request, incident_id):
    incident = get_object_or_404(
        Incident,
        id=incident_id,
    )

    try:
        result = diagnose_incident(incident.id)

        messages.success(
            request,
            (
                f"Diagnosis completed for incident #{incident.id}. "
                f"Recommended action: "
                f"{result['diagnosis']['recommended_action']}."
            ),
        )

    except Exception as error:
        messages.error(
            request,
            f"Diagnosis failed: {error}",
        )

    return redirect("incidents:incident_list")
