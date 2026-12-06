
from django.urls import path

from . import views

app_name = "incidents"

urlpatterns = [
    path(
        "",
        views.incident_list,
        name="incident_list",
    ),
    path(
        "<int:incident_id>/diagnose/",
        views.run_diagnosis,
        name="run_diagnosis",
    ),
]
