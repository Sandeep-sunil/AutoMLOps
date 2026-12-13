
import json
from pathlib import Path

from django.db import transaction
from django.utils import timezone

from mlops.models import MLModel
from .evaluation import evaluate_candidate, VERSIONS_DIR

import joblib

from remediation.models import RemediationAction
from incidents.models import Incident

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def promote_candidate(candidate_version):
    """
    Promote an evaluated candidate by updating the active
    model registry entry. Versioned artifacts remain unchanged.
    """

    candidate_dir = VERSIONS_DIR / candidate_version
    candidate_model_path = candidate_dir / "fraud_model.pkl"
    candidate_metrics_path = candidate_dir / "metrics.json"
    candidate_metadata_path = candidate_dir / "metadata.json"

    # 1. Validate candidate files.
    for path in [
        candidate_model_path,
        candidate_metrics_path,
        candidate_metadata_path,
    ]:
        if not path.is_file():
            raise FileNotFoundError(
                f"Candidate artifact missing: {path}"
            )
        # 2. Verify that the model artifact is loadable.
            try:
                joblib.load(candidate_model_path)
            except Exception as error:
                raise ValueError(
                    f"Candidate model artifact is invalid: {error}"
                ) from error

    # 2. Re-evaluate before promotion.
    evaluation = evaluate_candidate(candidate_version)

    if not evaluation["approved"]:
        raise ValueError(
            f"Candidate {candidate_version} failed evaluation."
        )

    with open(candidate_metadata_path) as file:
        metadata = json.load(file)

    model_name = metadata["model_name"]

    # 3. Update registry atomically.
    with transaction.atomic():
        registered_candidate, _ = MLModel.objects.get_or_create(
            name=model_name,
            version=candidate_version,
            defaults={
                "framework": "scikit-learn",
                "status": "registered",
                "description": f"Candidate model {candidate_version}",
                "artifact_path": str(
                    candidate_model_path.relative_to(PROJECT_ROOT)
                ),
                "metrics": evaluation["candidate_metrics"],
                "is_active": False,
            },
        )

        if registered_candidate.artifact_path != str(
            candidate_model_path.relative_to(PROJECT_ROOT)
        ):
            raise ValueError("Registered artifact path does not match candidate.")

        if registered_candidate.is_active:
            return registered_candidate

        # Deactivate the previous version.
        MLModel.objects.filter(
            name=model_name,
            is_active=True,
        ).update(
            is_active=False,
            status="registered",
        )

        # Activate candidate.
        registered_candidate.is_active = True
        registered_candidate.status = "healthy"
        registered_candidate.metrics = evaluation["candidate_metrics"]
        registered_candidate.description = (
            f"Promoted model version {candidate_version}"
        )
        registered_candidate.save()

    return registered_candidate


def rollback_model(target_version, incident_id=None, action=None):
    """
    Restore a previously registered model version.

    The target must exist in the registry and its artifact
    must be present and loadable.
    """

    model_name = "fraud_detection_random_forest"

    if action is None:
        action = RemediationAction.objects.create(
            incident_id=incident_id,
            action_type="rollback",
            description=f"Rollback to model version {target_version}.",
        )

    if incident_id is not None and action.incident_id != incident_id:
        raise ValueError("Remediation action does not belong to this incident.")

    if action.action_type != "rollback":
        raise ValueError("Remediation action is not a rollback action.")

    if action.status != "pending":
        raise ValueError(
            f"Cannot execute rollback action with status: {action.status}"
        )

    action.status = "running"
    action.started_at = timezone.now()
    action.save(update_fields=["status", "started_at"])
    try:
        with transaction.atomic():
            # Lock registry records while changing the active version.
            registered_models = MLModel.objects.select_for_update().filter(
                name=model_name
            )

            target = registered_models.get(version=target_version)

            if target.is_active:
                raise ValueError(
                    f"Model version {target_version} is already active."
                )

            if not target.artifact_path:
                raise ValueError("Target model has no artifact path.")

            artifact_path = (
                PROJECT_ROOT / target.artifact_path
            ).resolve()

            if not artifact_path.is_relative_to(PROJECT_ROOT.resolve()):
                raise ValueError("Invalid model artifact path.")

            if not artifact_path.is_file():
                raise FileNotFoundError(
                    f"Model artifact not found: {artifact_path}"
                )

            # Verify that the model artifact can actually be loaded.
            joblib.load(artifact_path)

            # Deactivate the current model.
            registered_models.filter(
                is_active=True
            ).update(
                is_active=False,
                status="registered",
            )

            # Activate the rollback target.
            target.is_active = True
            target.status = "healthy"
            target.save(
                update_fields=["is_active", "status", "updated_at"]
            )

            action.model = target
            action.status = "successful"
            action.execution_result = (
                f"Successfully rolled back to {target_version}."
            )
            action.metadata = {
                "restored_version": target_version,
                "artifact_path": target.artifact_path,
            }
            action.completed_at = timezone.now()
            action.save()

    except Exception as error:
        action.status = "failed"
        action.execution_result = str(error)
        action.completed_at = timezone.now()
        action.save()

        raise

    return action
