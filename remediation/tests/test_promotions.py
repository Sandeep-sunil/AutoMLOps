
import json
import pytest
import joblib
from mlops.models import MLModel
from remediation.promotions import promote_candidate


@pytest.fixture
def promotion_setup(tmp_path, monkeypatch):

    # 1. Create the currently active model.
    active_model = MLModel.objects.create(
        name="fraud_detection_random_forest",
        version="v1",
        framework="scikit-learn",
        status="healthy",
        is_active=True,
        artifact_path="artifacts/models/versions/v1/fraud_model.pkl",
        metrics={
            "recall": 0.68,
            "f1_score": 0.70,
            "roc_auc": 0.75,
        },
    )

    # 2. Create a temporary candidate directory.
    candidate_dir = tmp_path / "v2"
    candidate_dir.mkdir()

    model_path = candidate_dir / "fraud_model.pkl"
    metrics_path = candidate_dir / "metrics.json"
    metadata_path = candidate_dir / "metadata.json"

    joblib.dump({"model": "test"}, model_path)

    candidate_metrics = {
        "recall": 0.75,
        "f1_score": 0.78,
        "roc_auc": 0.82,
    }

    metrics_path.write_text(
        json.dumps(candidate_metrics)
    )

    metadata_path.write_text(
        json.dumps({
            "model_name": "fraud_detection_random_forest"
        })
    )

    # 3. Redirect artifact paths to the temporary directory.
    monkeypatch.setattr(
        "remediation.promotions.VERSIONS_DIR",
        tmp_path,
    )
    monkeypatch.setattr(
    "remediation.promotions.PROJECT_ROOT",
    tmp_path.parent,
    )

    monkeypatch.setattr(
        "remediation.evaluation.VERSIONS_DIR",
        tmp_path,
    )

    return active_model, candidate_metrics, tmp_path


@pytest.mark.django_db
def test_successful_candidate_promotion(promotion_setup):

    active_model, candidate_metrics, _ = promotion_setup

    # 4. Promote candidate v2.
    promoted_model = promote_candidate("v2")

    # 5. Verify the previous model is deactivated.
    active_model.refresh_from_db()

    assert active_model.is_active is False
    assert active_model.status == "registered"

    # 6. Verify the candidate is activated.
    assert promoted_model.version == "v2"
    assert promoted_model.is_active is True
    assert promoted_model.status == "healthy"
    assert promoted_model.metrics == candidate_metrics


@pytest.mark.django_db
def test_candidate_fails_evaluation(promotion_setup):

    active_model, _, _ = promotion_setup

    # 1. Supply metrics that fail the evaluation.
    with pytest.MonkeyPatch.context() as monkeypatch:

        monkeypatch.setattr(
            "remediation.evaluation.load_metrics",
            lambda path: {
                "recall": 0.50,
                "f1_score": 0.55,
                "roc_auc": 0.60,
            },
        )

        with pytest.raises(ValueError):
            promote_candidate("v2")

    # 2. Verify the original model remains active.
    active_model.refresh_from_db()

    assert active_model.is_active is True
    assert active_model.version == "v1"

    # 3. Candidate must not be registered.
    assert not MLModel.objects.filter(
        version="v2"
    ).exists()


@pytest.mark.django_db
def test_promotion_rejects_missing_artifact(promotion_setup):

    active_model, _, tmp_path = promotion_setup

    # 1. Delete the candidate model artifact.
    candidate_model_path = (
        tmp_path / "v2" / "fraud_model.pkl"
    )

    candidate_model_path.unlink()

    # 2. Promotion must fail.
    with pytest.raises(FileNotFoundError):
        promote_candidate("v2")

    # 3. Original model must remain active.
    active_model.refresh_from_db()

    assert active_model.is_active is True
    assert active_model.version == "v1"
