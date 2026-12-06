
import pytest

from mlops.models import MLModel
from src.automlops.models.predict import predict_transaction


def valid_transaction():
    return {
        "age": 35,
        "income": 60000,
        "transaction_amount": 250,
        "transaction_count": 4,
        "account_age": 24,
    }


def test_missing_feature():
    transaction = valid_transaction()
    del transaction["account_age"]

    with pytest.raises(ValueError, match="Missing features"):
        predict_transaction(transaction)


def test_extra_feature():
    transaction = valid_transaction()
    transaction["location"] = "India"

    with pytest.raises(ValueError, match="Unexpected features"):
        predict_transaction(transaction)


def test_non_numeric_value():
    transaction = valid_transaction()
    transaction["age"] = "thirty-five"

    with pytest.raises(ValueError, match="must be numeric"):
        predict_transaction(transaction)


def test_invalid_age():
    transaction = valid_transaction()
    transaction["age"] = 15

    with pytest.raises(ValueError, match="Age must be"):
        predict_transaction(transaction)


def test_negative_transaction_amount():
    transaction = valid_transaction()
    transaction["transaction_amount"] = -250

    with pytest.raises(ValueError, match="Transaction amount"):
        predict_transaction(transaction)


@pytest.mark.django_db
def test_valid_transaction():
    MLModel.objects.create(
        name="fraud_detection_random_forest",
        version="v1",
        framework="scikit-learn",
        status="healthy",
        description="Test active fraud detection model",
        artifact_path="artifacts/models/fraud_model.pkl",
        metrics={},
        is_active=True,
    )

    result = predict_transaction(valid_transaction())

    assert result["prediction"] in [0, 1]
    assert result["label"] in ["Fraud", "Legitimate"]
    assert 0 <= result["fraud_probability"] <= 1
