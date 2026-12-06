
import os
import sys
import django
import joblib
import pandas as pd

from pathlib import Path


# Locate the project root
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Add project root to Python's import path
sys.path.insert(0, str(PROJECT_ROOT))

# Initialize Django
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "webconfig.settings")
django.setup()

from monitoring.models import PredictionLog


MODEL_NAME = "fraud_detection_random_forest"




def load_model():
    from mlops.models import MLModel

    try:
        active_model = MLModel.objects.get(
            name=MODEL_NAME,
            is_active=True,
        )
    except MLModel.DoesNotExist:
        raise RuntimeError(
            f"No active model found in registry for {MODEL_NAME}."
        )

    model_path = PROJECT_ROOT / active_model.artifact_path

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Active model artifact not found: {model_path}"
        )

    return joblib.load(model_path)




def predict_transaction(transaction):
    """Validate input and predict whether a transaction is fraudulent."""

    required_features = [
        "age",
        "income",
        "transaction_amount",
        "transaction_count",
        "account_age",
    ]

    # 1. Check for missing features
    missing = set(required_features) - set(transaction.keys())

    if missing:
        raise ValueError(f"Missing features: {missing}")

    # 2. Check for unexpected features
    extra = set(transaction.keys()) - set(required_features)

    if extra:
        raise ValueError(f"Unexpected features: {extra}")

    # 3. Check numeric values
    for feature, value in transaction.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{feature} must be numeric")

    # 4. Validate allowed ranges
    if not 18 <= transaction["age"] <= 69:
        raise ValueError("Age must be between 18 and 69")

    if transaction["income"] < 0:
        raise ValueError("Income cannot be negative")

    if transaction["transaction_amount"] < 0:
        raise ValueError("Transaction amount cannot be negative")

    if transaction["transaction_count"] < 0:
        raise ValueError("Transaction count cannot be negative")

    if not 1 <= transaction["account_age"] <= 119:
        raise ValueError("Account age must be between 1 and 119")

    # 5. Load model and predict
    model = load_model()

    input_data = pd.DataFrame(
        [transaction],
        columns=required_features
    )

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    PredictionLog.objects.create(
    age=transaction["age"],
    income=transaction["income"],
    transaction_amount=transaction["transaction_amount"],
    transaction_count=transaction["transaction_count"],
    account_age=transaction["account_age"],
    prediction=int(prediction),
    fraud_probability=float(probability),
)

    return {
        "prediction": int(prediction),
        "label": "Fraud" if prediction == 1 else "Legitimate",
        "fraud_probability": round(float(probability), 4),
    }




if __name__ == "__main__":

    test_transactions = [
        {
            "age": 35,
            "income": 60000,
            "transaction_amount": 250,
            "transaction_count": 4,
            "account_age": 24,
        },
        {
            "age": 55,
            "income": 80000,
            "transaction_amount": 20,
            "transaction_count": 1,
            "account_age": 100,
        },
        {
            "age": 22,
            "income": 25000,
            "transaction_amount": 900,
            "transaction_count": 12,
            "account_age": 2,
        },
    ]

    for index, transaction in enumerate(test_transactions, start=1):
        result = predict_transaction(transaction)

        print(f"\nTransaction {index}")
        print("----------------------")
        print(f"Prediction: {result['label']}")
        print(f"Fraud probability: {result['fraud_probability']}")

