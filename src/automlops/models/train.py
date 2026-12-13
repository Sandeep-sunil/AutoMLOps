
import json
import joblib
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)


# --------------------------------------------------
# 1. PROJECT PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "transactions.csv"

MODEL_DIR = PROJECT_ROOT / "artifacts" / "models"
VERSIONS_DIR = MODEL_DIR / "versions"
MODEL_PATH = MODEL_DIR / "fraud_model.pkl"
METRICS_PATH = MODEL_DIR / "metrics.json"
METADATA_PATH = MODEL_DIR / "metadata.json"

TARGET_COLUMN = "fraud"

RANDOM_STATE = 42
TEST_SIZE = 0.2


# --------------------------------------------------
# 2. LOAD AND VALIDATE DATA
# --------------------------------------------------

def load_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    if df.empty:
        raise ValueError("Dataset is empty.")

    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Missing target column: {TARGET_COLUMN}"
        )

    if df.isnull().any().any():
        raise ValueError(
            "Dataset contains missing values."
        )

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    if not all(pd.api.types.is_numeric_dtype(X[col]) for col in X.columns):
        raise ValueError("All model features must be numeric.")

    if not set(y.unique()).issubset({0, 1}):
        raise ValueError("Target must contain only 0 and 1.")

    if y.nunique() != 2 or y.value_counts().min() < 2:
        raise ValueError("Both classes need at least two samples.")

    print(f"Dataset loaded: {len(df)} records")
    print(f"Features: {list(X.columns)}")

    return X, y


# --------------------------------------------------
# 3. TRAIN MODEL
# --------------------------------------------------

def train_model():

    X, y = load_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    print("\nModel training completed.")


    # --------------------------------------------------
    # 4. MODEL EVALUATION
    # --------------------------------------------------

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),

        "precision": float(
            precision_score(y_test, predictions, zero_division=0)
        ),

        "recall": float(
            recall_score(y_test, predictions, zero_division=0)
        ),

        "f1_score": float(
            f1_score(y_test, predictions, zero_division=0)
        ),

        "roc_auc": float(
            roc_auc_score(y_test, probabilities)
        ),

        "confusion_matrix": confusion_matrix(
            y_test, predictions
        ).tolist(),

        "classification_report": classification_report(
            y_test,
            predictions,
            output_dict=True,
            zero_division=0,
        ),
    }


   
    # --------------------------------------------------
    # 5. CREATE NEW MODEL VERSION
    # --------------------------------------------------

    VERSIONS_DIR.mkdir(parents=True, exist_ok=True)

    existing_versions = [
        int(path.name[1:])
        for path in VERSIONS_DIR.glob("v*")
        if path.is_dir() and path.name[1:].isdigit()
    ]

    next_version = max(existing_versions, default=0) + 1

    version_name = f"v{next_version}"
    VERSION_DIR = VERSIONS_DIR / version_name

    VERSION_DIR.mkdir(parents=True, exist_ok=False)

    VERSION_MODEL_PATH = VERSION_DIR / "fraud_model.pkl"
    VERSION_METRICS_PATH = VERSION_DIR / "metrics.json"
    VERSION_METADATA_PATH = VERSION_DIR / "metadata.json"

    # --------------------------------------------------
    # 6. SAVE MODEL
    # --------------------------------------------------

    joblib.dump(model, VERSION_MODEL_PATH)

    # --------------------------------------------------
    # 7. SAVE METRICS
    # --------------------------------------------------

    with open(VERSION_METRICS_PATH, "w") as file:
        json.dump(metrics, file, indent=4)

    # --------------------------------------------------
    # 8. SAVE MODEL METADATA
    # --------------------------------------------------

    metadata = {
        "model_name": "fraud_detection_random_forest",
        "model_type": "RandomForestClassifier",
        "version": version_name,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset": str(DATA_PATH.relative_to(PROJECT_ROOT)),
        "total_samples": len(X),
        "training_samples": len(X_train),
        "testing_samples": len(X_test),
        "features": list(X.columns),
        "target": TARGET_COLUMN,
        "random_state": RANDOM_STATE,
        "model_parameters": model.get_params(),
        "metrics": metrics,
    }

    with open(VERSION_METADATA_PATH, "w") as file:
        json.dump(metadata, file, indent=4)

    # --------------------------------------------------
    # 9. DISPLAY RESULTS
    # --------------------------------------------------

    print("\n========== MODEL RESULTS ==========")

    for name in [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
    ]:
        print(f"{name}: {metrics[name]:.4f}")

    print("\nConfusion Matrix:")
    print(metrics["confusion_matrix"])

    print(f"\nCreated candidate version: {version_name}")
    print(f"Model: {VERSION_MODEL_PATH}")
    print(f"Metrics: {VERSION_METRICS_PATH}")
    print(f"Metadata: {VERSION_METADATA_PATH}")

    return model, metrics, version_name



# --------------------------------------------------
# 10. EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    train_model()



