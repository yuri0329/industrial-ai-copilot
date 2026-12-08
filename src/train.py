
import json
import joblib
import mlflow
import pandas as pd

from pathlib import Path
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

# Project paths
ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

# 1. Load dataset
df = pd.read_csv(ROOT / "data/process/ai4i2020.csv")

features = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

X = df[features].copy()
X["Type"] = X["Type"].map({"L": 0, "M": 1, "H": 2})

# Fix feature names for XGBoost
X.columns = (
    X.columns
    .str.replace("[", "(", regex=False)
    .str.replace("]", ")", regex=False)
)

features = X.columns.tolist()

y = df["Machine failure"]

# 2. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 3. MLflow settings
mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
mlflow.set_experiment("Industrial-AI-Optimization")

params = {
    "n_estimators": 150,
    "max_depth": 5,
    "learning_rate": 0.05,
    "random_state": 42,
    "n_jobs": 2,
    "eval_metric": "logloss",
    "tree_method": "hist"
}

# 4. Model training
with mlflow.start_run(run_name="XGBoost-CPU") as run:

    model = XGBClassifier(**params)
    model.fit(X_train, y_train)

    # 5. Evaluation
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(
            y_test, y_pred, zero_division=0
        ),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "auroc": roc_auc_score(y_test, y_prob),
        "pr_auc_ap": average_precision_score(
            y_test, y_prob
        )
    }

    # 6. Save model
    bundle = {
        "model": model,
        "features": features,
        "run_id": run.info.run_id,
        "bounds": {
            col: [
                float(X_train[col].quantile(0.01)),
                float(X_train[col].quantile(0.99))
            ]
            for col in features[1:]
        }
    }

    joblib.dump(
        bundle,
        MODEL_DIR / "xgboost_model.pkl"
    )

    X_test.assign(
        predicted_risk=y_prob
    ).to_csv(
        MODEL_DIR / "test_samples.csv",
        index=False
    )

    with open(MODEL_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    # 7. MLflow logging
    mlflow.log_params(params)
    mlflow.log_metrics(metrics)
    mlflow.log_artifact(
        str(MODEL_DIR / "xgboost_model.pkl")
    )
    mlflow.log_artifact(
        str(MODEL_DIR / "metrics.json")
    )

    print("\n[Model Performance]")

    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")

    print("\n[MLflow Run ID]")
    print(run.info.run_id)

print("\nTraining completed.")
