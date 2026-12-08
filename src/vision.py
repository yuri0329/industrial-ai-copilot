
import json
import joblib
import mlflow
import numpy as np
import pandas as pd

from pathlib import Path
from PIL import Image
from skimage.feature import hog
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)
from threadpoolctl import threadpool_limits


# Project paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data/images"
MODEL_DIR = ROOT / "models"

MODEL_DIR.mkdir(exist_ok=True)


# 1. Image feature extraction
def extract_features(image_path):

    with Image.open(image_path) as image:
        image = image.convert("L")
        image = image.resize((128, 128))
        image = np.asarray(image)

    features = hog(
        image,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    return features


# 2. Image prediction function
def predict_image(image_path):

    model = joblib.load(
        MODEL_DIR / "vision_model.pkl"
    )

    features = extract_features(
        image_path
    ).reshape(1, -1)

    prediction = int(model.predict(features)[0])
    score = float(
        model.decision_function(features)[0]
    )

    return {
        "prediction": prediction,
        "label": "Defective" if prediction else "Normal",
        "decision_score": score
    }


# 3. Training
def train():

    X, y, paths = [], [], []

    print("[Loading Images]")

    for folder in sorted(DATA_DIR.rglob("Imgs")):

        category = folder.parent.name

        if not category.startswith("MT_"):
            continue

        label = 0 if category == "MT_Free" else 1

        images = [
            p for p in folder.iterdir()
            if p.suffix.lower() in [".jpg", ".jpeg"]
        ]

        print(category, len(images))

        for image_path in images:

            X.append(extract_features(image_path))
            y.append(label)
            paths.append(str(image_path.relative_to(ROOT)))

    if len(set(y)) < 2:
        raise ValueError(
            "Both normal and defective images are required."
        )

    X = np.asarray(X)
    y = np.asarray(y)
    paths = np.asarray(paths)

    print("\n[Dataset]")
    print("Total:", len(y))
    print("Normal:", int(np.sum(y == 0)))
    print("Defective:", int(np.sum(y == 1)))

    # 4. Train / Test split
    X_train, X_test, y_train, y_test, _, test_paths = (
        train_test_split(
            X, y, paths,
            test_size=0.2,
            random_state=42,
            stratify=y
        )
    )

    # 5. MLflow configuration
    mlflow.set_tracking_uri(
        f"sqlite:///{ROOT / 'mlflow.db'}"
    )

    mlflow.set_experiment("Industrial-AI-Vision")

    with mlflow.start_run(run_name="HOG-SVM-CPU"):

        model = LinearSVC(
            C=1.0,
            class_weight="balanced",
            random_state=42,
            max_iter=5000
        )

        with threadpool_limits(limits=2):
            model.fit(X_train, y_train)

        # 6. Evaluation
        y_pred = model.predict(X_test)
        scores = model.decision_function(X_test)

        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(
                y_test, y_pred, zero_division=0
            ),
            "recall": recall_score(
                y_test, y_pred, zero_division=0
            ),
            "f1": f1_score(
                y_test, y_pred, zero_division=0
            ),
            "auroc": roc_auc_score(y_test, scores)
        }

        # 7. Save model and results
        joblib.dump(
            model,
            MODEL_DIR / "vision_model.pkl"
        )

        with open(
            MODEL_DIR / "vision_metrics.json", "w"
        ) as f:
            json.dump(metrics, f, indent=4)

        pd.DataFrame({
            "image_path": test_paths,
            "ground_truth": y_test,
            "prediction": y_pred,
            "decision_score": scores
        }).to_csv(
            MODEL_DIR / "vision_predictions.csv",
            index=False
        )

        # 8. MLflow logging
        mlflow.log_params({
            "model": "LinearSVC",
            "feature_extractor": "HOG",
            "image_size": 128,
            "class_weight": "balanced",
            "hardware": "CPU",
            "train_samples": len(y_train),
            "test_samples": len(y_test)
        })

        mlflow.log_metrics(metrics)

        for filename in [
            "vision_model.pkl",
            "vision_metrics.json",
            "vision_predictions.csv"
        ]:
            mlflow.log_artifact(
                str(MODEL_DIR / filename)
            )

        print("\n[Vision Model Performance]")

        for key, value in metrics.items():
            print(f"{key}: {value:.4f}")

        print("\n[Confusion Matrix]")
        print(confusion_matrix(y_test, y_pred))

    print("\nVision training completed.")


if __name__ == "__main__":
    train()
