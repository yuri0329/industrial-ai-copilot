
import joblib
import mlflow
import numpy as np
import pandas as pd

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"

# 1. Load trained model
bundle = joblib.load(
    MODEL_DIR / "xgboost_model.pkl"
)

model = bundle["model"]
features = bundle["features"]
bounds = bundle["bounds"]

speed = "Rotational speed (rpm)"
torque = "Torque (Nm)"


def calculate_power(rpm, torque_nm):
    return 2 * np.pi * rpm * torque_nm / 60


def optimize_conditions(current):

    current = current[features].copy()

    current_df = current.to_frame().T

    before = float(
        model.predict_proba(current_df)[0, 1]
    )

    current_power = calculate_power(
        current[speed], current[torque]
    )

    # 2. Define search ranges
    def candidate_values(col):

        low = max(
            bounds[col][0],
            current[col] * 0.9
        )

        high = min(
            bounds[col][1],
            current[col] * 1.1
        )

        if low > high:
            raise ValueError(
                f"No feasible search range: {col}"
            )

        values = np.linspace(low, high, 50)

        if low <= current[col] <= high:
            values = np.append(values, current[col])

        return values

    # 3. Generate feasible candidates
    candidates = []

    for rpm in candidate_values(speed):
        for tq in candidate_values(torque):

            power = calculate_power(rpm, tq)

            if not (
                current_power * 0.9
                <= power
                <= current_power * 1.1
            ):
                continue

            row = current.copy()

            row[speed] = rpm
            row[torque] = tq

            candidates.append(row)

    if not candidates:
        raise ValueError("No feasible candidates.")

    # 4. Predict candidate risks
    candidate_df = pd.DataFrame(
        candidates
    )[features]

    risks = model.predict_proba(
        candidate_df
    )[:, 1]

    best_idx = int(np.argmin(risks))

    optimized = candidate_df.iloc[best_idx]

    after = float(risks[best_idx])

    reduction = (
        (before - after) / before * 100
        if before > 0 else 0
    )

    # 5. Create result table
    result = pd.DataFrame({
        "Current": current,
        "Optimized": optimized
    })

    result.loc["Power (W)"] = [
        current_power,
        calculate_power(
            optimized[speed],
            optimized[torque]
        )
    ]

    result.loc["Predicted Risk Score"] = [
        before, after
    ]

    return result, before, after, reduction, len(candidates)


if __name__ == "__main__":

    # 6. Select demonstration sample
    samples = pd.read_csv(
        MODEL_DIR / "test_samples.csv"
    )

    for col in [speed, torque]:
        low, high = bounds[col]

        samples = samples[
            samples[col].between(low, high)
        ]

    if samples.empty:
        raise ValueError("No feasible test samples.")

    current = samples.sort_values(
        "predicted_risk",
        ascending=False
    ).iloc[0]

    # 7. Run optimization
    result, before, after, reduction, count = (
        optimize_conditions(current)
    )

    print("\n[Optimization Results]")
    print(result.round(4))

    print("\n[Summary]")
    print(f"Candidates: {count}")
    print(f"Before: {before:.4f}")
    print(f"After: {after:.4f}")
    print(f"Risk Reduction: {reduction:.2f}%")

    result.to_csv(
        MODEL_DIR / "optimization_result.csv"
    )

    # 8. MLflow logging
    mlflow.set_tracking_uri(
        f"sqlite:///{ROOT / 'mlflow.db'}"
    )

    mlflow.set_experiment(
        "Industrial-AI-Optimization"
    )

    with mlflow.start_run(
        run_name="Constrained-Optimization"
    ):

        mlflow.log_params({
            "model_run_id": bundle["run_id"],
            "algorithm": "Constrained Grid Search",
            "speed_tolerance": 0.1,
            "torque_tolerance": 0.1,
            "power_tolerance": 0.1,
            "grid_size": 50
        })

        mlflow.log_metrics({
            "risk_before": before,
            "risk_after": after,
            "risk_reduction": reduction,
            "feasible_candidates": count
        })

        mlflow.log_artifact(
            str(MODEL_DIR / "optimization_result.csv")
        )

    print("\nOptimization completed.")
