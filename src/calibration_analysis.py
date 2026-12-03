import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml
from sklearn.calibration import calibration_curve
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.feature_engineering import create_features
from src.preprocessing import build_preprocessor


def build_model(params):

    return Pipeline(
        steps=[
            (
                "feature_engineering",
                FunctionTransformer(create_features, validate=False),
            ),
            ("preprocessor", build_preprocessor()),
            (
                "model",
                GradientBoostingClassifier(
                    n_estimators=params["model"]["n_estimators"],
                    learning_rate=params["model"]["learning_rate"],
                    max_depth=params["model"]["max_depth"],
                    random_state=params["model"]["random_state"],
                ),
            ),
        ]
    )


def main():

    # 1. Load configuration
    with open("params.yaml", "r") as file:
        params = yaml.safe_load(file)

    # 2. Load training data
    train_data = pd.read_csv("data/processed/train.csv")

    target = params["data"]["target"]

    X = train_data.drop(columns=[target])
    y = train_data[target]

    # 3. Create training and validation portions
    X_train, X_valid, y_train, y_valid = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=params["data"]["random_state"],
        stratify=y,
    )

    # 4. Train temporary model
    model = build_model(params)
    model.fit(X_train, y_train)

    # 5. Predict probabilities on validation data
    probabilities = model.predict_proba(X_valid)[:, 1]

    # 6. Calculate calibration curve
    fraction_positive, mean_predicted = calibration_curve(
        y_valid,
        probabilities,
        n_bins=10,
        strategy="uniform",
    )

    # 7. Calculate Brier score
    brier_score = brier_score_loss(y_valid, probabilities)

    print("\nCalibration Evaluation")
    print("----------------------")
    print(f"Brier Score: {brier_score:.4f}")

    # 8. Plot calibration curve
    plt.figure(figsize=(8, 6))

    plt.plot(
        mean_predicted,
        fraction_positive,
        marker="o",
        label="Gradient Boosting",
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect Calibration",
    )

    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Fraction of Positive Class")
    plt.title("Churn Model Calibration Curve")
    plt.legend()
    plt.grid(True)

    # 9. Save plot
    output_path = Path("reports/calibration_curve.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    # 10. Save score
    results = {
        "brier_score": float(brier_score),
    }

    with open("reports/calibration_metrics.json", "w") as file:
        json.dump(results, file, indent=4)

    print(f"Calibration curve saved to {output_path}")
    print("Calibration metrics saved to reports/calibration_metrics.json")


if __name__ == "__main__":
    main()
