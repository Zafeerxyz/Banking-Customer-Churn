import json

import joblib
import pandas as pd
import yaml
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def main():

    # 1. Load configuration
    with open("params.yaml", "r") as file:
        params = yaml.safe_load(file)

    # 2. Load test dataset
    test_data = pd.read_csv("data/processed/test.csv")

    # 3. Separate features and target
    target = params["data"]["target"]

    X_test = test_data.drop(columns=[target])
    y_test = test_data[target]

    # 4. Load trained model
    model_path = params["artifacts"]["model_path"]
    model = joblib.load(model_path)

    # 5. Generate predictions
    y_probability = model.predict_proba(X_test)[:, 1]

    threshold = params["evaluation"]["threshold"]
    y_pred = (y_probability >= threshold).astype(int)

    # 6. Calculate metrics
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
    }

    # 7. Save metrics
    with open("metrics.json", "w") as file:
        json.dump(metrics, file, indent=4)

    print("\nModel Evaluation")
    print("----------------")

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nMetrics saved to metrics.json")


if __name__ == "__main__":
    main()
