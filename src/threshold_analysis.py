import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.feature_engineering import create_features
from src.preprocessing import build_preprocessor


def build_model(params):
    """Build the same model pipeline used in the main training script."""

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


def calculate_metrics(y_true, y_pred):
    """Calculate classification metrics and confusion-matrix counts."""

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def calculate_business_cost(y_true, y_pred, fn_cost, fp_cost):
    """Calculate the estimated cost of false negatives and false positives."""

    _tn, fp, fn, _tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    total_cost = (fn * fn_cost) + (fp * fp_cost)

    return {
        "false_negative_cost": float(fn * fn_cost),
        "false_positive_cost": float(fp * fp_cost),
        "total_cost": float(total_cost),
    }


def main():

    # 1. Load configuration
    with open("params.yaml", "r") as file:
        params = yaml.safe_load(file)

    fn_cost = params["evaluation"]["false_negative_cost"]
    fp_cost = params["evaluation"]["false_positive_cost"]

    # 2. Load the existing training data
    train_data = pd.read_csv("data/processed/train.csv")

    target = params["data"]["target"]

    X = train_data.drop(columns=[target])
    y = train_data[target]

    # 3. Create a validation split from training data
    X_train, X_valid, y_train, y_valid = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=params["data"]["random_state"],
        stratify=y,
    )

    print("Training portion:", X_train.shape)
    print("Validation portion:", X_valid.shape)

    # 4. Train a temporary model for threshold selection
    validation_model = build_model(params)
    validation_model.fit(X_train, y_train)

    # 5. Get validation probabilities
    validation_probabilities = validation_model.predict_proba(X_valid)[:, 1]

    # 6. Compare different thresholds
    threshold_results = []

    for threshold in np.arange(0.10, 0.91, 0.01):
        validation_predictions = (validation_probabilities >= threshold).astype(int)

        metrics = calculate_metrics(y_valid, validation_predictions)

        costs = calculate_business_cost(
            y_valid,
            validation_predictions,
            fn_cost,
            fp_cost,
        )

        threshold_results.append(
            {
                "threshold": round(float(threshold), 2),
                **metrics,
                **costs,
            }
        )

    # 7. Select the threshold with the lowest validation cost
    best_result = min(
        threshold_results,
        key=lambda result: result["total_cost"],
    )

    best_threshold = best_result["threshold"]

    print("\nBest Validation Threshold")
    print("-------------------------")
    print(f"Threshold: {best_threshold:.2f}")
    print(f"Validation F1: {best_result['f1_score']:.4f}")
    print(f"Validation Recall: {best_result['recall']:.4f}")
    print(f"Validation Precision: {best_result['precision']:.4f}")
    print(f"Estimated Business Cost: ₹{best_result['total_cost']:,.2f}")

    # 8. Load the existing model trained on the full training dataset
    model_path = Path(params["artifacts"]["model_path"])
    champion_model = joblib.load(model_path)

    # 9. Evaluate the existing model on the untouched test dataset
    test_data = pd.read_csv("data/processed/test.csv")

    X_test = test_data.drop(columns=[target])
    y_test = test_data[target]

    test_probabilities = champion_model.predict_proba(X_test)[:, 1]

    test_predictions = (test_probabilities >= best_threshold).astype(int)

    test_metrics = calculate_metrics(y_test, test_predictions)

    test_costs = calculate_business_cost(
        y_test,
        test_predictions,
        fn_cost,
        fp_cost,
    )

    print("\nFinal Test Evaluation")
    print("---------------------")
    print(f"Threshold: {best_threshold:.2f}")

    for metric, value in test_metrics.items():
        print(f"{metric}: {value}")

    print(f"Estimated Business Cost: ₹{test_costs['total_cost']:,.2f}")

    # 10. Save the results
    results = {
        "selected_threshold": best_threshold,
        "business_cost_assumptions": {
            "false_negative_cost": fn_cost,
            "false_positive_cost": fp_cost,
        },
        "validation_best_result": best_result,
        "test_metrics": test_metrics,
        "test_business_cost": test_costs,
    }

    output_path = Path("reports/threshold_analysis.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as file:
        json.dump(results, file, indent=4)

    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
