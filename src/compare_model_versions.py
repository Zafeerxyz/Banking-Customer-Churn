import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

MODEL_FILES = {
    "v1_baseline": "artifacts/best_model.joblib",
    "v2_optuna": "artifacts/best_optuna_model.joblib",
}


def calculate_metrics(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()

    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_true, predictions, zero_division=0)),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def calculate_cost(metrics, fn_cost, fp_cost):
    fn_amount = metrics["false_negative"] * fn_cost
    fp_amount = metrics["false_positive"] * fp_cost

    return {
        "false_negative_cost": float(fn_amount),
        "false_positive_cost": float(fp_amount),
        "total_cost": float(fn_amount + fp_amount),
    }


def select_threshold(y_true, probabilities, fn_cost, fp_cost):
    best_result = None

    for threshold in np.arange(0.01, 1.00, 0.01):
        metrics = calculate_metrics(y_true, probabilities, threshold)

        costs = calculate_cost(metrics, fn_cost, fp_cost)

        result = {
            "threshold": round(float(threshold), 2),
            **metrics,
            **costs,
        }

        if best_result is None or result["total_cost"] < best_result["total_cost"]:
            best_result = result

    return best_result


def calculate_segment_metrics(data, segment_column):
    results = []

    for segment, group in data.groupby(segment_column, dropna=False):
        y_true = group["actual"]
        y_pred = group["predicted"]

        results.append(
            {
                "segment": str(segment),
                "customers": len(group),
                "actual_churners": int(y_true.sum()),
                "predicted_churners": int(y_pred.sum()),
                "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                "recall": float(recall_score(y_true, y_pred, zero_division=0)),
                "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
                "false_negatives": int(((y_true == 1) & (y_pred == 0)).sum()),
            }
        )

    return results


def main():
    # 1. Load configuration
    with open("params.yaml", "r") as file:
        params = yaml.safe_load(file)

    target = params["data"]["target"]
    random_state = params["data"]["random_state"]

    fn_cost = params["evaluation"]["false_negative_cost"]
    fp_cost = params["evaluation"]["false_positive_cost"]

    # 2. Load train and test datasets
    train_data = pd.read_csv("data/processed/train.csv")
    test_data = pd.read_csv("data/processed/test.csv")

    X = train_data.drop(columns=[target])
    y = train_data[target]

    X_test = test_data.drop(columns=[target])
    y_test = test_data[target]

    # 3. Create one common validation split
    X_fit, X_valid, y_fit, y_valid = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=random_state,
        stratify=y,
    )

    print("Training rows:", len(X_fit))
    print("Validation rows:", len(X_valid))
    print("Test rows:", len(X_test))

    output = {
        "business_cost_assumptions": {
            "false_negative_cost": fn_cost,
            "false_positive_cost": fp_cost,
        },
        "models": {},
    }

    plt.figure(figsize=(9, 7))
    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect calibration",
    )

    # 4. Evaluate both registered model versions
    for model_name, model_path in MODEL_FILES.items():
        print(f"\nEvaluating {model_name}...")

        # Load the fully trained model
        full_model = joblib.load(model_path)

        # Clone it to create an unfitted model with identical settings
        validation_model = clone(full_model)

        # Train on the common training portion
        validation_model.fit(X_fit, y_fit)

        # Validation probabilities
        valid_probabilities = validation_model.predict_proba(X_valid)[:, 1]

        # 5. Select threshold using validation business cost
        best_threshold = select_threshold(
            y_valid,
            valid_probabilities,
            fn_cost,
            fp_cost,
        )

        threshold = best_threshold["threshold"]

        # 6. Validation calibration
        brier_score = brier_score_loss(y_valid, valid_probabilities)

        fraction_positive, mean_predicted = calibration_curve(
            y_valid,
            valid_probabilities,
            n_bins=10,
            strategy="uniform",
        )

        plt.plot(
            mean_predicted,
            fraction_positive,
            marker="o",
            label=model_name,
        )

        # 7. Validation segment evaluation
        validation_predictions = (valid_probabilities >= threshold).astype(int)

        segment_data = X_valid.copy()
        segment_data["actual"] = y_valid.to_numpy()
        segment_data["predicted"] = validation_predictions

        segment_data["Age_Group"] = pd.cut(
            segment_data["Age"],
            bins=[0, 25, 35, 45, 55, float("inf")],
            labels=["Under 25", "25-34", "35-44", "45-54", "55+"],
            right=False,
        )

        geography_results = calculate_segment_metrics(segment_data, "Geography")

        age_results = calculate_segment_metrics(segment_data, "Age_Group")

        # 8. Evaluate the fully trained model on untouched test data
        test_probabilities = full_model.predict_proba(X_test)[:, 1]

        test_metrics = calculate_metrics(
            y_test,
            test_probabilities,
            threshold,
        )

        test_cost = calculate_cost(
            test_metrics,
            fn_cost,
            fp_cost,
        )

        # 9. Save this model's results
        output["models"][model_name] = {
            "model_path": model_path,
            "selected_threshold": threshold,
            "validation": {
                "best_threshold_result": best_threshold,
                "brier_score": float(brier_score),
                "geography_segments": geography_results,
                "age_segments": age_results,
            },
            "test": {
                "metrics": test_metrics,
                "business_cost": test_cost,
            },
        }

        print(f"Selected threshold: {threshold:.2f}")
        print(f"Validation Brier score: {brier_score:.4f}")
        print(f"Test F1: {test_metrics['f1_score']:.4f}")
        print(f"Test cost: ₹{test_cost['total_cost']:,.2f}")

        # Save segment reports
        pd.DataFrame(geography_results).to_csv(
            f"reports/{model_name}_geography.csv",
            index=False,
        )

        pd.DataFrame(age_results).to_csv(
            f"reports/{model_name}_age.csv",
            index=False,
        )

    # 10. Save calibration comparison
    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Fraction of Positive Class")
    plt.title("Model Calibration Comparison")
    plt.legend()
    plt.grid(True)

    Path("reports").mkdir(parents=True, exist_ok=True)

    plt.savefig(
        "reports/model_calibration_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    # 11. Save complete comparison
    with open("reports/model_comparison.json", "w") as file:
        json.dump(output, file, indent=4)

    print("\nModel comparison completed.")
    print("Results: reports/model_comparison.json")
    print("Calibration: reports/model_calibration_comparison.png")


if __name__ == "__main__":
    main()
