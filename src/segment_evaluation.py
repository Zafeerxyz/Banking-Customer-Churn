import json
from pathlib import Path

import pandas as pd
import yaml
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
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

    # 2. Load selected threshold
    with open("reports/threshold_analysis.json", "r") as file:
        threshold_results = json.load(file)

    threshold = threshold_results["selected_threshold"]

    # 3. Load training data
    train_data = pd.read_csv("data/processed/train.csv")

    X = train_data.drop(columns=[target])
    y = train_data[target]

    # 4. Recreate the validation split
    X_train, X_valid, y_train, y_valid = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=params["data"]["random_state"],
        stratify=y,
    )

    # 5. Train temporary model
    model = build_model(params)
    model.fit(X_train, y_train)

    # 6. Predict validation outcomes
    probabilities = model.predict_proba(X_valid)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    # 7. Prepare validation results
    evaluation_data = X_valid.copy()

    evaluation_data["actual"] = y_valid.to_numpy()
    evaluation_data["predicted"] = predictions

    # 8. Create age groups for segment analysis
    evaluation_data["Age_Group"] = pd.cut(
        evaluation_data["Age"],
        bins=[0, 25, 35, 45, 55, float("inf")],
        labels=["Under 25", "25-34", "35-44", "45-54", "55+"],
        right=False,
    )

    # 9. Calculate metrics by Geography and Age Group
    geography_results = calculate_segment_metrics(
        evaluation_data,
        "Geography",
    )

    age_results = calculate_segment_metrics(
        evaluation_data,
        "Age_Group",
    )

    # 10. Display results
    print(f"\nSelected threshold: {threshold:.2f}")

    print("\nPerformance by Geography")
    print("------------------------")
    print(pd.DataFrame(geography_results).to_string(index=False))

    print("\nPerformance by Age Group")
    print("-----------------------")
    print(pd.DataFrame(age_results).to_string(index=False))

    # 11. Save results
    output_dir = Path("reports")
    output_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(geography_results).to_csv(
        output_dir / "geography_segment_metrics.csv",
        index=False,
    )

    pd.DataFrame(age_results).to_csv(
        output_dir / "age_segment_metrics.csv",
        index=False,
    )

    results = {
        "threshold": threshold,
        "geography": geography_results,
        "age_group": age_results,
    }

    with open(output_dir / "segment_metrics.json", "w") as file:
        json.dump(results, file, indent=4)

    print("\nSegment results saved in reports/")


if __name__ == "__main__":
    main()
