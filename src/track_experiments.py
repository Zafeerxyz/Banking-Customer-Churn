import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from mlflow.models import infer_signature
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.feature_engineering import create_features
from src.preprocessing import (
    build_preprocessor,
    build_scaled_preprocessor,
)


def build_model(model, preprocessor):

    return Pipeline(
        steps=[
            (
                "feature_engineering",
                FunctionTransformer(create_features, validate=False),
            ),
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )


def get_feature_importance(model):

    estimator = model.named_steps["model"]
    preprocessor = model.named_steps["preprocessor"]

    feature_names = preprocessor.get_feature_names_out()

    if hasattr(estimator, "feature_importances_"):
        importance = estimator.feature_importances_

    elif hasattr(estimator, "coef_"):
        importance = np.abs(estimator.coef_[0])

    else:
        return None

    return (
        pd.DataFrame(
            {
                "feature": feature_names,
                "importance": importance,
            }
        )
        .sort_values("importance", ascending=False)
        .head(15)
    )


def main():

    # 1. Load configuration
    with open("params.yaml", "r") as file:
        params = yaml.safe_load(file)

    # 2. Load train and test datasets
    train_data = pd.read_csv("data/processed/train.csv")
    test_data = pd.read_csv("data/processed/test.csv")

    target = params["data"]["target"]

    X_train = train_data.drop(columns=[target])
    y_train = train_data[target]

    X_test = test_data.drop(columns=[target])
    y_test = test_data[target]

    # 3. Connect to MLflow
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("churn-model-comparison")

    # 4. Define three model families
    models = {
        "Logistic_Regression": (
            LogisticRegression(
                C=1.0,
                max_iter=1000,
                random_state=42,
            ),
            build_scaled_preprocessor(),
        ),
        "Random_Forest": (
            RandomForestClassifier(
                n_estimators=200,
                max_depth=None,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1,
            ),
            build_preprocessor(),
        ),
        "Gradient_Boosting": (
            GradientBoostingClassifier(
                n_estimators=params["model"]["n_estimators"],
                learning_rate=params["model"]["learning_rate"],
                max_depth=params["model"]["max_depth"],
                random_state=params["model"]["random_state"],
            ),
            build_preprocessor(),
        ),
    }

    # 5. Train and track each model
    for model_name, (estimator, preprocessor) in models.items():
        with mlflow.start_run(run_name=model_name):
            model = build_model(estimator, preprocessor)

            # Train
            model.fit(X_train, y_train)

            # Predict
            predictions = model.predict(X_test)
            probabilities = model.predict_proba(X_test)[:, 1]

            # Calculate metrics
            metrics = {
                "accuracy": accuracy_score(y_test, predictions),
                "precision": precision_score(y_test, predictions, zero_division=0),
                "recall": recall_score(y_test, predictions, zero_division=0),
                "f1": f1_score(y_test, predictions, zero_division=0),
                "roc_auc": roc_auc_score(y_test, probabilities),
            }

            # Log parameters
            mlflow.log_param("model_family", model_name)

            mlflow.log_params(estimator.get_params())

            mlflow.log_param(
                "preprocessing",
                type(preprocessor).__name__,
            )

            # Log metrics
            mlflow.log_metrics(metrics)

            # Create model signature
            input_example = X_train.head(5).copy()

            # Use floating-point schema for integer input columns.
            # This avoids integer/missing-value schema conflicts.
            integer_columns = input_example.select_dtypes(
                include=["int", "int32", "int64"]
            ).columns

            input_example[integer_columns] = input_example[integer_columns].astype(
                float
            )

            example_predictions = model.predict(input_example)

            signature = infer_signature(
                input_example,
                example_predictions,
            )
            # Log trained model
            mlflow.sklearn.log_model(
                sk_model=model,
                name="model",
                signature=signature,
                input_example=input_example,
                skops_trusted_types=[
                    "numpy.dtype",
                    "src.feature_engineering.create_features",
                    "sklearn.tree._tree.Tree",
                ],
            )

            # Create and log artifacts
            with tempfile.TemporaryDirectory() as temp_dir:
                temp_dir = Path(temp_dir)

                # Confusion matrix
                fig, ax = plt.subplots()

                ConfusionMatrixDisplay.from_predictions(
                    y_test,
                    predictions,
                    ax=ax,
                )

                ax.set_title(f"{model_name} - Confusion Matrix")

                confusion_path = temp_dir / "confusion_matrix.png"

                fig.savefig(confusion_path, bbox_inches="tight")
                plt.close(fig)

                mlflow.log_artifact(
                    str(confusion_path),
                    artifact_path="plots",
                )

                # Feature importance
                importance_df = get_feature_importance(model)

                if importance_df is not None:
                    fig, ax = plt.subplots(figsize=(10, 6))

                    ax.barh(
                        importance_df["feature"],
                        importance_df["importance"],
                    )

                    ax.invert_yaxis()
                    ax.set_title(f"{model_name} - Feature Importance")
                    ax.set_xlabel("Importance")

                    importance_path = temp_dir / "feature_importance.png"

                    fig.savefig(importance_path, bbox_inches="tight")
                    plt.close(fig)

                    mlflow.log_artifact(
                        str(importance_path),
                        artifact_path="plots",
                    )

            print(f"\n{model_name}")
            print(metrics)

    print("\nAll model experiments completed!")


if __name__ == "__main__":
    main()
