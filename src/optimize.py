from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import optuna
import pandas as pd
import yaml
from mlflow.models import infer_signature
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.feature_engineering import create_features
from src.preprocessing import build_preprocessor

# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

with open(PROJECT_ROOT / "params.yaml", "r") as file:
    params = yaml.safe_load(file)

TRAIN_PATH = PROJECT_ROOT / "data/processed/train.csv"
TEST_PATH = PROJECT_ROOT / "data/processed/test.csv"

TARGET = params["data"]["target"]

MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "churn-experiments"

N_TRIALS = 15
CV_FOLDS = 3
RANDOM_STATE = 42


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

X_train = train_df.drop(columns=[TARGET])
y_train = train_df[TARGET]

X_test = test_df.drop(columns=[TARGET])
y_test = test_df[TARGET]


# --------------------------------------------------
# 3. OPTUNA OBJECTIVE FUNCTION
# --------------------------------------------------


def objective(trial):

    # Hyperparameter search space
    model_params = {
        "n_estimators": trial.suggest_int("n_estimators", 80, 250),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 5),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "subsample": trial.suggest_float("subsample", 0.7, 1.0),
        "random_state": RANDOM_STATE,
    }

    # Build ML pipeline
    model = Pipeline(
        steps=[
            (
                "feature_engineering",
                FunctionTransformer(
                    create_features,
                    validate=False,
                ),
            ),
            (
                "preprocessor",
                build_preprocessor(),
            ),
            (
                "model",
                GradientBoostingClassifier(**model_params),
            ),
        ]
    )

    # Stratified cross-validation
    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="f1",
        n_jobs=-1,
    )

    mean_f1 = scores.mean()

    # Log each trial as a nested MLflow run
    with mlflow.start_run(
        run_name=f"trial-{trial.number}",
        nested=True,
    ):
        mlflow.log_params(model_params)
        mlflow.log_metric("mean_cv_f1", mean_f1)

    return mean_f1


# --------------------------------------------------
# 4. FINAL MODEL TRAINING AND EVALUATION
# --------------------------------------------------


def train_and_evaluate(best_params):

    final_params = {
        **best_params,
        "random_state": RANDOM_STATE,
    }

    # Create final pipeline
    best_model = Pipeline(
        steps=[
            (
                "feature_engineering",
                FunctionTransformer(
                    create_features,
                    validate=False,
                ),
            ),
            (
                "preprocessor",
                build_preprocessor(),
            ),
            (
                "model",
                GradientBoostingClassifier(**final_params),
            ),
        ]
    )

    # Train on the complete training dataset
    best_model.fit(X_train, y_train)

    # Predictions on untouched test data
    y_pred = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)[:, 1]

    # Evaluation metrics
    test_metrics = {
        "test_accuracy": accuracy_score(y_test, y_pred),
        "test_precision": precision_score(y_test, y_pred, zero_division=0),
        "test_recall": recall_score(y_test, y_pred, zero_division=0),
        "test_f1": f1_score(y_test, y_pred, zero_division=0),
        "test_roc_auc": roc_auc_score(y_test, y_proba),
    }

    mlflow.log_metrics(test_metrics)

    print("\nOptimized Model Test Metrics")

    for metric, value in test_metrics.items():
        print(f"{metric}: {value:.4f}")

    # Save local model
    model_path = PROJECT_ROOT / "artifacts" / "best_optuna_model.joblib"

    model_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(best_model, model_path)

    print(f"\nModel saved at: {model_path}")

    # Prepare MLflow model signature
    input_example = X_train.head(5).copy()

    integer_columns = input_example.select_dtypes(include=["int64", "int32"]).columns

    input_example[integer_columns] = input_example[integer_columns].astype("float64")

    predictions = best_model.predict(input_example)

    signature = infer_signature(
        input_example,
        predictions,
    )

    # Log model to MLflow
    mlflow.sklearn.log_model(
        sk_model=best_model,
        name="optimized_model",
        signature=signature,
        input_example=input_example,
        skops_trusted_types=[
            "numpy.dtype",
            "src.feature_engineering.create_features",
            "sklearn.tree._tree.Tree",
        ],
    )

    # Save confusion matrix
    reports_dir = PROJECT_ROOT / "reports"

    reports_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    cm_path = reports_dir / "optuna_confusion_matrix.png"

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
    )

    plt.title("Optimized Gradient Boosting - Test Confusion Matrix")

    plt.tight_layout()
    plt.savefig(cm_path)
    plt.close()

    mlflow.log_artifact(str(cm_path))

    print(f"Confusion matrix saved at: {cm_path}")

    return test_metrics


# --------------------------------------------------
# 5. MAIN OPTIMIZATION WORKFLOW
# --------------------------------------------------

if __name__ == "__main__":
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name="Gradient-Boosting-Optuna-Study"):
        # Parent run metadata
        mlflow.log_param(
            "model_family",
            "GradientBoostingClassifier",
        )

        mlflow.log_param(
            "optimization_tool",
            "Optuna",
        )

        mlflow.log_param(
            "number_of_trials",
            N_TRIALS,
        )

        mlflow.log_param(
            "cross_validation_folds",
            CV_FOLDS,
        )

        mlflow.log_param(
            "optimization_metric",
            "f1",
        )

        # Create Optuna study
        study = optuna.create_study(
            direction="maximize",
            study_name="gradient-boosting-optimization",
        )

        # Execute optimization
        study.optimize(
            objective,
            n_trials=N_TRIALS,
        )

        print("\nOptimization completed!")

        print("Best CV F1:", study.best_value)

        print("Best parameters:", study.best_params)

        # Log best optimization results
        mlflow.log_metric(
            "best_cv_f1",
            study.best_value,
        )

        mlflow.log_params(
            {f"best_{key}": value for key, value in study.best_params.items()}
        )

        # Train and evaluate the optimized model
        test_metrics = train_and_evaluate(study.best_params)

        print("\nOptuna workflow completed successfully!")
