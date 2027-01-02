import joblib
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient

# Connect to the MLflow tracking server
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("churn-experiments")

client = MlflowClient()

MODEL_NAME = "Banking-Customer-Churn"

MODELS = [
    {
        "version_name": "baseline",
        "path": "artifacts/best_model.joblib",
        "role": "champion",
    },
    {
        "version_name": "optuna_tuned",
        "path": "artifacts/best_optuna_model.joblib",
        "role": "challenger",
    },
]

trusted_types = [
    "numpy.dtype",
    "src.feature_engineering.create_features",
    "sklearn.tree._tree.Tree",
]


def register_model(model_info):
    print(f"\nRegistering {model_info['version_name']} model...")

    model = joblib.load(model_info["path"])

    with mlflow.start_run(run_name=f"registry-{model_info['version_name']}") as run:
        mlflow.log_param("model_version_name", model_info["version_name"])
        mlflow.log_param("model_role", model_info["role"])

        mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            skops_trusted_types=trusted_types,
        )

        model_uri = f"runs:/{run.info.run_id}/model"

    registered = mlflow.register_model(
        model_uri=model_uri,
        name=MODEL_NAME,
    )

    version = registered.version

    client.set_model_version_tag(
        MODEL_NAME,
        version,
        "role",
        model_info["role"],
    )

    client.set_model_version_tag(
        MODEL_NAME,
        version,
        "source_file",
        model_info["path"],
    )

    client.set_registered_model_alias(
        MODEL_NAME,
        model_info["role"],
        version,
    )

    print(f"Registered version: {version}")
    print(f"Alias assigned: {model_info['role']}")


def main():
    for model_info in MODELS:
        register_model(model_info)

    print("\nModel registration completed.")

    print("\nRegistered model versions:")
    for version in client.search_model_versions(f"name='{MODEL_NAME}'"):
        print(f"Version: {version.version}, Tags: {version.tags}")


if __name__ == "__main__":
    main()
