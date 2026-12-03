import mlflow
from mlflow import MlflowClient

MODEL_NAME = "Banking-Customer-Churn"
TRACKING_URI = "http://127.0.0.1:5000"
MODEL_ALIAS = "champion"


def load_champion_model():
    """Load the current champion model from MLflow."""

    mlflow.set_tracking_uri(TRACKING_URI)

    client = MlflowClient()

    # Find which model version currently owns the champion alias
    model_version = client.get_model_version_by_alias(
        MODEL_NAME,
        MODEL_ALIAS,
    )

    # Load the registered model using its alias
    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{MODEL_ALIAS}")

    return model, model_version.version
