import os

from mlflow import MlflowClient, set_tracking_uri
from mlflow.sklearn import load_model

TRACKING_URI = os.getenv("TRACKING_URI", "http://host.docker.internal:5000")
MODEL_NAME = os.getenv("MODEL_NAME", "Banking-Customer-Churn")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "champion")


def load_champion_model():
    """Load the current champion model from MLflow."""

    set_tracking_uri(TRACKING_URI)

    client = MlflowClient()

    model_version = client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)

    model = load_model(f"models:/{MODEL_NAME}@{MODEL_ALIAS}")

    return model, model_version.version
