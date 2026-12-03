import mlflow
from mlflow import MlflowClient

mlflow.set_tracking_uri("http://127.0.0.1:5000")

client = MlflowClient()

client.set_registered_model_alias(
    name="Banking-Customer-Churn",
    alias="champion",
    version="1",
)

champion = client.get_model_version_by_alias(
    "Banking-Customer-Churn",
    "champion",
)

print("Restored champion version:", champion.version)
