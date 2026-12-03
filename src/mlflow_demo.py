import mlflow

# Connect Python to our MLflow server
mlflow.set_tracking_uri("http://127.0.0.1:5000")

# Create or select an experiment
mlflow.set_experiment("churn-experiments")

# Start one run
with mlflow.start_run(run_name="first-test-run"):
    # Log a parameter
    mlflow.log_param("model_family", "demo")

    # Log a metric
    mlflow.log_metric("accuracy", 0.85)

    print("First MLflow run completed!")
