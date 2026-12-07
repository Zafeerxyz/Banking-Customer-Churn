import argparse
import time
import uuid
from pathlib import Path

import pandas as pd
from pydantic import ValidationError

from api.config import DECISION_THRESHOLD
from api.schemas.prediction import CustomerPredictionRequest
from api.services.model_loader import load_champion_model
from api.services.prediction_logger import initialize_database, log_prediction


def validate_input_data(data: pd.DataFrame) -> pd.DataFrame:
    """Validate every customer record using the existing Pydantic schema."""

    expected_columns = list(CustomerPredictionRequest.model_fields.keys())

    missing_columns = set(expected_columns) - set(data.columns)
    unexpected_columns = set(data.columns) - set(expected_columns)

    if missing_columns or unexpected_columns:
        raise ValueError(
            f"CSV column mismatch. "
            f"Missing: {sorted(missing_columns)}. "
            f"Unexpected: {sorted(unexpected_columns)}"
        )

    validated_records = []

    for index, record in enumerate(data.to_dict(orient="records"), start=2):
        try:
            customer = CustomerPredictionRequest.model_validate(record)
            validated_records.append(customer.model_dump())

        except ValidationError as exc:
            raise ValueError(
                f"Invalid customer record at CSV row {index}:\n{exc}"
            ) from exc

    return pd.DataFrame(validated_records)


def run_batch(input_path: Path, output_path: Path):
    """Score a CSV of customers and persist the predictions."""

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    # Read and validate input records
    raw_data = pd.read_csv(input_path)

    if raw_data.empty:
        raise ValueError("Input CSV contains no customer records.")

    input_data = validate_input_data(raw_data)

    print(f"Validated {len(input_data)} customer records.")

    # Load registered champion model
    model, model_version = load_champion_model()

    # Generate predictions for the entire batch
    start_time = time.perf_counter()

    probabilities = model.predict_proba(input_data)[:, 1]

    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

    predictions = [
        int(probability >= DECISION_THRESHOLD) for probability in probabilities
    ]

    # Prepare output
    results = input_data.copy()
    results["prediction"] = predictions
    results["prediction_label"] = [
        "Churn" if prediction == 1 else "No Churn" for prediction in predictions
    ]
    results["churn_probability"] = probabilities
    results["decision_threshold"] = DECISION_THRESHOLD
    results["model_version"] = str(model_version)

    # Save predictions to CSV
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)

    # Persist predictions to the existing SQLite database
    initialize_database()
    request_id = str(uuid.uuid4())

    for customer, prediction, probability in zip(
        input_data.to_dict(orient="records"),
        predictions,
        probabilities,
    ):
        log_prediction(
            request_id=request_id,
            customer_input=customer,
            prediction=prediction,
            churn_probability=float(probability),
            decision_threshold=DECISION_THRESHOLD,
            model_version=model_version,
            latency_ms=latency_ms,
        )

    print("\nBatch inference completed.")
    print(f"Customers processed: {len(results)}")
    print(f"Champion model version: {model_version}")
    print(f"Decision threshold: {DECISION_THRESHOLD}")
    print(f"Prediction latency: {latency_ms} ms")
    print(f"Output saved to: {output_path}")
    print(f"Request ID: {request_id}")


def main():
    parser = argparse.ArgumentParser(
        description="Run batch churn predictions from a CSV file."
    )

    parser.add_argument(
        "--input",
        default="data/batch_input.csv",
        help="Path to input customer CSV.",
    )

    parser.add_argument(
        "--output",
        default="data/batch_predictions.csv",
        help="Path to output predictions CSV.",
    )

    args = parser.parse_args()

    run_batch(
        input_path=Path(args.input),
        output_path=Path(args.output),
    )


if __name__ == "__main__":
    main()
