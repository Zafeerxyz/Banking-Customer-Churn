import json
import logging
import time
import uuid
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from prometheus_fastapi_instrumentator import Instrumentator

from api.config import DECISION_THRESHOLD
from api.schemas.prediction import (
    BatchPredictionRequest,
    CustomerPredictionRequest,
)
from api.services.model_loader import load_champion_model
from api.services.prediction_logger import initialize_database, log_prediction

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
)

logger = logging.getLogger("churn_api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_database()

    model, version = load_champion_model()
    app.state.model = model
    app.state.model_version = version

    print(f"Champion model version {version} loaded")
    yield
    print("FastAPI application shutting down")


app = FastAPI(
    title="Banking Customer Churn API",
    description="ML model serving API using MLflow Model Registry",
    version="1.0.0",
    lifespan=lifespan,
)

Instrumentator().instrument(app).expose(app, endpoint="/metrics")


@app.middleware("http")
async def log_requests(request: Request, call_next):
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id

    start_time = time.perf_counter()
    status_code = 500

    try:
        response = await call_next(request)
        status_code = response.status_code
        response.headers["X-Request-ID"] = request_id
        return response

    finally:
        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

        log_data = {
            "request_id": request_id,
            "method": request.method,
            "path": request.url.path,
            "status_code": status_code,
            "latency_ms": latency_ms,
        }

        logger.info(json.dumps(log_data))


@app.get("/")
def home():
    return {"message": "Banking Customer Churn API is running"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.get("/ready")
def readiness():
    model = getattr(app.state, "model", None)

    if model is None:
        return {"status": "not_ready", "model_loaded": False}

    return {"status": "ready", "model_loaded": True}


@app.get("/version")
def model_version():
    version = getattr(app.state, "model_version", None)

    return {
        "model_name": "Banking-Customer-Churn",
        "model_alias": "champion",
        "model_version": version,
    }


@app.post("/api/v1/predict")
def predict_customer(customer: CustomerPredictionRequest, request: Request):
    model = request.app.state.model
    model_version = request.app.state.model_version

    try:
        start_time = time.perf_counter()

        input_data = pd.DataFrame([customer.model_dump()])

        probabilities = model.predict_proba(input_data)[0]
        churn_probability = float(probabilities[1])

        prediction = int(churn_probability >= DECISION_THRESHOLD)

        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

        log_prediction(
            request_id=request.state.request_id,
            customer_input=customer.model_dump(),
            prediction=prediction,
            churn_probability=churn_probability,
            decision_threshold=DECISION_THRESHOLD,
            model_version=model_version,
            latency_ms=latency_ms,
        )

        return {
            "prediction": prediction,
            "prediction_label": "Churn" if prediction == 1 else "No Churn",
            "churn_probability": round(churn_probability, 4),
            "decision_threshold": DECISION_THRESHOLD,
            "model_name": "Banking-Customer-Churn",
            "model_version": model_version,
        }

    except Exception as exc:
        logger.exception("Single prediction failed")
        raise HTTPException(
            status_code=500,
            detail="Prediction failed",
        ) from exc


@app.post("/api/v1/predict/batch")
def predict_batch(batch: BatchPredictionRequest, request: Request):
    model = request.app.state.model
    model_version = request.app.state.model_version
    request_id = request.state.request_id

    try:
        start_time = time.perf_counter()

        input_data = pd.DataFrame(
            [customer.model_dump() for customer in batch.customers]
        )

        probabilities = model.predict_proba(input_data)[:, 1]

        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

        results = []

        for customer, probability in zip(batch.customers, probabilities):
            churn_probability = float(probability)
            prediction = int(churn_probability >= DECISION_THRESHOLD)

            customer_input = customer.model_dump()

            log_prediction(
                request_id=request_id,
                customer_input=customer_input,
                prediction=prediction,
                churn_probability=churn_probability,
                decision_threshold=DECISION_THRESHOLD,
                model_version=model_version,
                latency_ms=latency_ms,
            )

            results.append(
                {
                    "prediction": prediction,
                    "prediction_label": ("Churn" if prediction == 1 else "No Churn"),
                    "churn_probability": round(churn_probability, 4),
                    "decision_threshold": DECISION_THRESHOLD,
                }
            )

        return {
            "total_customers": len(results),
            "results": results,
            "request_id": request_id,
            "model_name": "Banking-Customer-Churn",
            "model_version": model_version,
        }

    except Exception as exc:
        logger.exception("Batch prediction failed")
        raise HTTPException(
            status_code=500,
            detail="Batch prediction failed",
        ) from exc
