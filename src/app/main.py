import json
import os
import time
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, ConfigDict, Field

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "model.joblib"
METADATA_PATH = PROJECT_ROOT / "artifacts" / "metadata.json"

if not METADATA_PATH.exists():
    METADATA_PATH = PROJECT_ROOT / "metadata.json"

with open(METADATA_PATH, "r") as f:
    model_metadata = json.load(f)

FEATURES = [
    "tenure_months",
    "monthly_charges",
    "support_calls",
    "contract",
    "internet_service",
]

model = joblib.load(MODEL_PATH)

# Prometheus metrics
REQUEST_COUNT = Counter(
    "http_requests_total",
    "Total number of HTTP requests",
    ["method", "path", "status"],
)

REQUEST_DURATION = Histogram(
    "http_request_duration_seconds",
    "HTTP request duration in seconds",
    ["method", "path"],
)

PREDICTION_PROBABILITY = Histogram(
    "prediction_probability",
    "Distribution of churn prediction probabilities",
    buckets=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)


class CustomerInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tenure_months: int = Field(ge=0)
    monthly_charges: float = Field(ge=0)
    support_calls: int = Field(ge=0)
    contract: Literal["month-to-month", "one-year", "two-year"]
    internet_service: Literal["fiber", "dsl", "none"]


class PredictionResponse(BaseModel):
    churn_probability: float


app = FastAPI(
    title="AI381 Customer Churn API",
    description="Predict customer churn probability.",
    version="1.0.0",
)


@app.middleware("http")
async def record_metrics(request: Request, call_next):
    start_time = time.perf_counter()
    response = await call_next(request)
    duration = time.perf_counter() - start_time

    if request.url.path != "/metrics":
        REQUEST_COUNT.labels(
            method=request.method,
            path=request.url.path,
            status=str(response.status_code),
        ).inc()

        REQUEST_DURATION.labels(
            method=request.method,
            path=request.url.path,
        ).observe(duration)

    return response


@app.get("/metrics")
def metrics():
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "model_version": model_metadata["model_version"],
        "model": model_metadata["model"],
        "mlflow_run_id": model_metadata["mlflow_run_id"],
        "git_sha": os.getenv("GIT_SHA", "unknown"),
        "image_tag": os.getenv("IMAGE_TAG", "unknown"),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerInput):
    customer_data = pd.DataFrame(
        [customer.model_dump()],
        columns=FEATURES,
    )
    probability = float(model.predict_proba(customer_data)[0, 1])

    PREDICTION_PROBABILITY.observe(probability)

    return {"churn_probability": round(probability, 3)}
