"""FastAPI inference service for real-time time series anomaly detection."""

from __future__ import annotations

import os
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MODEL_PATH = os.getenv("MODEL_PATH", "artifacts/rf_forecaster.joblib")

app = FastAPI(
    title="Project 287 - Time Series Anomaly Detection API",
    version="1.0.0",
)

bundle = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None


class ObservationRequest(BaseModel):
    features: dict[str, float]
    actual_value: float


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": bundle is not None}


@app.post("/score")
def score_observation(req: ObservationRequest) -> dict:
    if bundle is None:
        raise HTTPException(
            status_code=503,
            detail="Model artifact not found. Run `python -m src.pipeline` first.",
        )

    detector = bundle["model"]
    feature_cols = bundle["feature_cols"]
    missing = [c for c in feature_cols if c not in req.features]
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing features: {missing}")

    X = pd.DataFrame([[req.features[c] for c in feature_cols]], columns=feature_cols)
    y = pd.Series([req.actual_value])
    pred = detector.predict(X, y).iloc[0]

    return {
        "actual": float(pred["actual"]),
        "forecast": round(float(pred["forecast"]), 4),
        "lower_bound": round(float(pred["lower_bound"]), 4),
        "upper_bound": round(float(pred["upper_bound"]), 4),
        "residual": round(float(pred["residual"]), 4),
        "residual_z": round(float(pred["residual_z"]), 4),
        "is_anomaly": bool(pred["is_anomaly_pred"] == 1),
    }
