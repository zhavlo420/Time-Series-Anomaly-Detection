"""Walk-forward validation and forecasting/anomaly evaluation metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
)
from sklearn.model_selection import TimeSeriesSplit

from src.models import ForecastAnomalyDetector


def compute_forecast_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    denom = np.where(np.abs(y_true) < 1e-8, 1e-8, np.abs(y_true))
    mape = float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)
    coverage = float(np.mean((y_true >= lower) & (y_true <= upper)) * 100.0)
    return {
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "MAPE_pct": round(mape, 4),
        "prediction_interval_coverage_pct": round(coverage, 2),
    }


def compute_anomaly_metrics(y_true_anom: np.ndarray, y_pred_anom: np.ndarray) -> dict[str, float]:
    return {
        "precision": round(float(precision_score(y_true_anom, y_pred_anom, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true_anom, y_pred_anom, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true_anom, y_pred_anom, zero_division=0)), 4),
        "true_anomalies": int(np.sum(y_true_anom)),
        "predicted_anomalies": int(np.sum(y_pred_anom)),
    }


def walk_forward_validate(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = "value",
    n_splits: int = 4,
    model_kwargs: dict | None = None,
) -> list[dict]:
    """Perform chronological walk-forward validation with zero future leakage."""
    tscv = TimeSeriesSplit(n_splits=n_splits)
    fold_results: list[dict] = []

    for fold, (train_idx, val_idx) in enumerate(tscv.split(df), start=1):
        train_df = df.iloc[train_idx]
        val_df = df.iloc[val_idx]

        detector = ForecastAnomalyDetector(**(model_kwargs or {}))
        detector.fit(train_df[feature_cols], train_df[target_col])
        preds = detector.predict(val_df[feature_cols], val_df[target_col])

        metrics = compute_forecast_metrics(
            preds["actual"].to_numpy(),
            preds["forecast"].to_numpy(),
            preds["lower_bound"].to_numpy(),
            preds["upper_bound"].to_numpy(),
        )
        metrics["fold"] = fold
        metrics["train_size"] = int(len(train_df))
        metrics["val_size"] = int(len(val_df))
        fold_results.append(metrics)

    return fold_results
