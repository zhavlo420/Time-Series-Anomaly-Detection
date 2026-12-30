"""Unit tests for Project 287 anomaly detection workflow."""

import numpy as np
import pandas as pd

from src.data_loader import generate_synthetic_timeseries
from src.features import build_features
from src.models import ForecastAnomalyDetector


def test_generate_synthetic_timeseries():
    df = generate_synthetic_timeseries(periods=120, anomaly_count=5, random_seed=7)
    assert len(df) == 120
    assert {"date", "value", "is_anomaly_true"}.issubset(df.columns)
    assert df["is_anomaly_true"].sum() == 5


def test_build_features_no_nulls():
    df = generate_synthetic_timeseries(periods=100, missing_rate=0.0, random_seed=7)
    feat_df, cols = build_features(df, lags=[1, 7], rolling_windows=[7], include_calendar=True)
    assert len(cols) > 0
    assert feat_df[cols].isna().sum().sum() == 0
    assert len(feat_df) == 100 - 7


def test_detector_flags_large_spike():
    df = generate_synthetic_timeseries(periods=120, missing_rate=0.0, anomaly_count=0, random_seed=7)
    feat_df, cols = build_features(df, lags=[1, 7], rolling_windows=[7], include_calendar=True)
    train = feat_df.iloc[:-10]
    test = feat_df.iloc[-10:].copy()
    test.iloc[5, test.columns.get_loc("value")] += 50.0  # obvious spike

    det = ForecastAnomalyDetector(n_estimators=50, random_state=7, interval_z=2.5)
    det.fit(train[cols], train["value"])
    preds = det.predict(test[cols], test["value"])

    assert int(preds.iloc[5]["is_anomaly_pred"]) == 1
