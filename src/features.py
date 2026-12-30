"""Leak-free feature engineering for time series anomaly detection."""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_features(
    df: pd.DataFrame,
    date_col: str = "date",
    target_col: str = "value",
    lags: list[int] | None = None,
    rolling_windows: list[int] | None = None,
    include_calendar: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Create lag features, shifted rolling statistics, and calendar indicators.

    All rolling windows and lags are strictly shifted by 1 period so future
    values never leak into the current timestamp's feature vector.
    """
    lags = lags or [1, 7, 14]
    rolling_windows = rolling_windows or [7, 14]

    out = df.copy()
    out[date_col] = pd.to_datetime(out[date_col])
    out = out.sort_values(date_col).reset_index(drop=True)

    feature_cols: list[str] = []

    for lag in lags:
        col = f"lag_{lag}"
        out[col] = out[target_col].shift(lag)
        feature_cols.append(col)

    shifted = out[target_col].shift(1)
    for window in rolling_windows:
        mean_col = f"rolling_mean_{window}"
        std_col = f"rolling_std_{window}"
        out[mean_col] = shifted.rolling(window=window).mean()
        out[std_col] = shifted.rolling(window=window).std().fillna(0.0)
        feature_cols.extend([mean_col, std_col])

    if include_calendar:
        out["day_of_week"] = out[date_col].dt.dayofweek
        out["day_of_month"] = out[date_col].dt.day
        out["month"] = out[date_col].dt.month
        out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
        # Cyclical encoding
        out["dow_sin"] = np.sin(2 * np.pi * out["day_of_week"] / 7.0)
        out["dow_cos"] = np.cos(2 * np.pi * out["day_of_week"] / 7.0)
        feature_cols.extend(["day_of_week", "day_of_month", "month", "is_weekend", "dow_sin", "dow_cos"])

    out = out.dropna(subset=feature_cols).reset_index(drop=True)
    return out, feature_cols
