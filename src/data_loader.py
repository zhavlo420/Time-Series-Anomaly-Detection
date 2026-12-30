"""Data generation, loading, and chronological preprocessing."""

from __future__ import annotations

import os
import numpy as np
import pandas as pd


def generate_synthetic_timeseries(
    periods: int = 365,
    start_date: str = "2024-01-01",
    freq: str = "D",
    random_seed: int = 42,
    missing_rate: float = 0.02,
    anomaly_count: int = 14,
) -> pd.DataFrame:
    """Generate a synthetic daily time series with trend, seasonality, noise,
    missing values, and labeled point/spike anomalies.
    """
    rng = np.random.default_rng(random_seed)
    dates = pd.date_range(start_date, periods=periods, freq=freq)
    t = np.arange(periods)

    trend = np.linspace(50.0, 105.0, periods)
    seasonality_monthly = 8.0 * np.sin(t * 2 * np.pi / 30.0)
    seasonality_weekly = 3.0 * np.sin(t * 2 * np.pi / 7.0)
    noise = rng.normal(0.0, 2.5, periods)

    values = trend + seasonality_monthly + seasonality_weekly + noise
    is_anomaly = np.zeros(periods, dtype=int)

    # Inject labeled positive and negative spike anomalies across the series
    # (avoiding the very first 20 days so lag features are clean)
    candidate_indices = np.arange(20, periods - 1)
    anomaly_indices = rng.choice(candidate_indices, size=anomaly_count, replace=False)
    for idx in anomaly_indices:
        direction = rng.choice([-1, 1])
        magnitude = rng.uniform(14.0, 26.0)
        values[idx] += direction * magnitude
        is_anomaly[idx] = 1

    df = pd.DataFrame(
        {
            "date": dates,
            "value": np.round(values, 4),
            "is_anomaly_true": is_anomaly,
        }
    )

    # Introduce missing values to test preprocessing (never on labeled anomalies)
    non_anomaly_idx = np.where(is_anomaly == 0)[0]
    n_missing = int(len(non_anomaly_idx) * missing_rate)
    if n_missing > 0:
        missing_idx = rng.choice(non_anomaly_idx[2:], size=n_missing, replace=False)
        df.loc[missing_idx, "value"] = np.nan

    return df


def load_and_clean_data(
    path: str,
    date_col: str = "date",
    target_col: str = "value",
    generate_if_missing: bool = True,
    gen_kwargs: dict | None = None,
) -> pd.DataFrame:
    """Load chronological time series data, ensure stable timestamps, and impute missing values."""
    if not os.path.exists(path):
        if not generate_if_missing:
            raise FileNotFoundError(f"Dataset not found at {path}")
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        df = generate_synthetic_timeseries(**(gen_kwargs or {}))
        df.to_csv(path, index=False)
    else:
        df = pd.read_csv(path)

    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col).drop_duplicates(subset=[date_col]).reset_index(drop=True)

    # Time-aware linear interpolation followed by forward/backward fill for edges
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    df[target_col] = df[target_col].interpolate(method="linear").ffill().bfill()

    return df
