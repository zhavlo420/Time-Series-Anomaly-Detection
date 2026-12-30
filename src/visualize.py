"""Visualization utilities for forecasts, intervals, and detected anomalies."""

from __future__ import annotations

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_anomaly_report(
    predictions_df: pd.DataFrame,
    output_path: str,
    date_col: str = "date",
) -> None:
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    dates = pd.to_datetime(predictions_df[date_col])

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12, 7), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]}
    )

    ax1.plot(dates, predictions_df["actual"], label="Actual", color="#1f77b4", linewidth=1.6)
    ax1.plot(dates, predictions_df["forecast"], label="Forecast", color="#ff7f0e", linestyle="--", linewidth=1.4)
    ax1.fill_between(
        dates,
        predictions_df["lower_bound"],
        predictions_df["upper_bound"],
        color="#ff7f0e",
        alpha=0.18,
        label="Prediction Interval",
    )

    detected = predictions_df[predictions_df["is_anomaly_pred"] == 1]
    if not detected.empty:
        ax1.scatter(
            pd.to_datetime(detected[date_col]),
            detected["actual"],
            color="#d62728",
            s=65,
            zorder=5,
            label="Detected Anomaly",
        )

    ax1.set_title("Time Series Forecast, Prediction Intervals & Detected Anomalies", fontsize=13, fontweight="bold")
    ax1.set_ylabel("Value")
    ax1.legend(loc="upper left")
    ax1.grid(alpha=0.25)

    ax2.bar(dates, predictions_df["residual"], color="#4a6fa5", alpha=0.75, label="Residual (Actual - Forecast)")
    ax2.axhline(0, color="black", linewidth=0.8)
    if not detected.empty:
        ax2.scatter(
            pd.to_datetime(detected[date_col]),
            detected["residual"],
            color="#d62728",
            s=35,
            zorder=5,
            label="Flagged Residual",
        )
    ax2.set_ylabel("Residual")
    ax2.set_xlabel("Date")
    ax2.legend(loc="upper left")
    ax2.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
