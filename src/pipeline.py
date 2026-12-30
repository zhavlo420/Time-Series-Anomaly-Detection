"""End-to-end anomaly detection pipeline runner."""

from __future__ import annotations

import json
import os
import joblib
import yaml

from src.data_loader import load_and_clean_data
from src.evaluate import (
    compute_anomaly_metrics,
    compute_forecast_metrics,
    walk_forward_validate,
)
from src.features import build_features
from src.models import ForecastAnomalyDetector
from src.visualize import plot_anomaly_report


def run_pipeline(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg["data"]
    feat_cfg = cfg["features"]
    val_cfg = cfg["validation"]
    model_cfg = cfg["model"]
    out_cfg = cfg["outputs"]

    os.makedirs(out_cfg["artifacts_dir"], exist_ok=True)

    # 1. Load & clean chronological dataset
    df_raw = load_and_clean_data(
        path=data_cfg["path"],
        date_col=data_cfg["date_col"],
        target_col=data_cfg["target_col"],
        generate_if_missing=True,
        gen_kwargs={
            "periods": data_cfg["periods"],
            "start_date": data_cfg["start_date"],
            "freq": data_cfg["freq"],
            "random_seed": cfg["project"]["random_seed"],
            "missing_rate": data_cfg["missing_rate"],
            "anomaly_count": data_cfg["anomaly_count"],
        },
    )

    # 2. Engineer leak-free features
    df_feat, feature_cols = build_features(
        df_raw,
        date_col=data_cfg["date_col"],
        target_col=data_cfg["target_col"],
        lags=feat_cfg["lags"],
        rolling_windows=feat_cfg["rolling_windows"],
        include_calendar=feat_cfg["include_calendar"],
    )

    model_kwargs = {
        "n_estimators": model_cfg["n_estimators"],
        "max_depth": model_cfg["max_depth"],
        "random_state": model_cfg["random_state"],
        "interval_z": val_cfg["interval_z"],
        "isolation_forest_contamination": model_cfg["isolation_forest_contamination"],
    }

    # 3. Walk-forward cross-validation
    cv_results = walk_forward_validate(
        df_feat,
        feature_cols=feature_cols,
        target_col=data_cfg["target_col"],
        n_splits=val_cfg["walk_forward_splits"],
        model_kwargs=model_kwargs,
    )

    # 4. Final chronological train/test holdout
    test_size = val_cfg["test_size"]
    train_df = df_feat.iloc[:-test_size].copy()
    test_df = df_feat.iloc[-test_size:].copy()

    detector = ForecastAnomalyDetector(**model_kwargs)
    detector.fit(train_df[feature_cols], train_df[data_cfg["target_col"]])

    preds_df = detector.predict(test_df[feature_cols], test_df[data_cfg["target_col"]])
    preds_df.insert(0, data_cfg["date_col"], test_df[data_cfg["date_col"]].values)
    if "is_anomaly_true" in test_df.columns:
        preds_df["is_anomaly_true"] = test_df["is_anomaly_true"].values

    forecast_metrics = compute_forecast_metrics(
        preds_df["actual"].to_numpy(),
        preds_df["forecast"].to_numpy(),
        preds_df["lower_bound"].to_numpy(),
        preds_df["upper_bound"].to_numpy(),
    )

    anomaly_metrics = {}
    if "is_anomaly_true" in preds_df.columns:
        anomaly_metrics = compute_anomaly_metrics(
            preds_df["is_anomaly_true"].to_numpy(),
            preds_df["is_anomaly_pred"].to_numpy(),
        )

    # 5. Save artifacts
    joblib.dump({"model": detector, "feature_cols": feature_cols}, out_cfg["model_path"])
    preds_df.to_csv(out_cfg["predictions_path"], index=False)
    plot_anomaly_report(preds_df, out_cfg["plot_path"], date_col=data_cfg["date_col"])

    summary = {
        "project": cfg["project"]["name"],
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "feature_count": len(feature_cols),
        "test_forecast_metrics": forecast_metrics,
        "test_anomaly_metrics": anomaly_metrics,
        "walk_forward_cv": cv_results,
    }
    with open(out_cfg["metrics_path"], "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"=== {cfg['project']['name']} ===")
    print("Test Forecast Metrics:", json.dumps(forecast_metrics, indent=2))
    if anomaly_metrics:
        print("Test Anomaly Metrics:", json.dumps(anomaly_metrics, indent=2))
    print(f"Saved model to:       {out_cfg['model_path']}")
    print(f"Saved predictions to: {out_cfg['predictions_path']}")
    print(f"Saved plot to:        {out_cfg['plot_path']}")
    print(f"Saved metrics to:     {out_cfg['metrics_path']}")

    return summary


if __name__ == "__main__":
    run_pipeline()
