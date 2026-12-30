"""Forecasting-based and unsupervised anomaly detection models."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestRegressor


class ForecastAnomalyDetector:
    """Random Forest forecaster with residual-based prediction intervals
    and optional Isolation Forest secondary scoring.
    """

    def __init__(
        self,
        n_estimators: int = 300,
        max_depth: int | None = None,
        random_state: int = 42,
        interval_z: float = 2.5,
        isolation_forest_contamination: float = 0.04,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self.interval_z = interval_z
        self.isolation_forest_contamination = isolation_forest_contamination

        self.forecaster = RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            random_state=self.random_state,
            n_jobs=-1,
        )
        self.iso_forest = IsolationForest(
            contamination=self.isolation_forest_contamination,
            random_state=self.random_state,
        )
        self.residual_std_: float = 1.0
        self.feature_cols_: list[str] = []

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ForecastAnomalyDetector":
        self.feature_cols_ = list(X.columns)
        self.forecaster.fit(X, y)
        preds = self.forecaster.predict(X)
        residuals = y.to_numpy() - preds
        # Use robust MAD-scaled std estimate so training anomalies do not inflate the threshold
        mad = np.median(np.abs(residuals - np.median(residuals)))
        robust_std = 1.4826 * mad if mad > 0 else float(np.std(residuals))
        self.residual_std_ = max(robust_std, 1e-6)

        self.iso_forest.fit(residuals.reshape(-1, 1))
        return self

    def predict(self, X: pd.DataFrame, y_actual: pd.Series | None = None) -> pd.DataFrame:
        forecast = self.forecaster.predict(X[self.feature_cols_])
        half_width = self.interval_z * self.residual_std_
        lower = forecast - half_width
        upper = forecast + half_width

        result = pd.DataFrame(
            {
                "forecast": forecast,
                "lower_bound": lower,
                "upper_bound": upper,
            },
            index=X.index,
        )

        if y_actual is not None:
            actual = y_actual.to_numpy()
            residuals = actual - forecast
            result["actual"] = actual
            result["residual"] = residuals
            result["residual_z"] = residuals / self.residual_std_
            result["is_anomaly_pred"] = (
                (actual < lower) | (actual > upper)
            ).astype(int)
            iso_preds = self.iso_forest.predict(residuals.reshape(-1, 1))
            result["is_anomaly_iso"] = (iso_preds == -1).astype(int)

        return result
