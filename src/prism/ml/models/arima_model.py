"""ARIMA/SARIMAX statistical model for time series prediction."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from prism.core.logging import get_logger
from prism.core.models import Direction, MLPrediction
from prism.ml.base import BasePredictionModel

logger = get_logger("ml.arima")


class ARIMAModel(BasePredictionModel):
    name = "arima"

    def __init__(
        self,
        order: tuple[int, int, int] = (5, 1, 0),
        seasonal_order: tuple[int, int, int, int] = (1, 1, 0, 5),
    ):
        self.order = order
        self.seasonal_order = seasonal_order
        self.model_fit = None
        self.is_trained = False

    def train(self, df: pd.DataFrame, target_col: str = "close") -> dict:
        """Train ARIMA on price data."""
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        logger.info("Training ARIMA model...")

        series = df[target_col].dropna()

        if len(series) < 60:
            logger.warning("Insufficient data for ARIMA")
            return {"error": "insufficient_data"}

        # Use last portion for training speed
        train_data = series.tail(min(500, len(series)))

        try:
            model = SARIMAX(
                train_data,
                order=self.order,
                seasonal_order=self.seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            self.model_fit = model.fit(disp=False, maxiter=200)
            self.is_trained = True

            metrics = {
                "aic": float(self.model_fit.aic),
                "bic": float(self.model_fit.bic),
                "train_size": len(train_data),
            }

            logger.info(f"ARIMA training complete: {metrics}")
            return metrics

        except Exception as e:
            logger.warning(f"ARIMA training failed, trying simpler model: {e}")
            # Fall back to simpler order
            try:
                model = SARIMAX(
                    train_data,
                    order=(1, 1, 0),
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                )
                self.model_fit = model.fit(disp=False, maxiter=100)
                self.is_trained = True
                return {"aic": float(self.model_fit.aic), "fallback": True}
            except Exception as e2:
                logger.error(f"ARIMA fallback also failed: {e2}")
                return {"error": str(e2)}

    def predict(self, df: pd.DataFrame, horizon_days: int = 30) -> MLPrediction:
        """Generate prediction using trained ARIMA."""
        if not self.is_trained:
            self.train(df)

        if self.model_fit is None:
            return MLPrediction(
                model_name=self.name,
                direction=Direction.NEUTRAL,
                confidence=0.0,
                horizon_days=horizon_days,
            )

        try:
            forecast = self.model_fit.forecast(steps=horizon_days)
            predicted_price = float(forecast.iloc[-1])
            current_price = float(df["close"].iloc[-1])
            change_pct = ((predicted_price - current_price) / current_price) * 100

            # Confidence from forecast standard error
            forecast_ci = self.model_fit.get_forecast(steps=horizon_days)
            conf_int = forecast_ci.conf_int(alpha=0.05)
            last_lower = float(conf_int.iloc[-1, 0])
            last_upper = float(conf_int.iloc[-1, 1])
            interval_width = (last_upper - last_lower) / current_price
            confidence = max(0.1, 1.0 - interval_width)

            if change_pct > 1.0:
                direction = Direction.BULLISH
            elif change_pct < -1.0:
                direction = Direction.BEARISH
            else:
                direction = Direction.NEUTRAL

            return MLPrediction(
                model_name=self.name,
                direction=direction,
                confidence=round(min(confidence, 1.0), 3),
                predicted_price=round(predicted_price, 2),
                predicted_change_pct=round(change_pct, 2),
                horizon_days=horizon_days,
            )

        except Exception as e:
            logger.warning(f"ARIMA prediction failed: {e}")
            return MLPrediction(
                model_name=self.name,
                direction=Direction.NEUTRAL,
                confidence=0.0,
                horizon_days=horizon_days,
            )

    def save(self, path: Path) -> None:
        import pickle
        path.mkdir(parents=True, exist_ok=True)
        if self.model_fit:
            with open(path / "arima_model.pkl", "wb") as f:
                pickle.dump(self.model_fit, f)
        meta = {"order": list(self.order), "seasonal_order": list(self.seasonal_order),
                "is_trained": self.is_trained}
        (path / "meta.json").write_text(json.dumps(meta))

    def load(self, path: Path) -> None:
        import pickle
        model_path = path / "arima_model.pkl"
        if model_path.exists():
            with open(model_path, "rb") as f:
                self.model_fit = pickle.load(f)
            self.is_trained = True
