"""Facebook Prophet model for time series forecasting."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from prism.core.logging import get_logger
from prism.core.models import Direction, MLPrediction
from prism.ml.base import BasePredictionModel

logger = get_logger("ml.prophet")


class ProphetModel(BasePredictionModel):
    name = "prophet"

    def __init__(
        self,
        changepoint_prior_scale: float = 0.05,
        seasonality_mode: str = "multiplicative",
        yearly_seasonality: bool = True,
        weekly_seasonality: bool = True,
    ):
        self.changepoint_prior_scale = changepoint_prior_scale
        self.seasonality_mode = seasonality_mode
        self.yearly_seasonality = yearly_seasonality
        self.weekly_seasonality = weekly_seasonality
        self.model = None
        self.is_trained = False

    def train(self, df: pd.DataFrame, target_col: str = "close") -> dict:
        """Train Prophet on price data."""
        from prophet import Prophet

        logger.info("Training Prophet model...")

        # Prophet requires (ds, y) format
        prophet_df = self._prepare_prophet_df(df, target_col)

        if len(prophet_df) < 30:
            logger.warning("Insufficient data for Prophet")
            return {"error": "insufficient_data"}

        # Split for evaluation
        split = int(len(prophet_df) * 0.8)
        train_df = prophet_df[:split]
        test_df = prophet_df[split:]

        self.model = Prophet(
            changepoint_prior_scale=self.changepoint_prior_scale,
            seasonality_mode=self.seasonality_mode,
            yearly_seasonality=self.yearly_seasonality,
            weekly_seasonality=self.weekly_seasonality,
            daily_seasonality=False,
        )
        self.model.fit(train_df)
        self.is_trained = True

        # Evaluate
        if len(test_df) > 0:
            forecast = self.model.predict(test_df[["ds"]])
            y_true = test_df["y"].values
            y_pred = forecast["yhat"].values
            mae = float(np.mean(np.abs(y_true - y_pred)))
            metrics = {"mae": mae, "train_size": len(train_df), "test_size": len(test_df)}
        else:
            metrics = {"train_size": len(train_df)}

        logger.info(f"Prophet training complete: {metrics}")
        return metrics

    def predict(self, df: pd.DataFrame, horizon_days: int = 30) -> MLPrediction:
        """Generate prediction using trained Prophet."""
        from prophet import Prophet

        if not self.is_trained:
            self.train(df)

        if self.model is None:
            return MLPrediction(
                model_name=self.name,
                direction=Direction.NEUTRAL,
                confidence=0.0,
                horizon_days=horizon_days,
            )

        # Create future dataframe
        future = self.model.make_future_dataframe(periods=horizon_days)
        forecast = self.model.predict(future)

        # Get prediction at horizon
        last_forecast = forecast.iloc[-1]
        predicted_price = float(last_forecast["yhat"])
        current_price = float(df["close"].iloc[-1])
        change_pct = ((predicted_price - current_price) / current_price) * 100

        # Confidence from prediction interval width
        upper = float(last_forecast["yhat_upper"])
        lower = float(last_forecast["yhat_lower"])
        interval_width = (upper - lower) / current_price
        confidence = max(0.1, 1.0 - interval_width)  # Narrower interval = higher confidence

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

    def _prepare_prophet_df(self, df: pd.DataFrame, target_col: str) -> pd.DataFrame:
        """Convert to Prophet's expected format (ds, y)."""
        if isinstance(df.index, pd.DatetimeIndex):
            prophet_df = pd.DataFrame({
                "ds": df.index.tz_localize(None) if df.index.tz else df.index,
                "y": df[target_col].values,
            })
        else:
            prophet_df = pd.DataFrame({
                "ds": pd.to_datetime(df.index),
                "y": df[target_col].values,
            })
        return prophet_df.reset_index(drop=True)

    def save(self, path: Path) -> None:
        import pickle
        path.mkdir(parents=True, exist_ok=True)
        if self.model:
            with open(path / "prophet_model.pkl", "wb") as f:
                pickle.dump(self.model, f)
        meta = {"is_trained": self.is_trained}
        (path / "meta.json").write_text(json.dumps(meta))

    def load(self, path: Path) -> None:
        import pickle
        model_path = path / "prophet_model.pkl"
        if model_path.exists():
            with open(model_path, "rb") as f:
                self.model = pickle.load(f)
            self.is_trained = True
