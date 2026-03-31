"""XGBoost gradient boosting model for stock prediction."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from prism.core.logging import get_logger
from prism.core.models import Direction, MLPrediction
from prism.ml.base import BasePredictionModel
from prism.ml.preprocessing import FeatureEngineer

logger = get_logger("ml.xgboost")


class XGBoostModel(BasePredictionModel):
    name = "xgboost"

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        features: list[str] | None = None,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.target_features = features
        self.model: xgb.XGBRegressor | None = None
        self.preprocessor = FeatureEngineer(scale_method="standard")
        self.is_trained = False
        self._feature_cols: list[str] = []

    def train(self, df: pd.DataFrame, target_col: str = "close") -> dict:
        """Train XGBoost on price data."""
        logger.info("Training XGBoost model...")

        featured_df = self.preprocessor.create_features(df)

        # Select features
        if self.target_features:
            available = [f for f in self.target_features if f in featured_df.columns and f != target_col]
        else:
            available = [c for c in featured_df.select_dtypes(include=[np.number]).columns
                        if c != target_col]

        self._feature_cols = available

        # Create target: next-day return
        featured_df["target"] = featured_df[target_col].shift(-1)
        featured_df = featured_df.dropna()

        X = featured_df[available].values
        y = featured_df["target"].values

        # Time-series split
        split = int(len(X) * 0.8)
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]

        self.model = xgb.XGBRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            objective="reg:squarederror",
            n_jobs=-1,
            random_state=42,
        )

        self.model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            verbose=False,
        )

        self.is_trained = True

        # Metrics
        from sklearn.metrics import mean_absolute_error, mean_squared_error

        y_pred = self.model.predict(X_test)
        metrics = {
            "mae": float(mean_absolute_error(y_test, y_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
            "n_features": len(available),
        }

        logger.info(f"XGBoost training complete: {metrics}")
        return metrics

    def predict(self, df: pd.DataFrame, horizon_days: int = 30) -> MLPrediction:
        """Generate prediction using trained XGBoost."""
        if not self.is_trained:
            self.train(df)

        featured_df = self.preprocessor.create_features(df)

        if not self._feature_cols:
            self._feature_cols = [c for c in featured_df.select_dtypes(include=[np.number]).columns
                                  if c != "close"]

        available = [f for f in self._feature_cols if f in featured_df.columns]
        if not available:
            return MLPrediction(
                model_name=self.name,
                direction=Direction.NEUTRAL,
                confidence=0.0,
                horizon_days=horizon_days,
            )

        last_row = featured_df[available].iloc[-1:].values
        predicted_price = float(self.model.predict(last_row)[0])
        current_price = float(df["close"].iloc[-1])
        change_pct = ((predicted_price - current_price) / current_price) * 100

        if change_pct > 1.0:
            direction = Direction.BULLISH
        elif change_pct < -1.0:
            direction = Direction.BEARISH
        else:
            direction = Direction.NEUTRAL

        confidence = min(abs(change_pct) / 10, 1.0)

        # Feature importance boosts confidence
        if self.model is not None:
            importances = self.model.feature_importances_
            top_importance = float(max(importances)) if len(importances) > 0 else 0
            confidence = confidence * (0.7 + 0.3 * top_importance)

        return MLPrediction(
            model_name=self.name,
            direction=direction,
            confidence=round(min(confidence, 1.0), 3),
            predicted_price=round(predicted_price, 2),
            predicted_change_pct=round(change_pct, 2),
            horizon_days=horizon_days,
        )

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        if self.model:
            self.model.save_model(str(path / "xgboost_model.json"))
        meta = {"feature_cols": self._feature_cols, "is_trained": self.is_trained}
        (path / "meta.json").write_text(json.dumps(meta))

    def load(self, path: Path) -> None:
        model_path = path / "xgboost_model.json"
        if model_path.exists():
            self.model = xgb.XGBRegressor()
            self.model.load_model(str(model_path))
            meta_path = path / "meta.json"
            if meta_path.exists():
                meta = json.loads(meta_path.read_text())
                self._feature_cols = meta.get("feature_cols", [])
                self.is_trained = meta.get("is_trained", True)
