"""LSTM deep learning model for time series prediction."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from prism.core.logging import get_logger
from prism.core.models import Direction, MLPrediction
from prism.ml.base import BasePredictionModel
from prism.ml.preprocessing import FeatureEngineer

logger = get_logger("ml.lstm")


class LSTMModel(BasePredictionModel):
    name = "lstm"

    def __init__(
        self,
        lookback_window: int = 60,
        epochs: int = 50,
        batch_size: int = 32,
        units: list[int] | None = None,
        dropout: float = 0.2,
        learning_rate: float = 0.001,
    ):
        self.lookback_window = lookback_window
        self.epochs = epochs
        self.batch_size = batch_size
        self.units = units or [64, 32]
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.model = None
        self.preprocessor = FeatureEngineer(scale_method="minmax")
        self.is_trained = False

    def _build_model(self, input_shape: tuple) -> None:
        """Build the Keras LSTM model."""
        from tensorflow import keras

        model = keras.Sequential()

        # First LSTM layer
        model.add(keras.layers.LSTM(
            self.units[0],
            return_sequences=len(self.units) > 1,
            input_shape=input_shape,
        ))
        model.add(keras.layers.Dropout(self.dropout))

        # Additional LSTM layers
        for i, unit_count in enumerate(self.units[1:], 1):
            return_seq = i < len(self.units) - 1
            model.add(keras.layers.LSTM(unit_count, return_sequences=return_seq))
            model.add(keras.layers.Dropout(self.dropout))

        # Output
        model.add(keras.layers.Dense(1))

        optimizer = keras.optimizers.Adam(learning_rate=self.learning_rate)
        model.compile(optimizer=optimizer, loss="mse", metrics=["mae"])
        self.model = model

    def train(self, df: pd.DataFrame, target_col: str = "close") -> dict:
        """Train LSTM on price data."""
        from tensorflow import keras

        logger.info("Training LSTM model...")

        # Create features
        featured_df = self.preprocessor.create_features(df)

        # Prepare data
        feature_cols = [c for c in featured_df.select_dtypes(include=[np.number]).columns
                        if c != target_col]

        X_train, X_test, y_train, y_test, _ = self.preprocessor.prepare_for_training(
            featured_df, feature_cols=feature_cols, target_col=target_col
        )

        # Create sequences
        X_train_seq, y_train_seq = self.preprocessor.create_sequences(
            X_train, y_train, lookback=self.lookback_window
        )
        X_test_seq, y_test_seq = self.preprocessor.create_sequences(
            X_test, y_test, lookback=self.lookback_window
        )

        if len(X_train_seq) == 0:
            logger.warning("Not enough data for LSTM training")
            return {"error": "insufficient_data"}

        # Build and train
        self._build_model(input_shape=(X_train_seq.shape[1], X_train_seq.shape[2]))

        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=10, restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=5
            ),
        ]

        history = self.model.fit(
            X_train_seq, y_train_seq,
            validation_data=(X_test_seq, y_test_seq) if len(X_test_seq) > 0 else None,
            epochs=self.epochs,
            batch_size=self.batch_size,
            callbacks=callbacks,
            verbose=0,
        )

        self.is_trained = True

        # Compute metrics
        metrics = {
            "final_loss": float(history.history["loss"][-1]),
            "epochs_trained": len(history.history["loss"]),
        }
        if "val_loss" in history.history:
            metrics["val_loss"] = float(history.history["val_loss"][-1])

        logger.info(f"LSTM training complete: {metrics}")
        return metrics

    def predict(self, df: pd.DataFrame, horizon_days: int = 30) -> MLPrediction:
        """Generate prediction using trained LSTM."""
        if not self.is_trained:
            # Train on the fly
            self.train(df)

        featured_df = self.preprocessor.create_features(df)
        feature_cols = self.preprocessor.feature_columns

        if not feature_cols:
            feature_cols = [c for c in featured_df.select_dtypes(include=[np.number]).columns
                            if c != "close"]

        X = featured_df[feature_cols].values
        X_scaled = self.preprocessor.scale_single(X)

        # Take last lookback_window as input
        if len(X_scaled) < self.lookback_window:
            return MLPrediction(
                model_name=self.name,
                direction=Direction.NEUTRAL,
                confidence=0.0,
                horizon_days=horizon_days,
            )

        last_sequence = X_scaled[-self.lookback_window:].reshape(
            1, self.lookback_window, len(feature_cols)
        )

        predicted_price = float(self.model.predict(last_sequence, verbose=0)[0][0])
        current_price = float(df["close"].iloc[-1])
        change_pct = ((predicted_price - current_price) / current_price) * 100

        # Direction and confidence
        if change_pct > 1.0:
            direction = Direction.BULLISH
        elif change_pct < -1.0:
            direction = Direction.BEARISH
        else:
            direction = Direction.NEUTRAL

        confidence = min(abs(change_pct) / 10, 1.0)  # Scale: 10% change = 100% confidence

        return MLPrediction(
            model_name=self.name,
            direction=direction,
            confidence=round(confidence, 3),
            predicted_price=round(predicted_price, 2),
            predicted_change_pct=round(change_pct, 2),
            horizon_days=horizon_days,
        )

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        if self.model:
            self.model.save(path / "lstm_model.keras")
        # Save preprocessor state
        meta = {
            "lookback_window": self.lookback_window,
            "feature_columns": self.preprocessor.feature_columns,
            "is_trained": self.is_trained,
        }
        (path / "meta.json").write_text(json.dumps(meta))

    def load(self, path: Path) -> None:
        from tensorflow import keras

        model_path = path / "lstm_model.keras"
        if model_path.exists():
            self.model = keras.models.load_model(model_path)
            meta_path = path / "meta.json"
            if meta_path.exists():
                meta = json.loads(meta_path.read_text())
                self.lookback_window = meta.get("lookback_window", self.lookback_window)
                self.preprocessor.feature_columns = meta.get("feature_columns", [])
                self.is_trained = meta.get("is_trained", True)
