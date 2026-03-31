"""Feature engineering and preprocessing for ML models."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from prism.core.logging import get_logger

logger = get_logger("ml.preprocessing")


class FeatureEngineer:
    """Creates features and prepares data for ML models."""

    def __init__(self, scale_method: str = "minmax"):
        self.scale_method = scale_method
        self.scaler: MinMaxScaler | StandardScaler | None = None
        self.feature_columns: list[str] = []

    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add technical features to a price dataframe.

        Expects columns: open, high, low, close, volume.
        Returns df with added feature columns, NaN rows dropped.
        """
        df = df.copy()

        # Returns
        df["returns"] = df["close"].pct_change()
        df["log_returns"] = np.log(df["close"] / df["close"].shift(1))

        # Moving averages
        for window in [5, 10, 20, 50]:
            df[f"sma_{window}"] = df["close"].rolling(window=window).mean()
            df[f"sma_ratio_{window}"] = df["close"] / df[f"sma_{window}"]

        # RSI
        delta = df["close"].diff()
        gain = delta.where(delta > 0, 0).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss.replace(0, np.inf)
        df["rsi_14"] = 100 - (100 / (1 + rs))

        # MACD
        ema12 = df["close"].ewm(span=12).mean()
        ema26 = df["close"].ewm(span=26).mean()
        df["macd"] = ema12 - ema26
        df["macd_signal"] = df["macd"].ewm(span=9).mean()

        # Bollinger Bands
        bb_sma = df["close"].rolling(window=20).mean()
        bb_std = df["close"].rolling(window=20).std()
        df["bb_upper"] = bb_sma + 2 * bb_std
        df["bb_lower"] = bb_sma - 2 * bb_std
        df["bb_position"] = (df["close"] - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"])

        # Volatility
        df["volatility_20"] = df["returns"].rolling(window=20).std() * np.sqrt(252)

        # Volume features
        df["volume_sma_20"] = df["volume"].rolling(window=20).mean()
        df["volume_ratio"] = df["volume"] / df["volume_sma_20"]

        # Calendar
        if isinstance(df.index, pd.DatetimeIndex):
            df["day_of_week"] = df.index.dayofweek
            df["month"] = df.index.month

        # Price changes (lagged)
        for lag in [1, 5, 10, 20]:
            df[f"return_{lag}d"] = df["close"].pct_change(lag)

        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.dropna()

        return df

    def prepare_for_training(
        self,
        df: pd.DataFrame,
        feature_cols: list[str] | None = None,
        target_col: str = "close",
        test_ratio: float = 0.2,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
        """Prepare train/test splits with scaling.

        Returns: (X_train, X_test, y_train, y_test, feature_names)
        """
        if feature_cols is None:
            # Use all numeric columns except target
            feature_cols = [
                c for c in df.select_dtypes(include=[np.number]).columns
                if c != target_col
            ]

        self.feature_columns = feature_cols

        X = df[feature_cols].values
        y = df[target_col].values

        # Time-series split (no shuffle!)
        split_idx = int(len(X) * (1 - test_ratio))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]

        # Scale features
        if self.scale_method == "minmax":
            self.scaler = MinMaxScaler()
        else:
            self.scaler = StandardScaler()

        X_train = self.scaler.fit_transform(X_train)
        X_test = self.scaler.transform(X_test)

        return X_train, X_test, y_train, y_test, feature_cols

    def create_sequences(
        self,
        X: np.ndarray,
        y: np.ndarray,
        lookback: int = 60,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Create sliding-window sequences for LSTM.

        Returns (X_seq, y_seq) where X_seq shape is (samples, lookback, features).
        """
        X_seq, y_seq = [], []
        for i in range(lookback, len(X)):
            X_seq.append(X[i - lookback : i])
            y_seq.append(y[i])
        return np.array(X_seq), np.array(y_seq)

    def scale_single(self, X: np.ndarray) -> np.ndarray:
        """Scale a single sample using the fitted scaler."""
        if self.scaler is None:
            return X
        return self.scaler.transform(X)
