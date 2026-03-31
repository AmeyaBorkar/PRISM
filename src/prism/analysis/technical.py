"""Technical indicator computation using the `ta` library."""

from __future__ import annotations

import pandas as pd
import ta

from prism.core.logging import get_logger
from prism.core.models import PriceData, TechnicalIndicators

logger = get_logger("analysis.technical")


def compute_technical_indicators(price_data: PriceData) -> TechnicalIndicators:
    """Compute all technical indicators from price data."""
    df = price_data.to_dataframe()

    if len(df) < 20:
        logger.warning("Insufficient data for technical analysis (< 20 days)")
        return TechnicalIndicators(ticker=price_data.ticker)

    indicators = TechnicalIndicators(ticker=price_data.ticker)

    try:
        # Simple Moving Averages
        indicators.sma_20 = _safe_last(ta.trend.sma_indicator(df["close"], window=20))
        indicators.sma_50 = _safe_last(ta.trend.sma_indicator(df["close"], window=50))
        if len(df) >= 200:
            indicators.sma_200 = _safe_last(ta.trend.sma_indicator(df["close"], window=200))

        # RSI
        indicators.rsi_14 = _safe_last(ta.momentum.rsi(df["close"], window=14))

        # MACD
        macd = ta.trend.MACD(df["close"])
        indicators.macd = _safe_last(macd.macd())
        indicators.macd_signal = _safe_last(macd.macd_signal())

        # Bollinger Bands
        bb = ta.volatility.BollingerBands(df["close"], window=20, window_dev=2)
        indicators.bb_upper = _safe_last(bb.bollinger_hband())
        indicators.bb_lower = _safe_last(bb.bollinger_lband())

        # Volatility (20-day)
        returns = df["close"].pct_change()
        indicators.volatility_20 = float(returns.tail(20).std() * (252 ** 0.5))  # Annualized

        # ATR
        indicators.atr_14 = _safe_last(ta.volatility.average_true_range(
            df["high"], df["low"], df["close"], window=14
        ))

    except Exception as e:
        logger.warning(f"Error computing some indicators: {e}")

    return indicators


def compute_features_dataframe(price_data: PriceData) -> pd.DataFrame:
    """Compute a full feature DataFrame for ML models."""
    df = price_data.to_dataframe()

    # Returns
    df["returns"] = df["close"].pct_change()
    df["log_returns"] = df["close"].apply(lambda x: x if x > 0 else 0.0001).apply(
        lambda x: __import__("math").log(x)
    ).diff()

    # Moving averages
    df["sma_20"] = ta.trend.sma_indicator(df["close"], window=20)
    df["sma_50"] = ta.trend.sma_indicator(df["close"], window=50)
    if len(df) >= 200:
        df["sma_200"] = ta.trend.sma_indicator(df["close"], window=200)

    # RSI
    df["rsi_14"] = ta.momentum.rsi(df["close"], window=14)

    # MACD
    macd = ta.trend.MACD(df["close"])
    df["macd"] = macd.macd()
    df["macd_signal"] = macd.macd_signal()

    # Bollinger Bands
    bb = ta.volatility.BollingerBands(df["close"], window=20, window_dev=2)
    df["bb_upper"] = bb.bollinger_hband()
    df["bb_lower"] = bb.bollinger_lband()

    # Volatility
    df["volatility_20"] = df["returns"].rolling(window=20).std() * (252 ** 0.5)

    # Calendar features
    df["day_of_week"] = df.index.dayofweek
    df["month"] = df.index.month

    # Drop NaN rows from indicator warmup
    df = df.dropna()

    return df


def _safe_last(series: pd.Series) -> float | None:
    """Get the last non-NaN value from a series."""
    if series is None or series.empty:
        return None
    last = series.dropna()
    if last.empty:
        return None
    return round(float(last.iloc[-1]), 4)
