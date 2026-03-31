"""Pattern matching — compares current market conditions with historical patterns."""

from __future__ import annotations

import numpy as np
import pandas as pd

from prism.core.logging import get_logger
from prism.core.models import HistoricalPattern, PriceData, TechnicalIndicators

logger = get_logger("analysis.pattern_matcher")


def find_similar_patterns(
    price_data: PriceData,
    current_indicators: TechnicalIndicators,
    lookback_window: int = 30,
    top_n: int = 5,
) -> list[HistoricalPattern]:
    """Find historical periods with similar price/indicator patterns.

    Compares the most recent `lookback_window` days of normalized returns
    against every historical window of the same size using cosine similarity.
    """
    df = price_data.to_dataframe()

    if len(df) < lookback_window * 3:
        logger.warning("Insufficient data for pattern matching")
        return []

    returns = df["close"].pct_change().dropna().values

    # Current pattern (most recent window)
    current = returns[-lookback_window:]
    current_norm = _normalize(current)

    if current_norm is None:
        return []

    # Slide through history and compute similarity
    patterns: list[HistoricalPattern] = []
    # Stop before overlapping with the current window
    for i in range(len(returns) - lookback_window * 2):
        historical = returns[i : i + lookback_window]
        hist_norm = _normalize(historical)
        if hist_norm is None:
            continue

        similarity = float(np.dot(current_norm, hist_norm))

        if similarity > 0.3:  # Minimum threshold
            # What happened after this historical pattern?
            future_start = i + lookback_window
            future_end = min(future_start + lookback_window, len(returns))
            future_returns = returns[future_start:future_end]
            cumulative_return = float(np.prod(1 + future_returns) - 1) * 100

            pattern_date = df.index[i + lookback_window]
            outcome = f"{cumulative_return:+.1f}% over next {future_end - future_start} days"

            patterns.append(HistoricalPattern(
                date=pattern_date.strftime("%Y-%m-%d"),
                description=_describe_pattern(historical, pattern_date),
                similarity_score=round(similarity, 3),
                outcome=outcome,
            ))

    # Sort by similarity and return top N
    patterns.sort(key=lambda p: p.similarity_score, reverse=True)
    result = patterns[:top_n]
    logger.info(f"Found {len(result)} similar patterns (from {len(patterns)} candidates)")
    return result


def _normalize(arr: np.ndarray) -> np.ndarray | None:
    """L2-normalize a vector. Returns None if zero-length."""
    norm = np.linalg.norm(arr)
    if norm == 0:
        return None
    return arr / norm


def _describe_pattern(returns: np.ndarray, end_date: pd.Timestamp) -> str:
    """Generate a human-readable description of a price pattern."""
    total_return = float(np.prod(1 + returns) - 1) * 100
    volatility = float(np.std(returns)) * 100
    positive_days = int(np.sum(returns > 0))
    total_days = len(returns)

    if total_return > 5:
        trend = "strong uptrend"
    elif total_return > 1:
        trend = "moderate uptrend"
    elif total_return > -1:
        trend = "sideways"
    elif total_return > -5:
        trend = "moderate downtrend"
    else:
        trend = "strong downtrend"

    return (
        f"{trend} ending {end_date.strftime('%Y-%m-%d')} "
        f"({total_return:+.1f}%, {positive_days}/{total_days} green days, "
        f"daily vol {volatility:.2f}%)"
    )
