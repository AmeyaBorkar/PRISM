"""Financial data from yfinance fundamentals (+ optional Alpha Vantage)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import yfinance as yf

from prism.core.config import AppConfig
from prism.core.logging import get_logger
from prism.core.models import HistoricalEvent
from prism.data.base import DataSource

logger = get_logger("data.financial_data")


class FinancialDataSource(DataSource):
    name = "financial_data"
    priority = 3

    def __init__(self, config: AppConfig):
        super().__init__(config)

    async def fetch(self, ticker: str, **kwargs: Any) -> list[HistoricalEvent]:
        """Fetch financial events (earnings, dividends, splits) from yfinance."""
        logger.info(f"Fetching financial data for {ticker}")

        events: list[HistoricalEvent] = []

        try:
            stock = yf.Ticker(ticker)

            # Earnings dates and surprises
            try:
                earnings = stock.earnings_dates
                if earnings is not None and not earnings.empty:
                    for date_idx, row in earnings.iterrows():
                        surprise = row.get("Surprise(%)")
                        if surprise is not None and not (isinstance(surprise, float) and surprise != surprise):  # NaN check
                            impact = "positive" if surprise > 0 else "negative"
                            events.append(HistoricalEvent(
                                date=date_idx.to_pydatetime() if hasattr(date_idx, 'to_pydatetime') else datetime.now(timezone.utc),
                                event_type="earnings",
                                description=f"Earnings {'beat' if surprise > 0 else 'missed'} by {abs(surprise):.1f}%",
                                price_impact_pct=float(surprise) if isinstance(surprise, (int, float)) else None,
                            ))
            except Exception as e:
                logger.debug(f"Could not fetch earnings for {ticker}: {e}")

            # Stock splits
            try:
                splits = stock.splits
                if splits is not None and not splits.empty:
                    for date_idx, ratio in splits.items():
                        events.append(HistoricalEvent(
                            date=date_idx.to_pydatetime() if hasattr(date_idx, 'to_pydatetime') else datetime.now(timezone.utc),
                            event_type="split",
                            description=f"Stock split {ratio}:1",
                        ))
            except Exception as e:
                logger.debug(f"Could not fetch splits for {ticker}: {e}")

            # Major actions (dividends)
            try:
                dividends = stock.dividends
                if dividends is not None and not dividends.empty:
                    # Only include recent dividends (last 10)
                    for date_idx, amount in dividends.tail(10).items():
                        events.append(HistoricalEvent(
                            date=date_idx.to_pydatetime() if hasattr(date_idx, 'to_pydatetime') else datetime.now(timezone.utc),
                            event_type="dividend",
                            description=f"Dividend payment: ${amount:.2f}",
                        ))
            except Exception as e:
                logger.debug(f"Could not fetch dividends for {ticker}: {e}")

        except Exception as e:
            logger.warning(f"Financial data fetch failed for {ticker}: {e}")

        events.sort(key=lambda e: e.date, reverse=True)
        logger.info(f"Found {len(events)} financial events for {ticker}")
        return events


class AlphaVantageSource(DataSource):
    """Alpha Vantage data source — requires API key."""

    name = "financial_data"
    priority = 3
    requires_api_key = True
    required_key_name = "alpha_vantage_key"

    def __init__(self, config: AppConfig):
        super().__init__(config)

    async def fetch(self, ticker: str, **kwargs: Any) -> list[HistoricalEvent]:
        """Placeholder — delegates to yfinance for now, extend with AV API later."""
        source = FinancialDataSource(self.config)
        return await source.fetch(ticker, **kwargs)
