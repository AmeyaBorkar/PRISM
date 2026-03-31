"""Stock price data via yfinance."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import yfinance as yf

from prism.core.config import AppConfig
from prism.core.exceptions import DataSourceUnavailableError
from prism.core.logging import get_logger
from prism.core.models import PriceData
from prism.data.base import DataSource

logger = get_logger("data.price_history")


class YFinancePriceSource(DataSource):
    name = "price_history"
    priority = 1  # Critical

    def __init__(self, config: AppConfig):
        super().__init__(config)

    async def fetch(self, ticker: str, **kwargs: Any) -> PriceData:
        """Fetch historical price data from yfinance."""
        lookback = kwargs.get("lookback_days", self.config.data.price_lookback_days)

        logger.info(f"Fetching price history for {ticker} ({lookback} days)")

        try:
            stock = yf.Ticker(ticker)
            end = datetime.now()
            start = end - timedelta(days=lookback)
            df = stock.history(start=start, end=end)

            if df.empty:
                raise DataSourceUnavailableError(
                    f"No price data returned for {ticker}",
                    source_name=self.name,
                )

            return PriceData(
                ticker=ticker,
                dates=[d.to_pydatetime() for d in df.index],
                open=df["Open"].tolist(),
                high=df["High"].tolist(),
                low=df["Low"].tolist(),
                close=df["Close"].tolist(),
                volume=[int(v) for v in df["Volume"].tolist()],
            )

        except Exception as e:
            if isinstance(e, DataSourceUnavailableError):
                raise
            raise DataSourceUnavailableError(
                f"Failed to fetch price data for {ticker}: {e}",
                source_name=self.name,
            )


def resolve_ticker(query: str) -> tuple[str, str]:
    """Resolve a company name or ticker to (ticker, company_name).

    Tries the query as a direct ticker first, then searches.
    """
    # Try as direct ticker
    try:
        stock = yf.Ticker(query.upper())
        info = stock.info
        if info.get("symbol"):
            return info["symbol"], info.get("longName", info.get("shortName", query))
    except Exception:
        pass

    # Search for company name
    try:
        results = yf.Search(query)
        if results.quotes:
            top = results.quotes[0]
            return top["symbol"], top.get("longname", top.get("shortname", query))
    except Exception:
        pass

    # Fall back to treating input as ticker
    return query.upper(), query
