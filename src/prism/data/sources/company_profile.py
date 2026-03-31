"""Company profile data from yfinance + optional website scraping."""

from __future__ import annotations

from typing import Any

import httpx
import yfinance as yf

from prism.core.config import AppConfig
from prism.core.exceptions import DataSourceError
from prism.core.logging import get_logger
from prism.core.models import CompanyInfo
from prism.data.base import DataSource

logger = get_logger("data.company_profile")


class CompanyProfileSource(DataSource):
    name = "company_profile"
    priority = 2

    def __init__(self, config: AppConfig):
        super().__init__(config)

    async def fetch(self, ticker: str, **kwargs: Any) -> CompanyInfo:
        """Fetch company profile from yfinance and optionally scrape website."""
        logger.info(f"Fetching company profile for {ticker}")

        try:
            stock = yf.Ticker(ticker)
            info = stock.info

            company = CompanyInfo(
                ticker=ticker,
                name=info.get("longName", info.get("shortName", ticker)),
                sector=info.get("sector"),
                industry=info.get("industry"),
                description=info.get("longBusinessSummary"),
                website_url=info.get("website"),
                market_cap=info.get("marketCap"),
                employees=info.get("fullTimeEmployees"),
            )

            # Try to scrape website for additional context
            if company.website_url:
                company.website_summary = await self._scrape_website(company.website_url)

            return company

        except Exception as e:
            logger.warning(f"Could not fetch full profile for {ticker}: {e}")
            # Return minimal info rather than failing
            return CompanyInfo(ticker=ticker, name=ticker)

    async def _scrape_website(self, url: str) -> str | None:
        """Extract main content from a company website."""
        try:
            import trafilatura

            async with httpx.AsyncClient(timeout=15, follow_redirects=True) as client:
                resp = await client.get(url, headers={
                    "User-Agent": "Mozilla/5.0 (compatible; Prism/0.1)"
                })
                resp.raise_for_status()

            text = trafilatura.extract(resp.text, include_comments=False, include_tables=False)
            if text and len(text) > 100:
                # Truncate to reasonable length for prompt
                return text[:3000]
            return None

        except Exception as e:
            logger.debug(f"Website scraping failed for {url}: {e}")
            return None
