"""Premium news via NewsAPI.org (requires API key)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

from prism.core.config import AppConfig
from prism.core.exceptions import DataSourceAuthError
from prism.core.logging import get_logger
from prism.core.models import NewsItem
from prism.data.base import DataSource

logger = get_logger("data.news_premium")

NEWSAPI_BASE = "https://newsapi.org/v2/everything"


class NewsAPISource(DataSource):
    name = "news_premium"
    priority = 3
    requires_api_key = True
    required_key_name = "newsapi_key"

    def __init__(self, config: AppConfig):
        super().__init__(config)
        self.api_key = config.api_keys.newsapi_key

    async def fetch(self, ticker: str, **kwargs: Any) -> list[NewsItem]:
        """Fetch news articles from NewsAPI."""
        if not self.api_key:
            raise DataSourceAuthError("NewsAPI key not configured", source_name=self.name)

        lookback = kwargs.get("lookback_days", self.config.data.news_lookback_days)
        company_name = kwargs.get("company_name", ticker)

        from_date = (datetime.now(timezone.utc) - timedelta(days=lookback)).strftime("%Y-%m-%d")
        query = f'"{company_name}" OR "{ticker}"'

        logger.info(f"Fetching NewsAPI articles for {ticker}")

        try:
            async with httpx.AsyncClient(timeout=15) as client:
                resp = await client.get(
                    NEWSAPI_BASE,
                    params={
                        "q": query,
                        "from": from_date,
                        "sortBy": "relevancy",
                        "language": "en",
                        "pageSize": self.config.data.max_news_articles,
                        "apiKey": self.api_key,
                    },
                )
                resp.raise_for_status()
                data = resp.json()

            if data.get("status") != "ok":
                logger.warning(f"NewsAPI error: {data.get('message', 'unknown')}")
                return []

            articles = []
            for item in data.get("articles", []):
                pub_str = item.get("publishedAt", "")
                try:
                    pub_date = datetime.fromisoformat(pub_str.replace("Z", "+00:00"))
                except (ValueError, TypeError):
                    pub_date = datetime.now(timezone.utc)

                articles.append(NewsItem(
                    title=item.get("title", ""),
                    source=item.get("source", {}).get("name", "NewsAPI"),
                    published_at=pub_date,
                    url=item.get("url", ""),
                    summary=item.get("description"),
                ))

            logger.info(f"NewsAPI returned {len(articles)} articles")
            return articles

        except httpx.HTTPStatusError as e:
            if e.response.status_code == 401:
                raise DataSourceAuthError("Invalid NewsAPI key", source_name=self.name)
            logger.warning(f"NewsAPI request failed: {e}")
            return []
        except Exception as e:
            logger.warning(f"NewsAPI fetch failed: {e}")
            return []
