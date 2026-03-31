"""Free news sources — RSS feeds and yfinance news."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import feedparser
import httpx
import yfinance as yf

from prism.core.config import AppConfig
from prism.core.logging import get_logger
from prism.core.models import NewsItem
from prism.data.base import DataSource

logger = get_logger("data.news_free")

# Public RSS feeds for financial news
RSS_FEEDS = [
    "https://feeds.finance.yahoo.com/rss/2.0/headline?s={ticker}&region=US&lang=en-US",
]


class FreeNewsSource(DataSource):
    name = "news_free"
    priority = 2

    def __init__(self, config: AppConfig):
        super().__init__(config)

    async def fetch(self, ticker: str, **kwargs: Any) -> list[NewsItem]:
        """Fetch news from free sources."""
        lookback_days = kwargs.get("lookback_days", self.config.data.news_lookback_days)
        max_articles = kwargs.get("max_articles", self.config.data.max_news_articles)
        cutoff = datetime.now(timezone.utc) - timedelta(days=lookback_days)

        logger.info(f"Fetching free news for {ticker} (last {lookback_days} days)")

        articles: list[NewsItem] = []

        # Source 1: yfinance news
        yf_articles = await self._fetch_yfinance_news(ticker, cutoff)
        articles.extend(yf_articles)

        # Source 2: RSS feeds
        rss_articles = await self._fetch_rss(ticker, cutoff)
        articles.extend(rss_articles)

        # Deduplicate by title similarity
        articles = self._deduplicate(articles)

        # Sort by date (newest first) and limit
        articles.sort(key=lambda a: a.published_at, reverse=True)
        return articles[:max_articles]

    async def _fetch_yfinance_news(self, ticker: str, cutoff: datetime) -> list[NewsItem]:
        """Get news from yfinance."""
        try:
            stock = yf.Ticker(ticker)
            news = stock.news or []
            items = []
            for article in news:
                content = article.get("content", {})
                pub_date_str = content.get("pubDate")
                if pub_date_str:
                    try:
                        pub_date = datetime.fromisoformat(pub_date_str.replace("Z", "+00:00"))
                    except (ValueError, TypeError):
                        pub_date = datetime.now(timezone.utc)
                else:
                    pub_date = datetime.now(timezone.utc)

                if pub_date < cutoff:
                    continue

                title = content.get("title", "")
                if not title:
                    continue

                # Extract URL from canonical URL or link
                url = ""
                canonical = content.get("canonicalUrl")
                if canonical:
                    url = canonical.get("url", "")

                items.append(NewsItem(
                    title=title,
                    source=content.get("provider", {}).get("displayName", "Yahoo Finance"),
                    published_at=pub_date,
                    url=url,
                    summary=content.get("summary"),
                ))
            logger.debug(f"yfinance returned {len(items)} articles for {ticker}")
            return items
        except Exception as e:
            logger.warning(f"yfinance news fetch failed: {e}")
            return []

    async def _fetch_rss(self, ticker: str, cutoff: datetime) -> list[NewsItem]:
        """Fetch from RSS feeds."""
        items: list[NewsItem] = []
        for feed_url_template in RSS_FEEDS:
            try:
                feed_url = feed_url_template.format(ticker=ticker)
                async with httpx.AsyncClient(timeout=10) as client:
                    resp = await client.get(feed_url)
                    resp.raise_for_status()

                feed = feedparser.parse(resp.text)
                for entry in feed.entries:
                    pub_date = self._parse_feed_date(entry)
                    if pub_date and pub_date < cutoff:
                        continue
                    if not pub_date:
                        pub_date = datetime.now(timezone.utc)

                    items.append(NewsItem(
                        title=entry.get("title", ""),
                        source="RSS",
                        published_at=pub_date,
                        url=entry.get("link", ""),
                        summary=entry.get("summary"),
                    ))
            except Exception as e:
                logger.debug(f"RSS feed failed: {e}")
        return items

    @staticmethod
    def _parse_feed_date(entry: Any) -> datetime | None:
        """Parse date from an RSS feed entry."""
        if hasattr(entry, "published_parsed") and entry.published_parsed:
            from time import mktime
            return datetime.fromtimestamp(mktime(entry.published_parsed), tz=timezone.utc)
        return None

    @staticmethod
    def _deduplicate(articles: list[NewsItem]) -> list[NewsItem]:
        """Remove duplicates based on title similarity."""
        seen_titles: set[str] = set()
        unique: list[NewsItem] = []
        for article in articles:
            # Normalize title for comparison
            normalized = article.title.lower().strip()
            if normalized not in seen_titles:
                seen_titles.add(normalized)
                unique.append(article)
        return unique
