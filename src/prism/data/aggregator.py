"""Parallel data collection with graceful degradation."""

from __future__ import annotations

import asyncio
from typing import Any

from prism.core.config import AppConfig
from prism.core.exceptions import DataSourceError, DataSourceUnavailableError
from prism.core.logging import get_logger
from prism.core.models import (
    CollectedData,
    CompanyInfo,
    HistoricalEvent,
    NewsItem,
    PriceData,
    StageError,
)
from prism.data.cache.manager import CacheManager
from prism.data.registry import DataSourceRegistry

logger = get_logger("data.aggregator")


class DataAggregator:
    """Collects data from all sources in parallel, tolerating failures."""

    def __init__(self, config: AppConfig):
        self.config = config
        self.registry = DataSourceRegistry(config)
        self.cache = CacheManager(config.cache)

    async def collect_all(self, ticker: str, **kwargs: Any) -> CollectedData:
        """Fetch data from all enabled sources in parallel."""
        collected = CollectedData()

        # Define fetch tasks
        tasks: dict[str, asyncio.Task] = {}

        source_map = self.registry.list_sources()
        for source_name, available in source_map.items():
            if not available:
                continue
            source = self.registry.get_source(source_name)
            if source:
                tasks[source_name] = asyncio.create_task(
                    self._fetch_with_cache(source_name, source, ticker, **kwargs)
                )

        # Await all tasks, collect results
        for source_name, task in tasks.items():
            try:
                result = await task
                self._assign_result(collected, source_name, result)
                logger.info(f"Source {source_name}: OK")
            except DataSourceError as e:
                collected.errors.append(StageError(
                    stage="collect",
                    source=source_name,
                    error_type=type(e).__name__,
                    message=str(e),
                    is_retryable=e.is_retryable,
                ))
                logger.warning(f"Source {source_name}: FAILED — {e}")
            except Exception as e:
                collected.errors.append(StageError(
                    stage="collect",
                    source=source_name,
                    error_type=type(e).__name__,
                    message=str(e),
                ))
                logger.warning(f"Source {source_name}: FAILED — {e}")

        return collected

    async def _fetch_with_cache(
        self, source_name: str, source: Any, ticker: str, **kwargs: Any
    ) -> Any:
        """Check cache first, then fetch with timeout."""
        # Check cache
        cached = self.cache.get(source_name, ticker)
        if cached is not None:
            logger.debug(f"Cache hit for {source_name}:{ticker}")
            return self._deserialize(source_name, cached)

        # Fetch with timeout
        try:
            result = await asyncio.wait_for(
                source.fetch(ticker, **kwargs),
                timeout=30.0,
            )
            # Cache the result
            self.cache.set(source_name, ticker, self._serialize(result))
            return result
        except asyncio.TimeoutError:
            raise DataSourceUnavailableError(
                f"Timeout fetching from {source_name}",
                source_name=source_name,
            )

    def _assign_result(self, collected: CollectedData, source_name: str, result: Any) -> None:
        """Assign fetch results to the appropriate CollectedData field."""
        if source_name == "price_history" and isinstance(result, PriceData):
            collected.price_data = result
        elif source_name == "company_profile" and isinstance(result, CompanyInfo):
            collected.company = result
        elif source_name in ("news_free", "news_premium") and isinstance(result, list):
            collected.news.extend(result)
        elif source_name == "financial_data" and isinstance(result, list):
            collected.historical_events.extend(result)

    def _serialize(self, result: Any) -> Any:
        """Convert result to JSON-serializable format."""
        if hasattr(result, "model_dump"):
            return result.model_dump(mode="json")
        if isinstance(result, list) and result and hasattr(result[0], "model_dump"):
            return [item.model_dump(mode="json") for item in result]
        return result

    def _deserialize(self, source_name: str, data: Any) -> Any:
        """Convert cached data back to domain models."""
        if source_name == "price_history" and isinstance(data, dict):
            return PriceData(**data)
        elif source_name == "company_profile" and isinstance(data, dict):
            return CompanyInfo(**data)
        elif source_name in ("news_free", "news_premium") and isinstance(data, list):
            return [NewsItem(**item) for item in data]
        elif source_name == "financial_data" and isinstance(data, list):
            return [HistoricalEvent(**item) for item in data]
        return data
