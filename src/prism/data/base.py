"""Abstract base class for all data sources."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from prism.core.config import AppConfig


class DataSource(ABC):
    """Base class for pluggable data sources."""

    name: str = ""
    priority: int = 3  # 1=critical, 2=important, 3=nice-to-have
    requires_api_key: bool = False
    required_key_name: str | None = None

    def __init__(self, config: AppConfig):
        self.config = config

    @abstractmethod
    async def fetch(self, ticker: str, **kwargs: Any) -> Any:
        """Fetch data for the given ticker. Returns source-specific data."""
        ...

    def is_available(self) -> bool:
        """Check if this source can be used (API key present, etc.)."""
        if not self.requires_api_key:
            return True
        if self.required_key_name:
            key_val = getattr(self.config.api_keys, self.required_key_name, "")
            return bool(key_val)
        return True

    def __str__(self) -> str:
        return f"{self.name} (priority={self.priority})"
