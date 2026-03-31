"""Data source registry — dynamic discovery from config/sources.yaml."""

from __future__ import annotations

import importlib

from prism.core.config import AppConfig
from prism.core.logging import get_logger
from prism.data.base import DataSource

logger = get_logger("data.registry")


class DataSourceRegistry:
    """Discovers and manages data source plugins from config."""

    def __init__(self, config: AppConfig):
        self._sources: dict[str, DataSource] = {}
        self._load_from_config(config)

    def _load_from_config(self, config: AppConfig) -> None:
        for source_name, source_entry in config.sources.items():
            if not source_entry.enabled:
                logger.debug(f"Source {source_name} is disabled")
                continue

            # Check if required API key is present
            if source_entry.requires_key:
                key_val = getattr(config.api_keys, source_entry.requires_key, "")
                if not key_val:
                    logger.info(f"Skipping {source_name}: no {source_entry.requires_key}")
                    continue

            # Dynamic import
            try:
                class_path = source_entry.class_path
                module_path, class_name = class_path.rsplit(".", 1)
                module = importlib.import_module(module_path)
                source_class = getattr(module, class_name)
                instance = source_class(config)
                self._sources[source_name] = instance
                logger.debug(f"Registered source: {source_name}")
            except Exception as e:
                logger.warning(f"Could not load source {source_name}: {e}")

    def get_source(self, name: str) -> DataSource | None:
        return self._sources.get(name)

    def get_available_sources(self) -> list[DataSource]:
        return [s for s in self._sources.values() if s.is_available()]

    def list_sources(self) -> dict[str, bool]:
        """Return dict of source_name -> is_available."""
        return {name: source.is_available() for name, source in self._sources.items()}
