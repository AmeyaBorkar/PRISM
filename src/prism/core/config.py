"""Configuration management — layers YAML defaults under environment variables."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings


# --- Sub-configs ---

class APIKeys(BaseSettings):
    anthropic_api_key: str = ""
    cerebras_api_key: str = ""
    groq_api_key: str = ""
    alpha_vantage_key: str = ""
    newsapi_key: str = ""
    finnhub_key: str = ""

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8", "extra": "ignore"}


class CacheConfig(BaseModel):
    enabled: bool = True
    base_dir: str = "cache"
    price_ttl_hours: int = 1
    news_ttl_hours: int = 4
    profile_ttl_hours: int = 168
    analysis_ttl_hours: int = 24
    ml_ttl_hours: int = 24


class LLMConfig(BaseModel):
    provider: str = "cerebras"  # "cerebras", "anthropic", "openai"
    model: str = "qwen-3-235b-a22b-instruct-2507"
    max_tokens: int = 16000
    base_url: str = "https://api.cerebras.ai/v1"


class DataConfig(BaseModel):
    price_lookback_days: int = 365
    news_lookback_days: int = 30
    max_news_articles: int = 50


class PredictionConfig(BaseModel):
    horizon_days: int = 30


class EnsembleConfig(BaseModel):
    method: str = "weighted_average"
    weights: dict[str, float] = Field(default_factory=lambda: {
        "lstm": 0.30,
        "xgboost": 0.30,
        "prophet": 0.25,
        "arima": 0.15,
    })


class SourceEntry(BaseModel):
    enabled: bool = True
    class_path: str = Field(alias="class", default="")
    priority: int = 3
    description: str = ""
    requires_key: str | None = None

    model_config = {"populate_by_name": True}


# --- Main Config ---

class AppConfig(BaseModel):
    api_keys: APIKeys = Field(default_factory=APIKeys)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    prediction: PredictionConfig = Field(default_factory=PredictionConfig)
    ensemble: EnsembleConfig = Field(default_factory=EnsembleConfig)
    sources: dict[str, SourceEntry] = Field(default_factory=dict)
    ml_models: dict[str, Any] = Field(default_factory=dict)

    # Prompt templates loaded from prompts.yaml
    system_prompt: str = ""
    analysis_request_template: str = ""


def _load_yaml(path: Path) -> dict:
    if path.exists():
        with open(path) as f:
            return yaml.safe_load(f) or {}
    return {}


def _find_config_dir() -> Path:
    """Look for config/ in current dir or project root."""
    candidates = [
        Path.cwd() / "config",
        Path(__file__).resolve().parents[3] / "config",  # src/prism/core -> project root
    ]
    for p in candidates:
        if p.is_dir():
            return p
    return Path.cwd() / "config"


def load_config(config_dir: Path | None = None) -> AppConfig:
    """Load configuration from YAML files + environment variables."""
    if config_dir is None:
        config_dir = _find_config_dir()

    default_cfg = _load_yaml(config_dir / "default.yaml")
    sources_cfg = _load_yaml(config_dir / "sources.yaml")
    models_cfg = _load_yaml(config_dir / "models.yaml")
    prompts_cfg = _load_yaml(config_dir / "prompts.yaml")

    # Build API keys from environment
    api_keys = APIKeys()

    # Build sub-configs from YAML
    cache = CacheConfig(**default_cfg.get("cache", {}))
    llm = LLMConfig(**default_cfg.get("llm", {}))
    data = DataConfig(**default_cfg.get("data", {}))
    prediction = PredictionConfig(**default_cfg.get("prediction", {}))

    # Ensemble config from models.yaml
    ensemble_raw = models_cfg.get("ensemble", {})
    ensemble = EnsembleConfig(**ensemble_raw)

    # Parse data sources
    sources: dict[str, SourceEntry] = {}
    for name, entry in sources_cfg.get("sources", {}).items():
        sources[name] = SourceEntry(**entry)

    # ML model configs
    ml_models = models_cfg.get("models", {})

    return AppConfig(
        api_keys=api_keys,
        cache=cache,
        llm=llm,
        data=data,
        prediction=prediction,
        ensemble=ensemble,
        sources=sources,
        ml_models=ml_models,
        system_prompt=prompts_cfg.get("system_prompt", ""),
        analysis_request_template=prompts_cfg.get("analysis_request_template", ""),
    )
