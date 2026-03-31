"""Pipeline context — shared state across pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from prism.core.models import (
    AISynthesis,
    AnalystReport,
    CollectedData,
    EnsemblePrediction,
    SentimentResult,
    StageError,
    TechnicalIndicators,
    HistoricalPattern,
)


@dataclass
class PipelineContext:
    """Mutable context passed through pipeline stages."""

    query: str
    ticker: str = ""
    company_name: str = ""

    # Stage outputs
    collected_data: CollectedData | None = None
    technical: TechnicalIndicators | None = None
    sentiment: SentimentResult | None = None
    historical_patterns: list[HistoricalPattern] = field(default_factory=list)
    ml_prediction: EnsemblePrediction | None = None
    ai_synthesis: AISynthesis | None = None

    # Tracking
    errors: list[StageError] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    sources_used: list[str] = field(default_factory=list)
    sources_failed: list[str] = field(default_factory=list)
    started_at: datetime = field(default_factory=datetime.utcnow)
