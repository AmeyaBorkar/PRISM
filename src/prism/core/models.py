"""Domain models for Prism — typed data contracts for the entire pipeline."""

from __future__ import annotations

from datetime import datetime
from enum import Enum

import pandas as pd
from pydantic import BaseModel, Field


class Direction(str, Enum):
    BULLISH = "bullish"
    BEARISH = "bearish"
    NEUTRAL = "neutral"


class Confidence(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


# --- Company ---

class CompanyInfo(BaseModel):
    ticker: str
    name: str
    sector: str | None = None
    industry: str | None = None
    description: str | None = None
    website_url: str | None = None
    website_summary: str | None = None
    market_cap: float | None = None
    employees: int | None = None


# --- Price Data ---

class PriceData(BaseModel):
    ticker: str
    dates: list[datetime]
    open: list[float]
    high: list[float]
    low: list[float]
    close: list[float]
    volume: list[int]

    model_config = {"arbitrary_types_allowed": True}

    def to_dataframe(self) -> pd.DataFrame:
        """Convert to a pandas DataFrame indexed by date."""
        df = pd.DataFrame(
            {
                "open": self.open,
                "high": self.high,
                "low": self.low,
                "close": self.close,
                "volume": self.volume,
            },
            index=pd.DatetimeIndex(self.dates, name="date"),
        )
        return df.sort_index()

    @property
    def current_price(self) -> float:
        return self.close[-1] if self.close else 0.0

    @property
    def high_52w(self) -> float:
        recent = self.high[-252:] if len(self.high) >= 252 else self.high
        return max(recent) if recent else 0.0

    @property
    def low_52w(self) -> float:
        recent = self.low[-252:] if len(self.low) >= 252 else self.low
        return min(recent) if recent else 0.0


# --- News ---

class NewsItem(BaseModel):
    title: str
    source: str
    published_at: datetime
    url: str
    summary: str | None = None
    sentiment_score: float | None = None  # -1.0 to 1.0


# --- Historical Events ---

class HistoricalEvent(BaseModel):
    date: datetime
    event_type: str  # "earnings", "merger", "lawsuit", "product_launch", etc.
    description: str
    price_impact_pct: float | None = None


# --- Technical Indicators ---

class TechnicalIndicators(BaseModel):
    ticker: str
    sma_20: float | None = None
    sma_50: float | None = None
    sma_200: float | None = None
    rsi_14: float | None = None
    macd: float | None = None
    macd_signal: float | None = None
    bb_upper: float | None = None
    bb_lower: float | None = None
    volatility_20: float | None = None
    atr_14: float | None = None


# --- Sentiment ---

class SentimentResult(BaseModel):
    average_score: float  # -1.0 to 1.0
    positive_count: int
    negative_count: int
    neutral_count: int
    total_articles: int


# --- ML Predictions ---

class MLPrediction(BaseModel):
    model_name: str
    direction: Direction
    confidence: float = Field(ge=0.0, le=1.0)
    predicted_price: float | None = None
    predicted_change_pct: float = 0.0
    horizon_days: int = 30


class EnsemblePrediction(BaseModel):
    individual_predictions: list[MLPrediction]
    consensus_direction: Direction
    consensus_confidence: float = Field(ge=0.0, le=1.0)
    weighted_predicted_change_pct: float
    agreement_ratio: float = Field(ge=0.0, le=1.0)


# --- Historical Pattern ---

class HistoricalPattern(BaseModel):
    date: str
    description: str
    similarity_score: float
    outcome: str


# --- Analysis Context (everything Claude receives) ---

class AnalysisContext(BaseModel):
    company: CompanyInfo
    price_data: PriceData
    recent_news: list[NewsItem] = Field(default_factory=list)
    historical_events: list[HistoricalEvent] = Field(default_factory=list)
    technical: TechnicalIndicators
    sentiment: SentimentResult | None = None
    ml_prediction: EnsemblePrediction | None = None
    historical_patterns: list[HistoricalPattern] = Field(default_factory=list)

    model_config = {"arbitrary_types_allowed": True}


# --- AI Synthesis (Claude's output) ---

class AISynthesis(BaseModel):
    executive_summary: str
    company_analysis: str
    news_impact: str
    technical_view: str
    ml_model_assessment: str
    historical_parallels: str
    risk_factors: list[str]
    overall_outlook: Direction
    confidence: Confidence
    key_drivers: list[str]
    reasoning_chain: str


# --- Final Report ---

class AnalystReport(BaseModel):
    ticker: str
    company_name: str
    generated_at: datetime = Field(default_factory=datetime.utcnow)

    # Data quality
    data_sources_used: list[str] = Field(default_factory=list)
    data_sources_failed: list[str] = Field(default_factory=list)

    # Content sections
    company: CompanyInfo
    price_data: PriceData
    technical: TechnicalIndicators
    sentiment: SentimentResult | None = None
    news: list[NewsItem] = Field(default_factory=list)
    ml_prediction: EnsemblePrediction | None = None
    ai_synthesis: AISynthesis | None = None
    historical_patterns: list[HistoricalPattern] = Field(default_factory=list)

    # Final verdict
    overall_outlook: Direction = Direction.NEUTRAL
    confidence: Confidence = Confidence.LOW

    model_config = {"arbitrary_types_allowed": True}


# --- Pipeline Stage Tracking ---

class StageError(BaseModel):
    stage: str
    source: str
    error_type: str
    message: str
    is_retryable: bool = False


class CollectedData(BaseModel):
    """Container for all data collected from sources."""
    price_data: PriceData | None = None
    company: CompanyInfo | None = None
    news: list[NewsItem] = Field(default_factory=list)
    historical_events: list[HistoricalEvent] = Field(default_factory=list)
    errors: list[StageError] = Field(default_factory=list)

    model_config = {"arbitrary_types_allowed": True}

    def has(self, field: str) -> bool:
        val = getattr(self, field, None)
        if val is None:
            return False
        if isinstance(val, list):
            return len(val) > 0
        return True
