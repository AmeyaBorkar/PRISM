"""Prompt construction for Claude analyst agent."""

from __future__ import annotations

from jinja2 import Template

from prism.core.models import (
    AnalysisContext,
    EnsemblePrediction,
    TechnicalIndicators,
)


def build_analysis_prompt(
    context: AnalysisContext,
    template_str: str,
    horizon_days: int = 30,
) -> str:
    """Render the analysis request prompt with all data."""
    template = Template(template_str)

    # Compute some derived values for the template
    current_price = context.price_data.current_price
    high_52w = context.price_data.high_52w
    low_52w = context.price_data.low_52w

    # YTD change
    prices = context.price_data.close
    if len(prices) > 1:
        ytd_start = prices[0]
        ytd_change = ((current_price - ytd_start) / ytd_start) * 100 if ytd_start > 0 else 0
    else:
        ytd_change = 0

    return template.render(
        ticker=context.company.ticker,
        company_name=context.company.name,
        company=context.company,
        current_price=f"{current_price:.2f}",
        high_52w=f"{high_52w:.2f}",
        low_52w=f"{low_52w:.2f}",
        ytd_change=f"{ytd_change:.1f}",
        news_items=context.recent_news,
        news_days=30,
        technical=context.technical,
        ml_predictions=context.ml_prediction.individual_predictions if context.ml_prediction else [],
        ensemble=context.ml_prediction if context.ml_prediction else _empty_ensemble(),
        horizon_days=horizon_days,
        historical_patterns=context.historical_patterns,
        sentiment=context.sentiment,
    )


def _empty_ensemble() -> EnsemblePrediction:
    from prism.core.models import Direction
    return EnsemblePrediction(
        individual_predictions=[],
        consensus_direction=Direction.NEUTRAL,
        consensus_confidence=0.0,
        weighted_predicted_change_pct=0.0,
        agreement_ratio=0.0,
    )
