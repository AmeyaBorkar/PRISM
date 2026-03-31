"""Report generation — renders AnalystReport into markdown, HTML, or JSON."""

from __future__ import annotations

import json
from datetime import datetime

from prism.core.config import AppConfig
from prism.core.logging import get_logger
from prism.core.models import AnalystReport

logger = get_logger("reporting.generator")


class ReportGenerator:
    """Renders analyst reports in various formats."""

    def __init__(self, config: AppConfig):
        self.config = config

    def render(self, report: AnalystReport, format: str = "markdown") -> str:
        if format == "json":
            return self._render_json(report)
        elif format == "html":
            return self._render_html(report)
        else:
            return self._render_markdown(report)

    def _render_markdown(self, r: AnalystReport) -> str:
        """Render report as markdown."""
        sections = []

        # Header
        sections.append(f"# Stock Analysis: {r.ticker} ({r.company_name})")
        sections.append(f"*Generated: {r.generated_at.strftime('%Y-%m-%d %H:%M UTC')}*\n")

        # Verdict
        outlook_emoji = {"bullish": "UP", "bearish": "DOWN", "neutral": "SIDEWAYS"}
        sections.append(f"**Overall Outlook: {r.overall_outlook.value.upper()}** "
                       f"| Confidence: {r.confidence.value.upper()}\n")

        # Executive Summary
        if r.ai_synthesis:
            sections.append("## Executive Summary")
            sections.append(r.ai_synthesis.executive_summary + "\n")

        # Company Overview
        sections.append("## Company Overview")
        sections.append(f"- **Name:** {r.company.name}")
        if r.company.sector:
            sections.append(f"- **Sector:** {r.company.sector}")
        if r.company.industry:
            sections.append(f"- **Industry:** {r.company.industry}")
        if r.company.market_cap:
            sections.append(f"- **Market Cap:** ${r.company.market_cap:,.0f}")
        if r.company.description:
            sections.append(f"\n{r.company.description[:500]}")
        sections.append("")

        # Price Summary
        sections.append("## Price Summary")
        sections.append(f"- **Current Price:** ${r.price_data.current_price:.2f}")
        sections.append(f"- **52-Week High:** ${r.price_data.high_52w:.2f}")
        sections.append(f"- **52-Week Low:** ${r.price_data.low_52w:.2f}")
        sections.append("")

        # Technical Analysis
        sections.append("## Technical Indicators")
        t = r.technical
        indicators = [
            ("SMA 20", t.sma_20), ("SMA 50", t.sma_50), ("SMA 200", t.sma_200),
            ("RSI (14)", t.rsi_14), ("MACD", t.macd), ("MACD Signal", t.macd_signal),
            ("Bollinger Upper", t.bb_upper), ("Bollinger Lower", t.bb_lower),
            ("Volatility (20d ann.)", t.volatility_20),
        ]
        for name, val in indicators:
            if val is not None:
                sections.append(f"- **{name}:** {val:.4f}")
        sections.append("")

        if r.ai_synthesis:
            sections.append("### Technical View")
            sections.append(r.ai_synthesis.technical_view + "\n")

        # News Analysis
        if r.news:
            sections.append("## Recent News")
            if r.sentiment:
                sections.append(f"*Sentiment: avg={r.sentiment.average_score:.2f} "
                              f"({r.sentiment.positive_count} positive, "
                              f"{r.sentiment.negative_count} negative, "
                              f"{r.sentiment.neutral_count} neutral)*\n")
            for article in r.news[:10]:
                score = f" [{article.sentiment_score:+.2f}]" if article.sentiment_score is not None else ""
                sections.append(f"- **{article.title}**{score}")
                sections.append(f"  {article.source} | {article.published_at.strftime('%Y-%m-%d')}")
            sections.append("")

            if r.ai_synthesis:
                sections.append("### News Impact Analysis")
                sections.append(r.ai_synthesis.news_impact + "\n")

        # ML Predictions
        if r.ml_prediction:
            sections.append("## ML Model Predictions")
            sections.append(f"| Model | Direction | Confidence | Predicted Change |")
            sections.append(f"|-------|-----------|------------|-----------------|")
            for pred in r.ml_prediction.individual_predictions:
                sections.append(
                    f"| {pred.model_name} | {pred.direction.value} | "
                    f"{pred.confidence:.0%} | {pred.predicted_change_pct:+.2f}% |"
                )
            sections.append(
                f"\n**Ensemble:** {r.ml_prediction.consensus_direction.value} "
                f"({r.ml_prediction.consensus_confidence:.0%} confidence, "
                f"agreement: {r.ml_prediction.agreement_ratio:.0%})\n"
            )
            if r.ai_synthesis:
                sections.append("### ML Assessment")
                sections.append(r.ai_synthesis.ml_model_assessment + "\n")

        # Historical Patterns
        if r.historical_patterns:
            sections.append("## Historical Pattern Matches")
            for p in r.historical_patterns:
                sections.append(f"- **{p.date}:** {p.description}")
                sections.append(f"  Similarity: {p.similarity_score:.1%} | Outcome: {p.outcome}")
            sections.append("")
            if r.ai_synthesis:
                sections.append("### Historical Analysis")
                sections.append(r.ai_synthesis.historical_parallels + "\n")

        # AI Reasoning
        if r.ai_synthesis:
            sections.append("## AI Analyst Reasoning")
            sections.append(r.ai_synthesis.reasoning_chain + "\n")

            if r.ai_synthesis.risk_factors:
                sections.append("## Risk Factors")
                for risk in r.ai_synthesis.risk_factors:
                    sections.append(f"- {risk}")
                sections.append("")

            if r.ai_synthesis.key_drivers:
                sections.append("## Key Drivers")
                for driver in r.ai_synthesis.key_drivers:
                    sections.append(f"- {driver}")
                sections.append("")

        # Data Quality
        sections.append("## Data Quality")
        sections.append(f"- **Sources used:** {', '.join(r.data_sources_used) or 'N/A'}")
        if r.data_sources_failed:
            sections.append(f"- **Sources failed:** {', '.join(r.data_sources_failed)}")
        sections.append("")

        # Disclaimer
        sections.append("---")
        sections.append("*Disclaimer: This analysis is generated by an AI system and is for "
                       "informational purposes only. It is not financial advice. Always do your "
                       "own research and consult a qualified financial advisor before making "
                       "investment decisions.*")

        return "\n".join(sections)

    def _render_json(self, r: AnalystReport) -> str:
        """Render report as JSON."""
        return r.model_dump_json(indent=2)

    def _render_html(self, r: AnalystReport) -> str:
        """Render report as basic HTML (wraps markdown content)."""
        md_content = self._render_markdown(r)
        return f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Stock Analysis: {r.ticker}</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
               max-width: 900px; margin: 0 auto; padding: 20px; line-height: 1.6;
               color: #333; }}
        h1 {{ color: #1a237e; border-bottom: 2px solid #1a237e; padding-bottom: 10px; }}
        h2 {{ color: #283593; margin-top: 30px; }}
        table {{ border-collapse: collapse; width: 100%; margin: 10px 0; }}
        th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
        th {{ background: #f5f5f5; }}
        pre {{ background: #f5f5f5; padding: 15px; border-radius: 5px; overflow-x: auto; }}
        .disclaimer {{ font-size: 0.85em; color: #666; border-top: 1px solid #ddd;
                      padding-top: 15px; margin-top: 30px; }}
    </style>
</head>
<body>
<pre>{md_content}</pre>
</body>
</html>"""
