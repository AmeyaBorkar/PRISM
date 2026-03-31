"""Pipeline orchestrator — resolves ticker, runs the dynamic agent, builds report."""

from __future__ import annotations

from datetime import datetime

from prism.agent.analyst import AgentAnalyst
from prism.cli.display import (
    console,
    print_error,
    print_header,
    print_success,
)
from prism.core.config import AppConfig
from prism.core.exceptions import TickerResolutionError
from prism.core.logging import get_logger
from prism.core.models import (
    AnalystReport,
    CompanyInfo,
    Confidence,
    Direction,
    PriceData,
    TechnicalIndicators,
)
from prism.data.sources.price_history import resolve_ticker

logger = get_logger("pipeline")


class PipelineOrchestrator:
    """Resolves the ticker, then hands control to the dynamic Claude agent."""

    def __init__(self, config: AppConfig):
        self.config = config

    def run(
        self,
        query: str,
        horizon_days: int = 30,
        skip_ml: bool = False,
        verbose: bool = False,
    ) -> AnalystReport:
        # Step 1: Resolve ticker (the only static step)
        console.print(f"  [bold]Resolving ticker for '{query}'...[/bold]")
        try:
            ticker, company_name = resolve_ticker(query)
        except Exception as e:
            raise TickerResolutionError(f"Could not resolve '{query}': {e}")

        print_header(ticker, company_name)
        console.print(f"  [dim]Agent is researching — it will decide what to analyze[/dim]")
        console.print()

        # Step 2: Run the dynamic agent
        agent = AgentAnalyst(self.config)
        result = agent.run(ticker, company_name, horizon_days)

        console.print()
        console.print(
            f"  [bold]Agent completed in {result.iterations} iterations "
            f"({len(result.actions)} tool calls)[/bold]"
        )

        # Step 3: Build report from agent output + executor state
        return self._build_report(ticker, company_name, result)

    def _build_report(self, ticker: str, company_name: str, result) -> AnalystReport:
        """Assemble the final report from agent results and cached data."""
        executor = result.executor
        synthesis = result.synthesis

        # Pull cached data from the executor's session state
        price_data = executor._price_data.get(ticker) if executor else None
        company = executor._company.get(ticker) if executor else None
        news = executor._news.get(ticker, []) if executor else []
        events = executor._events.get(ticker, []) if executor else []

        # Compute technical indicators if we have price data
        technical = TechnicalIndicators(ticker=ticker)
        if price_data:
            from prism.analysis.technical import compute_technical_indicators
            technical = compute_technical_indicators(price_data)

        # Determine data sources used from agent actions
        tool_names = {a.tool_name for a in result.actions}
        sources_used = []
        if "get_stock_price" in tool_names:
            sources_used.append("price_history")
        if "get_company_profile" in tool_names:
            sources_used.append("company_profile")
        if "search_news" in tool_names:
            sources_used.append("news")
        if "get_financial_events" in tool_names:
            sources_used.append("financial_data")
        if "search_web" in tool_names:
            sources_used.append("web_search")
        if "run_prediction_model" in tool_names:
            sources_used.append("ml_models")

        return AnalystReport(
            ticker=ticker,
            company_name=company_name,
            generated_at=datetime.utcnow(),
            data_sources_used=sources_used,
            data_sources_failed=[],
            company=company or CompanyInfo(ticker=ticker, name=company_name),
            price_data=price_data or PriceData(
                ticker=ticker, dates=[], open=[], high=[], low=[], close=[], volume=[],
            ),
            technical=technical,
            sentiment=None,
            news=news,
            ml_prediction=None,
            ai_synthesis=synthesis,
            historical_patterns=[],
            overall_outlook=synthesis.overall_outlook,
            confidence=synthesis.confidence,
        )
