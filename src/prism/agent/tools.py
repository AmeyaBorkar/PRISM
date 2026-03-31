"""Tool definitions and executor for the dynamic agent.

The agent calls these tools to research stocks. Each tool maps to real data
sources — Google News RSS, yfinance, SEC EDGAR, DuckDuckGo search, etc.
"""

from __future__ import annotations

import urllib.parse
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import feedparser
import httpx
import numpy as np
import yfinance as yf

from prism.core.config import AppConfig
from prism.core.logging import get_logger
from prism.core.models import (
    CompanyInfo,
    HistoricalEvent,
    NewsItem,
    PriceData,
)

logger = get_logger("agent.tools")


# ---------------------------------------------------------------------------
# Tool definitions (Anthropic/OpenAI format — converted at runtime)
# ---------------------------------------------------------------------------

TOOL_DEFINITIONS = [
    {
        "name": "get_stock_price",
        "description": (
            "Fetch stock price data for a ticker. Returns current price, 52-week "
            "high/low, recent returns, volume, and trend summary. Always call this "
            "first when analyzing a new stock."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "ticker": {"type": "string", "description": "Stock ticker symbol (e.g. AAPL, MSFT, TSLA)"},
                "period_days": {"type": "integer", "description": "Days of history to fetch (default 365)"},
            },
            "required": ["ticker"],
        },
    },
    {
        "name": "get_company_profile",
        "description": (
            "Get detailed company information: business description, sector, industry, "
            "market cap, key financials (revenue, profit, margins), and analyst price targets."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "ticker": {"type": "string", "description": "Stock ticker symbol"},
            },
            "required": ["ticker"],
        },
    },
    {
        "name": "search_news",
        "description": (
            "Search for recent news about a company using Google News and Yahoo Finance. "
            "Returns article titles, sources, dates, and summaries. Use the company name "
            "or ticker as the query."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query — use company name (e.g. 'Apple', 'Tesla')"},
                "days_back": {"type": "integer", "description": "How many days back to search (default 30)"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_financial_events",
        "description": (
            "Get historical financial events: earnings reports (with surprise %), "
            "dividend payments, stock splits, and analyst recommendations."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "ticker": {"type": "string", "description": "Stock ticker symbol"},
            },
            "required": ["ticker"],
        },
    },
    {
        "name": "compute_technical_indicators",
        "description": (
            "Compute technical analysis indicators: SMA (20/50/200), RSI-14, "
            "MACD, Bollinger Bands, volatility, and ATR. Requires price data — "
            "call get_stock_price first."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "ticker": {"type": "string", "description": "Stock ticker symbol"},
            },
            "required": ["ticker"],
        },
    },
    {
        "name": "analyze_news_sentiment",
        "description": (
            "Run sentiment analysis (VADER) on collected news articles. "
            "Call search_news first to have articles to analyze."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "ticker": {"type": "string", "description": "Stock ticker symbol"},
            },
            "required": ["ticker"],
        },
    },
    {
        "name": "find_historical_patterns",
        "description": (
            "Find historical periods with similar price action to the current pattern. "
            "Shows what happened after each similar period. Requires price data."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "ticker": {"type": "string", "description": "Stock ticker symbol"},
                "window_days": {"type": "integer", "description": "Pattern window in trading days (default 30)"},
            },
            "required": ["ticker"],
        },
    },
    {
        "name": "run_prediction_model",
        "description": (
            "Run ML prediction model(s). Models: lstm, xgboost, prophet, arima. "
            "Use model='all' to run the full ensemble with weighted voting."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "ticker": {"type": "string", "description": "Stock ticker symbol"},
                "model": {"type": "string", "enum": ["lstm", "xgboost", "prophet", "arima", "all"],
                          "description": "Which model to run, or 'all' for ensemble"},
                "horizon_days": {"type": "integer", "description": "Prediction horizon in days (default 30)"},
            },
            "required": ["ticker"],
        },
    },
    {
        "name": "compare_stocks",
        "description": (
            "Compare price performance of two stocks. Useful for checking if a move "
            "is stock-specific or sector/market-wide. Compare vs SPY (market), "
            "sector ETF (XLK, XLF, XLE), or a competitor."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "ticker1": {"type": "string", "description": "First stock ticker"},
                "ticker2": {"type": "string", "description": "Second stock (e.g. SPY, XLK, competitor)"},
                "period_days": {"type": "integer", "description": "Comparison period in days (default 90)"},
            },
            "required": ["ticker1", "ticker2"],
        },
    },
    {
        "name": "search_web",
        "description": (
            "Search the web for additional information using DuckDuckGo. Use for "
            "industry trends, management changes, regulatory actions, competitive "
            "landscape, analyst opinions, or anything beyond price/news data."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Web search query"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "read_webpage",
        "description": (
            "Read and extract the main content from a webpage URL. Use after "
            "search_web or search_news to read the full article or page content."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Full URL of the webpage to read"},
            },
            "required": ["url"],
        },
    },
    {
        "name": "get_sec_filings",
        "description": (
            "Get recent SEC filings (10-K annual, 10-Q quarterly, 8-K events) "
            "from the EDGAR database. Returns filing type, date, and description."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "ticker": {"type": "string", "description": "Stock ticker symbol"},
            },
            "required": ["ticker"],
        },
    },
    {
        "name": "submit_report",
        "description": (
            "Submit your final analysis report. Call this ONLY when you have "
            "gathered enough information and completed your analysis."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "executive_summary": {"type": "string", "description": "2-3 sentence overview"},
                "company_analysis": {"type": "string", "description": "Business and competitive analysis"},
                "news_impact": {"type": "string", "description": "Recent news impact analysis"},
                "technical_view": {"type": "string", "description": "Technical indicators interpretation"},
                "ml_model_assessment": {"type": "string", "description": "Assessment of ML predictions"},
                "historical_parallels": {"type": "string", "description": "Similar historical situations"},
                "risk_factors": {"type": "array", "items": {"type": "string"}, "description": "Key risks (3-5)"},
                "overall_outlook": {"type": "string", "enum": ["bullish", "bearish", "neutral"]},
                "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                "key_drivers": {"type": "array", "items": {"type": "string"}, "description": "2-3 key drivers"},
                "reasoning_chain": {"type": "string", "description": "Step-by-step reasoning"},
            },
            "required": [
                "executive_summary", "company_analysis", "news_impact", "technical_view",
                "ml_model_assessment", "risk_factors", "overall_outlook", "confidence",
                "key_drivers", "reasoning_chain",
            ],
        },
    },
]


# ---------------------------------------------------------------------------
# Agent action tracking
# ---------------------------------------------------------------------------

@dataclass
class AgentAction:
    tool_name: str
    tool_input: dict
    result_summary: str
    timestamp: datetime = field(default_factory=datetime.utcnow)


# ---------------------------------------------------------------------------
# Tool executor
# ---------------------------------------------------------------------------

class ToolExecutor:
    """Executes tool calls using real data sources. All methods are synchronous."""

    def __init__(self, config: AppConfig):
        self.config = config
        self.actions: list[AgentAction] = []
        self._price_data: dict[str, PriceData] = {}
        self._price_df: dict[str, object] = {}
        self._company: dict[str, CompanyInfo] = {}
        self._news: dict[str, list[NewsItem]] = {}
        self._events: dict[str, list[HistoricalEvent]] = {}

    @staticmethod
    def _coerce_types(tool_input: dict) -> dict:
        int_fields = {"period_days", "days_back", "horizon_days", "window_days"}
        out = {}
        for k, v in tool_input.items():
            if k in int_fields and isinstance(v, str):
                try:
                    out[k] = int(v)
                except ValueError:
                    out[k] = v
            else:
                out[k] = v
        return out

    def execute(self, tool_name: str, tool_input: dict) -> str:
        tool_input = self._coerce_types(tool_input)
        try:
            handler = getattr(self, f"_tool_{tool_name}", None)
            if handler is None:
                return f"Error: Unknown tool '{tool_name}'"
            result = handler(**tool_input)
        except Exception as e:
            logger.warning(f"Tool {tool_name} failed: {e}")
            result = f"Error executing {tool_name}: {e}"

        summary = result[:200] if len(result) > 200 else result
        self.actions.append(AgentAction(
            tool_name=tool_name, tool_input=tool_input, result_summary=summary,
        ))
        return result

    # -----------------------------------------------------------------------
    # PRICE DATA — yfinance (reliable)
    # -----------------------------------------------------------------------

    def _tool_get_stock_price(self, ticker: str, period_days: int = 365) -> str:
        ticker = ticker.upper()

        if ticker not in self._price_data:
            stock = yf.Ticker(ticker)
            end = datetime.now()
            start = end - timedelta(days=period_days)
            df = stock.history(start=start, end=end)
            if df.empty:
                return f"Error: No price data found for {ticker}."
            self._price_data[ticker] = PriceData(
                ticker=ticker,
                dates=[d.to_pydatetime() for d in df.index],
                open=df["Open"].tolist(),
                high=df["High"].tolist(),
                low=df["Low"].tolist(),
                close=df["Close"].tolist(),
                volume=[int(v) for v in df["Volume"].tolist()],
            )
            self._price_df[ticker] = df

        pd_ = self._price_data[ticker]
        close = pd_.close
        current = close[-1]
        prev_close = close[-2] if len(close) > 1 else current
        day_chg = ((current - prev_close) / prev_close) * 100

        returns = {}
        for label, days in [("7d", 5), ("30d", 22), ("90d", 63), ("YTD", min(len(close), 252))]:
            if len(close) > days:
                ref = close[-(days + 1)]
                returns[label] = ((current - ref) / ref) * 100

        sma20 = sum(close[-20:]) / 20 if len(close) > 20 else current
        above_sma20 = "above" if current > sma20 else "below"
        avg_vol = int(np.mean(pd_.volume[-20:])) if len(pd_.volume) > 20 else pd_.volume[-1]

        lines = [
            f"=== {ticker} Price Data ({len(close)} trading days) ===",
            f"Current Price: ${current:.2f}  |  Change Today: {day_chg:+.2f}%",
            f"52-Week High: ${pd_.high_52w:.2f}  |  52-Week Low: ${pd_.low_52w:.2f}",
        ]
        ret_parts = [f"{k}: {v:+.1f}%" for k, v in returns.items()]
        lines.append(f"Returns — {' | '.join(ret_parts)}")
        lines.append(f"Price vs SMA-20: {above_sma20} (SMA-20 = ${sma20:.2f})")
        lines.append(f"Volume: {pd_.volume[-1]:,} (20d avg: {avg_vol:,})")

        lines.append("Last 5 days:")
        for i in range(-min(5, len(close)), 0):
            d = pd_.dates[i]
            c = close[i]
            ch = ((c - close[i - 1]) / close[i - 1]) * 100 if i > -len(close) else 0
            date_str = d.strftime("%Y-%m-%d") if hasattr(d, "strftime") else str(d)[:10]
            lines.append(f"  {date_str}: ${c:.2f} ({ch:+.2f}%)")

        return "\n".join(lines)

    # -----------------------------------------------------------------------
    # COMPANY PROFILE — yfinance + financials + analyst targets
    # -----------------------------------------------------------------------

    def _tool_get_company_profile(self, ticker: str) -> str:
        ticker = ticker.upper()
        stock = yf.Ticker(ticker)
        info = stock.info

        if ticker not in self._company:
            self._company[ticker] = CompanyInfo(
                ticker=ticker,
                name=info.get("longName", info.get("shortName", ticker)),
                sector=info.get("sector"),
                industry=info.get("industry"),
                description=info.get("longBusinessSummary"),
                website_url=info.get("website"),
                market_cap=info.get("marketCap"),
                employees=info.get("fullTimeEmployees"),
            )

        c = self._company[ticker]
        mcap = f"${c.market_cap / 1e9:.1f}B" if c.market_cap else "N/A"
        emp = f"{c.employees:,}" if c.employees else "N/A"

        lines = [
            f"=== {c.name} ({ticker}) Company Profile ===",
            f"Sector: {c.sector or 'N/A'}  |  Industry: {c.industry or 'N/A'}",
            f"Market Cap: {mcap}  |  Employees: {emp}",
            f"Website: {c.website_url or 'N/A'}",
            "",
            "Business Description:",
            (c.description or "N/A")[:600],
        ]

        # Key financial ratios from yfinance
        pe = info.get("trailingPE")
        fwd_pe = info.get("forwardPE")
        pb = info.get("priceToBook")
        div_yield = info.get("dividendYield")
        revenue = info.get("totalRevenue")
        profit_margin = info.get("profitMargins")
        roe = info.get("returnOnEquity")
        debt_equity = info.get("debtToEquity")
        free_cf = info.get("freeCashflow")

        lines.append("\n--- Key Financials ---")
        if pe: lines.append(f"  P/E (trailing): {pe:.1f}")
        if fwd_pe: lines.append(f"  P/E (forward): {fwd_pe:.1f}")
        if pb: lines.append(f"  Price/Book: {pb:.1f}")
        if revenue: lines.append(f"  Revenue (TTM): ${revenue / 1e9:.1f}B")
        if profit_margin: lines.append(f"  Profit Margin: {profit_margin * 100:.1f}%")
        if roe: lines.append(f"  Return on Equity: {roe * 100:.1f}%")
        if debt_equity: lines.append(f"  Debt/Equity: {debt_equity:.0f}%")
        if free_cf: lines.append(f"  Free Cash Flow: ${free_cf / 1e9:.1f}B")
        if div_yield: lines.append(f"  Dividend Yield: {div_yield * 100:.2f}%")

        # Analyst targets
        target_high = info.get("targetHighPrice")
        target_low = info.get("targetLowPrice")
        target_mean = info.get("targetMeanPrice")
        target_median = info.get("targetMedianPrice")
        rec = info.get("recommendationKey")
        num_analysts = info.get("numberOfAnalystOpinions")

        if target_mean:
            current = info.get("currentPrice", info.get("regularMarketPrice", 0))
            upside = ((target_mean - current) / current * 100) if current else 0
            lines.append("\n--- Analyst Consensus ---")
            lines.append(f"  Recommendation: {(rec or 'N/A').upper()}")
            lines.append(f"  # of Analysts: {num_analysts or 'N/A'}")
            lines.append(f"  Target (mean): ${target_mean:.2f} ({upside:+.1f}% from current)")
            lines.append(f"  Target (high): ${target_high:.2f}" if target_high else "")
            lines.append(f"  Target (low): ${target_low:.2f}" if target_low else "")

        return "\n".join(l for l in lines if l is not None)

    # -----------------------------------------------------------------------
    # NEWS — Google News RSS + yfinance (actually works)
    # -----------------------------------------------------------------------

    def _tool_search_news(self, query: str, days_back: int = 30) -> str:
        cutoff = datetime.now(timezone.utc) - timedelta(days=days_back)
        articles: list[NewsItem] = []

        # Determine ticker for caching
        ticker_guess = query.strip().split()[0].upper() if query else ""

        # Source 1: Google News RSS (most reliable free source)
        try:
            encoded_query = urllib.parse.quote(f"{query} stock")
            gn_url = f"https://news.google.com/rss/search?q={encoded_query}&hl=en-US&gl=US&ceid=US:en"
            feed = feedparser.parse(gn_url)
            for entry in feed.entries[:25]:
                pub_date = self._parse_feed_date(entry)
                if pub_date and pub_date < cutoff:
                    continue
                if not pub_date:
                    pub_date = datetime.now(timezone.utc)

                title = entry.get("title", "")
                # Google News titles often have " - Source" at the end
                source = "Google News"
                if " - " in title:
                    parts = title.rsplit(" - ", 1)
                    title = parts[0]
                    source = parts[1] if len(parts) > 1 else "Google News"

                articles.append(NewsItem(
                    title=title,
                    source=source,
                    published_at=pub_date,
                    url=entry.get("link", ""),
                    summary=entry.get("summary", ""),
                ))
            logger.info(f"Google News returned {len(articles)} articles for '{query}'")
        except Exception as e:
            logger.warning(f"Google News RSS failed: {e}")

        # Source 2: yfinance news (use actual ticker)
        for try_ticker in [ticker_guess, query.upper().replace(" ", "")]:
            try:
                stock = yf.Ticker(try_ticker)
                for article in (stock.news or []):
                    content = article.get("content", {})
                    title = content.get("title", "")
                    if not title:
                        continue
                    pub_str = content.get("pubDate", "")
                    try:
                        pub = datetime.fromisoformat(pub_str.replace("Z", "+00:00"))
                    except (ValueError, TypeError):
                        pub = datetime.now(timezone.utc)
                    if pub < cutoff:
                        continue
                    url = ""
                    canonical = content.get("canonicalUrl")
                    if canonical:
                        url = canonical.get("url", "")
                    articles.append(NewsItem(
                        title=title,
                        source=content.get("provider", {}).get("displayName", "Yahoo Finance"),
                        published_at=pub,
                        url=url,
                        summary=content.get("summary"),
                    ))
                if articles:
                    break
            except Exception:
                continue

        # Source 3: NewsAPI if key is available
        if self.config.api_keys.newsapi_key:
            try:
                from_date = (datetime.now(timezone.utc) - timedelta(days=days_back)).strftime("%Y-%m-%d")
                resp = httpx.get(
                    "https://newsapi.org/v2/everything",
                    params={"q": query, "from": from_date, "sortBy": "relevancy",
                            "language": "en", "pageSize": 20,
                            "apiKey": self.config.api_keys.newsapi_key},
                    timeout=15,
                )
                if resp.status_code == 200:
                    for item in resp.json().get("articles", []):
                        pub_str = item.get("publishedAt", "")
                        try:
                            pub = datetime.fromisoformat(pub_str.replace("Z", "+00:00"))
                        except (ValueError, TypeError):
                            pub = datetime.now(timezone.utc)
                        articles.append(NewsItem(
                            title=item.get("title", ""),
                            source=item.get("source", {}).get("name", "NewsAPI"),
                            published_at=pub, url=item.get("url", ""),
                            summary=item.get("description"),
                        ))
            except Exception as e:
                logger.debug(f"NewsAPI failed: {e}")

        # Deduplicate and sort
        seen: set[str] = set()
        unique: list[NewsItem] = []
        for a in articles:
            key = a.title.lower().strip()[:60]
            if key and key not in seen:
                seen.add(key)
                unique.append(a)
        unique.sort(key=lambda a: a.published_at, reverse=True)

        # Store for sentiment analysis
        for t in [ticker_guess] + ([ticker_guess] if ticker_guess else []):
            if t:
                self._news.setdefault(t, []).extend(unique)

        if not unique:
            return f"No news articles found for '{query}' in the last {days_back} days."

        lines = [f"=== News for '{query}' (last {days_back} days, {len(unique)} articles) ==="]
        for i, a in enumerate(unique[:20], 1):
            date_str = a.published_at.strftime("%Y-%m-%d")
            lines.append(f"\n{i}. [{date_str}] {a.title}")
            lines.append(f"   Source: {a.source}")
            if a.summary:
                # Clean HTML from summary
                import re
                clean = re.sub(r"<[^>]+>", "", a.summary)
                clean = clean[:200] + "..." if len(clean) > 200 else clean
                lines.append(f"   {clean}")
            if a.url:
                lines.append(f"   URL: {a.url}")

        return "\n".join(lines)

    @staticmethod
    def _parse_feed_date(entry) -> datetime | None:
        if hasattr(entry, "published_parsed") and entry.published_parsed:
            from time import mktime
            return datetime.fromtimestamp(mktime(entry.published_parsed), tz=timezone.utc)
        return None

    # -----------------------------------------------------------------------
    # FINANCIAL EVENTS — yfinance + analyst recommendations
    # -----------------------------------------------------------------------

    def _tool_get_financial_events(self, ticker: str) -> str:
        ticker = ticker.upper()

        if ticker in self._events:
            events = self._events[ticker]
        else:
            events = []
            stock = yf.Ticker(ticker)

            # Earnings
            try:
                earnings = stock.earnings_dates
                if earnings is not None and not earnings.empty:
                    for idx, row in earnings.head(12).iterrows():
                        surprise = row.get("Surprise(%)")
                        eps_est = row.get("EPS Estimate")
                        eps_act = row.get("Reported EPS")
                        desc_parts = []
                        if eps_act is not None and eps_act == eps_act:
                            desc_parts.append(f"EPS: ${eps_act:.2f}")
                        if eps_est is not None and eps_est == eps_est:
                            desc_parts.append(f"est: ${eps_est:.2f}")
                        if surprise is not None and surprise == surprise:
                            desc_parts.append(f"surprise: {surprise:+.1f}%")
                        events.append(HistoricalEvent(
                            date=idx.to_pydatetime() if hasattr(idx, "to_pydatetime") else datetime.now(timezone.utc),
                            event_type="earnings",
                            description=", ".join(desc_parts) or "Earnings report",
                        ))
            except Exception:
                pass

            # Splits
            try:
                splits = stock.splits
                if splits is not None and not splits.empty:
                    for idx, ratio in splits.tail(5).items():
                        events.append(HistoricalEvent(
                            date=idx.to_pydatetime() if hasattr(idx, "to_pydatetime") else datetime.now(timezone.utc),
                            event_type="split",
                            description=f"{ratio}:1 stock split",
                        ))
            except Exception:
                pass

            # Dividends (last 8)
            try:
                divs = stock.dividends
                if divs is not None and not divs.empty:
                    for idx, amt in divs.tail(8).items():
                        events.append(HistoricalEvent(
                            date=idx.to_pydatetime() if hasattr(idx, "to_pydatetime") else datetime.now(timezone.utc),
                            event_type="dividend",
                            description=f"Dividend: ${amt:.2f}/share",
                        ))
            except Exception:
                pass

            events.sort(key=lambda e: e.date, reverse=True)
            self._events[ticker] = events

        # Compute price impact if we have price data
        if ticker in self._price_data:
            from prism.analysis.historical import analyze_event_impact
            events = analyze_event_impact(events, self._price_data[ticker])

        if not events:
            return f"No financial events found for {ticker}."

        lines = [f"=== Financial Events for {ticker} ({len(events)} events) ==="]
        for e in events[:15]:
            date_str = e.date.strftime("%Y-%m-%d") if hasattr(e.date, "strftime") else str(e.date)[:10]
            impact = f" → Price impact: {e.price_impact_pct:+.1f}% (5 days)" if e.price_impact_pct is not None else ""
            lines.append(f"  [{date_str}] {e.event_type.upper()}: {e.description}{impact}")

        # Analyst recommendations
        try:
            stock = yf.Ticker(ticker)
            recs = stock.recommendations
            if recs is not None and not recs.empty:
                lines.append("\n--- Recent Analyst Recommendations ---")
                for idx, row in recs.tail(10).iterrows():
                    firm = row.get("Firm", "Unknown")
                    grade = row.get("To Grade", row.get("toGrade", "N/A"))
                    date_str = str(idx)[:10] if idx else ""
                    lines.append(f"  [{date_str}] {firm}: {grade}")
        except Exception:
            pass

        return "\n".join(lines)

    # -----------------------------------------------------------------------
    # TECHNICAL INDICATORS — ta library
    # -----------------------------------------------------------------------

    def _tool_compute_technical_indicators(self, ticker: str) -> str:
        ticker = ticker.upper()
        if ticker not in self._price_data:
            return f"Error: No price data for {ticker}. Call get_stock_price first."

        from prism.analysis.technical import compute_technical_indicators
        indicators = compute_technical_indicators(self._price_data[ticker])
        current = self._price_data[ticker].current_price

        lines = [f"=== Technical Indicators for {ticker} ==="]
        for name, val in [("SMA-20", indicators.sma_20), ("SMA-50", indicators.sma_50), ("SMA-200", indicators.sma_200)]:
            if val is not None:
                rel = "ABOVE" if current > val else "BELOW"
                pct = ((current - val) / val) * 100
                lines.append(f"  {name}: ${val:.2f} (price is {pct:+.1f}% {rel})")

        if indicators.rsi_14 is not None:
            rsi = indicators.rsi_14
            signal = "OVERBOUGHT" if rsi > 70 else ("OVERSOLD" if rsi < 30 else "neutral")
            lines.append(f"  RSI-14: {rsi:.1f} ({signal})")

        if indicators.macd is not None:
            macd_cross = ""
            if indicators.macd_signal is not None:
                macd_cross = " — BULLISH crossover" if indicators.macd > indicators.macd_signal else " — BEARISH crossover"
            lines.append(f"  MACD: {indicators.macd:.4f} | Signal: {indicators.macd_signal or 'N/A'}{macd_cross}")

        if indicators.bb_upper is not None and indicators.bb_lower is not None:
            bb_pos = ((current - indicators.bb_lower) / (indicators.bb_upper - indicators.bb_lower)) * 100
            lines.append(f"  Bollinger Bands: ${indicators.bb_lower:.2f} — ${indicators.bb_upper:.2f} (price at {bb_pos:.0f}%)")

        if indicators.volatility_20 is not None:
            lines.append(f"  Volatility (20d annualized): {indicators.volatility_20 * 100:.1f}%")
        if indicators.atr_14 is not None:
            lines.append(f"  ATR-14: ${indicators.atr_14:.2f}")

        return "\n".join(lines)

    # -----------------------------------------------------------------------
    # SENTIMENT — VADER on collected news
    # -----------------------------------------------------------------------

    def _tool_analyze_news_sentiment(self, ticker: str) -> str:
        ticker = ticker.upper()
        articles = self._news.get(ticker, [])
        if not articles:
            return f"No news articles collected for {ticker}. Call search_news first."

        from prism.analysis.sentiment import analyze_sentiment
        result = analyze_sentiment(articles)

        lines = [
            f"=== Sentiment Analysis for {ticker} ({result.total_articles} articles) ===",
            f"Average Sentiment: {result.average_score:+.3f} (scale: -1.0 to +1.0)",
            f"Breakdown: {result.positive_count} positive | {result.neutral_count} neutral | {result.negative_count} negative",
            "", "Top articles by sentiment strength:",
        ]
        scored = [(a, a.sentiment_score) for a in articles if a.sentiment_score is not None]
        scored.sort(key=lambda x: abs(x[1]), reverse=True)
        for a, score in scored[:8]:
            direction = "+" if score > 0.05 else ("-" if score < -0.05 else "~")
            lines.append(f"  [{direction}] {score:+.3f} | {a.title[:80]}")

        return "\n".join(lines)

    # -----------------------------------------------------------------------
    # HISTORICAL PATTERNS — cosine similarity
    # -----------------------------------------------------------------------

    def _tool_find_historical_patterns(self, ticker: str, window_days: int = 30) -> str:
        ticker = ticker.upper()
        if ticker not in self._price_data:
            return f"Error: No price data for {ticker}. Call get_stock_price first."

        from prism.analysis.pattern_matcher import find_similar_patterns
        from prism.core.models import TechnicalIndicators

        patterns = find_similar_patterns(
            self._price_data[ticker], TechnicalIndicators(ticker=ticker),
            lookback_window=window_days,
        )
        if not patterns:
            return f"No similar historical patterns found for {ticker}."

        lines = [f"=== Historical Pattern Matches for {ticker} (window: {window_days} days) ==="]
        for i, p in enumerate(patterns, 1):
            lines.append(f"\n  {i}. Date: {p.date} | Similarity: {p.similarity_score:.1%}")
            lines.append(f"     Pattern: {p.description}")
            lines.append(f"     Outcome after: {p.outcome}")
        return "\n".join(lines)

    # -----------------------------------------------------------------------
    # ML PREDICTIONS — ensemble
    # -----------------------------------------------------------------------

    def _tool_run_prediction_model(self, ticker: str, model: str = "all", horizon_days: int = 30) -> str:
        ticker = ticker.upper()
        if ticker not in self._price_data:
            return f"Error: No price data for {ticker}. Call get_stock_price first."

        df = self._price_data[ticker].to_dataframe()
        if len(df) < 100:
            return f"Insufficient data for ML models ({len(df)} days, need 100+)."

        from prism.ml.registry import ModelRegistry

        registry = ModelRegistry(self.config.ml_models)
        if model == "all":
            from prism.ml.ensemble import EnsemblePredictor
            models = registry.get_enabled_models()
            if not models:
                return "No ML models are enabled."
            ensemble = EnsemblePredictor(self.config.ensemble, models)
            result = ensemble.predict(df, horizon_days)

            lines = [f"=== ML Ensemble Prediction for {ticker} ({horizon_days}-day horizon) ==="]
            for p in result.individual_predictions:
                lines.append(
                    f"  {p.model_name:<10} {p.direction.value:<8} "
                    f"| Confidence: {p.confidence:.0%} "
                    f"| Predicted change: {p.predicted_change_pct:+.2f}%"
                    f"{f' | Target: ${p.predicted_price:.2f}' if p.predicted_price else ''}"
                )
            lines.append(f"\n  ENSEMBLE: {result.consensus_direction.value.upper()}")
            lines.append(f"  Confidence: {result.consensus_confidence:.0%}")
            lines.append(f"  Weighted change: {result.weighted_predicted_change_pct:+.2f}%")
            lines.append(f"  Model agreement: {result.agreement_ratio:.0%}")
            return "\n".join(lines)
        else:
            m = registry.get_model(model)
            if m is None:
                return f"Model '{model}' not found."
            pred = m.predict(df, horizon_days)
            return (
                f"=== {model.upper()} Prediction for {ticker} ({horizon_days}-day) ===\n"
                f"Direction: {pred.direction.value} | Confidence: {pred.confidence:.0%}\n"
                f"Predicted change: {pred.predicted_change_pct:+.2f}%"
            )

    # -----------------------------------------------------------------------
    # COMPARE STOCKS — yfinance
    # -----------------------------------------------------------------------

    def _tool_compare_stocks(self, ticker1: str, ticker2: str, period_days: int = 90) -> str:
        ticker1, ticker2 = ticker1.upper(), ticker2.upper()
        end = datetime.now()
        start = end - timedelta(days=period_days)

        try:
            df1 = yf.Ticker(ticker1).history(start=start, end=end)
            df2 = yf.Ticker(ticker2).history(start=start, end=end)
        except Exception as e:
            return f"Error: {e}"
        if df1.empty or df2.empty:
            return f"Could not get data for comparison."

        ret1 = ((df1["Close"].iloc[-1] - df1["Close"].iloc[0]) / df1["Close"].iloc[0]) * 100
        ret2 = ((df2["Close"].iloc[-1] - df2["Close"].iloc[0]) / df2["Close"].iloc[0]) * 100
        vol1 = df1["Close"].pct_change().std() * np.sqrt(252) * 100
        vol2 = df2["Close"].pct_change().std() * np.sqrt(252) * 100
        spread = ret1 - ret2

        common = df1.index.intersection(df2.index)
        corr = None
        if len(common) > 10:
            r1 = df1.loc[common, "Close"].pct_change().dropna()
            r2 = df2.loc[common, "Close"].pct_change().dropna()
            corr = float(r1.corr(r2))

        lines = [
            f"=== {ticker1} vs {ticker2} (last {period_days} days) ===",
            f"  {'Metric':<20} {ticker1:>12} {ticker2:>12}",
            f"  {'Return':<20} {ret1:>+11.1f}% {ret2:>+11.1f}%",
            f"  {'Volatility':<20} {vol1:>11.1f}% {vol2:>11.1f}%",
            f"  {'Price':<20} ${df1['Close'].iloc[-1]:>10.2f} ${df2['Close'].iloc[-1]:>10.2f}",
            f"\n  Spread: {spread:+.1f}%",
        ]
        if corr is not None:
            lines.append(f"  Correlation: {corr:.2f}")
        if abs(spread) > 5:
            lines.append(f"  NOTE: {ticker1} {'outperformed' if spread > 0 else 'underperformed'} {ticker2} by {abs(spread):.1f}%")
        return "\n".join(lines)

    # -----------------------------------------------------------------------
    # WEB SEARCH — DuckDuckGo (proper package, not HTML scraping)
    # -----------------------------------------------------------------------

    def _tool_search_web(self, query: str) -> str:
        import re

        # Clean query of special chars that break search
        clean_query = re.sub(r"[^\w\s.,'\"-]", " ", query).strip()
        clean_query = re.sub(r"\s+", " ", clean_query)

        try:
            from ddgs import DDGS

            results = list(DDGS().text(clean_query, max_results=8))

            if not results:
                return f"No web results found for '{clean_query}'."

            lines = [f"=== Web Search: '{clean_query}' ({len(results)} results) ==="]
            for i, r in enumerate(results, 1):
                lines.append(f"\n{i}. {r['title']}")
                lines.append(f"   {r['body']}")
                lines.append(f"   URL: {r['href']}")

            return "\n".join(lines)

        except Exception as e:
            logger.warning(f"DuckDuckGo search failed: {e}")
            return f"Web search failed: {e}"

    # -----------------------------------------------------------------------
    # READ WEBPAGE — Jina Reader API (free, clean markdown extraction)
    # Falls back to trafilatura if Jina fails.
    # This is how production AI agents (ChatGPT, Claude) read web content.
    # -----------------------------------------------------------------------

    def _tool_read_webpage(self, url: str) -> str:
        # Resolve Google News redirect URLs to actual article URLs
        if "news.google.com" in url:
            url = self._resolve_google_news_url(url)

        # Method 1: Jina Reader API (best quality, free, no key)
        try:
            jina_url = f"https://r.jina.ai/{url}"
            resp = httpx.get(
                jina_url,
                headers={
                    "Accept": "text/plain",
                    "X-No-Cache": "true",
                },
                timeout=20,
                follow_redirects=True,
            )
            if resp.status_code == 200 and len(resp.text) > 100:
                text = resp.text
                if len(text) > 5000:
                    text = text[:5000] + "\n\n[... truncated at 5000 chars ...]"
                return f"=== Article Content ===\n\n{text}"
        except Exception as e:
            logger.debug(f"Jina Reader failed for {url}: {e}")

        # Method 2: Fallback to trafilatura
        try:
            import trafilatura

            resp = httpx.get(
                url,
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"},
                timeout=15,
                follow_redirects=True,
            )
            resp.raise_for_status()

            text = trafilatura.extract(resp.text, include_comments=False, include_tables=True)
            if text and len(text) > 50:
                if len(text) > 5000:
                    text = text[:5000] + "\n\n[... truncated at 5000 chars ...]"
                return f"=== Article Content ===\n\n{text}"
        except Exception as e:
            logger.debug(f"Trafilatura failed for {url}: {e}")

        return f"Could not extract content from {url}."

    @staticmethod
    def _resolve_google_news_url(url: str) -> str:
        """Follow Google News redirect to get the actual article URL."""
        try:
            resp = httpx.head(
                url,
                follow_redirects=True,
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=10,
            )
            final_url = str(resp.url)
            if "news.google.com" not in final_url:
                return final_url
        except Exception:
            pass
        # If redirect fails, try extracting from the encoded URL
        try:
            resp = httpx.get(url, follow_redirects=True, timeout=10,
                           headers={"User-Agent": "Mozilla/5.0"})
            final_url = str(resp.url)
            if "news.google.com" not in final_url:
                return final_url
        except Exception:
            pass
        return url

    # -----------------------------------------------------------------------
    # SEC FILINGS — EDGAR API (free, no key needed)
    # -----------------------------------------------------------------------

    def _tool_get_sec_filings(self, ticker: str) -> str:
        ticker = ticker.upper()

        try:
            # Step 1: Look up CIK number from ticker
            resp = httpx.get(
                "https://www.sec.gov/cgi-bin/browse-edgar",
                params={"action": "getcompany", "company": ticker, "type": "",
                        "dateb": "", "owner": "include", "count": "10",
                        "search_text": "", "action": "getcompany", "CIK": ticker,
                        "output": "atom"},
                headers={"User-Agent": "Prism/0.1 research@prism.com"},
                timeout=15,
            )

            # Step 2: Try the JSON submissions endpoint
            # First get the CIK from the company tickers JSON
            tickers_resp = httpx.get(
                "https://www.sec.gov/files/company_tickers.json",
                headers={"User-Agent": "Prism/0.1 research@prism.com"},
                timeout=10,
            )
            cik = None
            if tickers_resp.status_code == 200:
                tickers_data = tickers_resp.json()
                for entry in tickers_data.values():
                    if entry.get("ticker", "").upper() == ticker:
                        cik = str(entry.get("cik_str", ""))
                        break

            if not cik:
                return f"Could not find SEC CIK number for {ticker}."

            # Step 3: Get recent filings
            cik_padded = cik.zfill(10)
            filings_resp = httpx.get(
                f"https://data.sec.gov/submissions/CIK{cik_padded}.json",
                headers={"User-Agent": "Prism/0.1 research@prism.com"},
                timeout=15,
            )

            if filings_resp.status_code != 200:
                return f"Could not fetch SEC filings for {ticker} (CIK: {cik})."

            data = filings_resp.json()
            recent = data.get("filings", {}).get("recent", {})
            forms = recent.get("form", [])
            dates = recent.get("filingDate", [])
            descriptions = recent.get("primaryDocDescription", [])
            accessions = recent.get("accessionNumber", [])

            if not forms:
                return f"No recent SEC filings found for {ticker}."

            # Filter to important filing types
            important_types = {"10-K", "10-Q", "8-K", "DEF 14A", "S-1", "4", "SC 13G", "SC 13D"}

            lines = [f"=== SEC Filings for {ticker} (CIK: {cik}) ==="]
            count = 0
            for i in range(min(len(forms), 50)):
                form_type = forms[i]
                if form_type not in important_types and count > 5:
                    continue
                filing_date = dates[i] if i < len(dates) else "N/A"
                desc = descriptions[i] if i < len(descriptions) else ""
                accession = accessions[i] if i < len(accessions) else ""

                filing_url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession.replace('-', '')}"
                lines.append(f"  [{filing_date}] {form_type}: {desc or 'N/A'}")
                count += 1
                if count >= 15:
                    break

            company_name = data.get("name", ticker)
            lines.insert(1, f"Company: {company_name}")

            return "\n".join(lines)

        except Exception as e:
            logger.warning(f"SEC EDGAR failed: {e}")
            return f"SEC filings lookup failed: {e}"

    # -----------------------------------------------------------------------
    # SUBMIT REPORT — handled by agent loop
    # -----------------------------------------------------------------------

    def _tool_submit_report(self, **kwargs) -> str:
        return "Report submitted."
