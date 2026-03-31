"""Dynamic ReAct agent — uses OpenAI-compatible API (Cerebras, OpenAI, etc.)

The agent decides what to research, calls tools, observes results,
and iterates until it has enough information to write a report.
Works with any OpenAI-compatible provider (Cerebras, OpenAI, Anthropic).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from openai import OpenAI

from prism.agent.tools import TOOL_DEFINITIONS, AgentAction, ToolExecutor
from prism.cli.display import console
from prism.core.config import AppConfig
from prism.core.exceptions import AgentError
from prism.core.logging import get_logger
from prism.core.models import (
    AISynthesis,
    Confidence,
    Direction,
)

logger = get_logger("agent.analyst")

MAX_ITERATIONS = 25


@dataclass
class AgentResult:
    """Output from the agent's research session."""

    synthesis: AISynthesis
    actions: list[AgentAction] = field(default_factory=list)
    iterations: int = 0
    executor: ToolExecutor | None = None


def _convert_tools_to_openai(anthropic_tools: list[dict]) -> list[dict]:
    """Convert Anthropic tool format to OpenAI function-calling format."""
    openai_tools = []
    for tool in anthropic_tools:
        openai_tools.append({
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["input_schema"],
            },
        })
    return openai_tools


class AgentAnalyst:
    """Runs a dynamic ReAct loop with any OpenAI-compatible LLM provider."""

    def __init__(self, config: AppConfig):
        self.config = config
        self.client = self._build_client()
        self.tools = _convert_tools_to_openai(TOOL_DEFINITIONS)

    def _build_client(self) -> OpenAI:
        """Build the appropriate client based on provider config."""
        llm = self.config.llm
        provider = llm.provider.lower()

        if provider == "groq":
            api_key = self.config.api_keys.groq_api_key
            if not api_key:
                raise AgentError(
                    "GROQ_API_KEY not set. Add it to your .env file. "
                    "Get one free at https://console.groq.com"
                )
            return OpenAI(base_url="https://api.groq.com/openai/v1", api_key=api_key)

        elif provider == "cerebras":
            api_key = self.config.api_keys.cerebras_api_key
            if not api_key:
                raise AgentError("CEREBRAS_API_KEY not set.")
            return OpenAI(base_url=llm.base_url, api_key=api_key)

        elif provider == "gemini":
            api_key = self.config.api_keys.groq_api_key  # reuse env var or add GEMINI_API_KEY
            return OpenAI(
                base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                api_key=api_key,
            )

        else:
            # Generic OpenAI-compatible (anthropic, openai, etc.)
            # Tries base_url from config with any available key
            api_key = (
                self.config.api_keys.anthropic_api_key
                or self.config.api_keys.groq_api_key
                or self.config.api_keys.cerebras_api_key
                or "no-key"
            )
            return OpenAI(base_url=llm.base_url, api_key=api_key)

    def run(
        self,
        ticker: str,
        company_name: str,
        horizon_days: int = 30,
        on_event: callable | None = None,
    ) -> AgentResult:
        """Run the agent loop. Returns structured analysis.

        Args:
            on_event: Optional callback(event_type: str, data: dict) for streaming UI.
                      Event types: status, thinking, tool_start, tool_end, report, error, done
        """
        def emit(event_type: str, data: dict | None = None):
            if on_event:
                on_event(event_type, data or {})

        system_prompt = self._build_system_prompt(ticker, company_name, horizon_days)
        executor = ToolExecutor(self.config)
        model = self.config.llm.model

        messages: list[dict] = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    f"Analyze {ticker} ({company_name}) with a {horizon_days}-day "
                    f"prediction horizon. Research the company thoroughly — look at "
                    f"price action, news, fundamentals, technicals, and run ML models. "
                    f"Follow interesting leads. When done, call submit_report."
                ),
            },
        ]

        console.print()
        emit("status", {"message": f"Starting analysis of {ticker}..."})

        for iteration in range(1, MAX_ITERATIONS + 1):
            logger.debug(f"Agent iteration {iteration}")

            response = self._call_with_retry(model, messages, emit=emit)

            choice = response.choices[0]
            message = choice.message

            # Print any reasoning text the agent shared
            if message.content:
                display_text = message.content.strip()
                if display_text:
                    truncated = display_text[:200] + "..." if len(display_text) > 200 else display_text
                    console.print(f"  [dim italic]{truncated}[/dim italic]")
                    emit("thinking", {"text": display_text})

            # No tool calls = agent is done
            if not message.tool_calls:
                logger.info(f"Agent finished after {iteration} iterations (end_turn)")
                emit("status", {"message": "Agent finished"})
                return AgentResult(
                    synthesis=_synthesis_from_text(message.content or ""),
                    actions=executor.actions,
                    iterations=iteration,
                    executor=executor,
                )

            # Append assistant message (with tool calls)
            messages.append(_message_to_dict(message))

            # Execute each tool call
            for tool_call in message.tool_calls:
                func = tool_call.function

                # Check for submit_report — this ends the loop
                if func.name == "submit_report":
                    console.print(f"  [bold green]>> Submitting final report[/bold green]")
                    logger.info(f"Agent submitted report after {iteration} iterations")
                    try:
                        report_data = json.loads(func.arguments)
                    except json.JSONDecodeError:
                        report_data = {}
                    emit("status", {"message": "Compiling final report..."})
                    return AgentResult(
                        synthesis=_synthesis_from_dict(report_data),
                        actions=executor.actions,
                        iterations=iteration,
                        executor=executor,
                    )

                # Parse arguments
                try:
                    tool_input = json.loads(func.arguments) if func.arguments else {}
                except json.JSONDecodeError:
                    tool_input = {}

                # Print + emit tool call
                input_summary = _summarize_input(tool_input)
                console.print(f"  [cyan]>> {func.name}[/cyan][dim]({input_summary})[/dim]")
                emit("tool_start", {"name": func.name, "input": tool_input})

                # Execute the tool
                result = executor.execute(func.name, tool_input)

                first_line = result.split("\n")[0] if result else ""
                console.print(f"     [dim]{first_line}[/dim]")
                emit("tool_end", {"name": func.name, "result": result[:800]})

                # Append tool result
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                })

        # Max iterations reached
        logger.warning(f"Agent hit max iterations ({MAX_ITERATIONS})")
        console.print(f"  [yellow]Max iterations reached, requesting final report...[/yellow]")
        emit("status", {"message": "Wrapping up analysis..."})

        messages.append({
            "role": "user",
            "content": "You've done enough research. Please call submit_report now with your analysis.",
        })

        try:
            response = self._call_with_retry(model, messages, emit=emit)
            message = response.choices[0].message
            if message.tool_calls:
                for tc in message.tool_calls:
                    if tc.function.name == "submit_report":
                        report_data = json.loads(tc.function.arguments)
                        return AgentResult(
                            synthesis=_synthesis_from_dict(report_data),
                            actions=executor.actions,
                            iterations=MAX_ITERATIONS + 1,
                            executor=executor,
                        )
        except Exception:
            pass

        # Fallback
        return AgentResult(
            synthesis=AISynthesis(
                executive_summary="Analysis incomplete — agent reached maximum iterations.",
                company_analysis="", news_impact="", technical_view="",
                ml_model_assessment="", historical_parallels="",
                risk_factors=["Analysis incomplete"],
                overall_outlook=Direction.NEUTRAL, confidence=Confidence.LOW,
                key_drivers=["Insufficient analysis"],
                reasoning_chain="Agent reached maximum iterations.",
            ),
            actions=executor.actions,
            iterations=MAX_ITERATIONS + 1,
            executor=executor,
        )

    def _call_with_retry(self, model: str, messages: list[dict], emit=None, max_retries: int = 4):
        """Call the LLM API with retry on rate limits (429)."""
        import time
        for attempt in range(max_retries):
            try:
                return self.client.chat.completions.create(
                    model=model,
                    messages=messages,
                    tools=self.tools,
                    max_tokens=self.config.llm.max_tokens,
                )
            except Exception as e:
                error_str = str(e)
                if "429" in error_str or "rate" in error_str.lower() or "too_many" in error_str.lower() or "queue" in error_str.lower():
                    wait = 8 * (attempt + 1)
                    msg = f"Rate limited, retrying in {wait}s... ({attempt + 1}/{max_retries})"
                    console.print(f"  [yellow]{msg}[/yellow]")
                    if emit:
                        emit("status", {"message": msg})
                    time.sleep(wait)
                    continue
                raise AgentError(f"LLM API error: {e}")
        raise AgentError("Rate limit exceeded after retries. Try again in a minute.")

    def _build_system_prompt(
        self, ticker: str, company_name: str, horizon_days: int,
    ) -> str:
        custom_prompt = self.config.system_prompt or ""

        return f"""{custom_prompt}

You are a senior equity research analyst with 20 years of experience at a top investment bank.
You have access to tools that let you research stocks in real time — price data, news, technical
analysis, ML prediction models, web search, and more.

YOUR TARGET: Analyze {ticker} ({company_name}) with a {horizon_days}-day prediction horizon.

HOW TO WORK:
- Research like a real analyst. Start by understanding the business and recent price action.
- Follow interesting leads. If you find surprising news, dig deeper. If the price moved
  unusually, investigate why. If ML models disagree, look for a tiebreaker.
- You are NOT limited to a fixed sequence. Call whatever tools you need, in whatever order
  makes sense based on what you discover.
- Compare with sector/market performance when a move could be systematic vs stock-specific.
- Run ML models to get a quantitative view, but apply your own judgment to their outputs.
- When you have enough information to form a well-supported thesis, call submit_report.

GUIDELINES:
- Be specific: cite actual numbers, dates, and data points from your research.
- Be honest about uncertainty — never claim certainty about future prices.
- Identify the 2-3 most important factors driving your outlook.
- Call out risks and what would change your thesis.
- A typical thorough analysis uses 8-15 tool calls. Don't under-research, but don't
  go in circles either.
- Always call get_stock_price first to ground your analysis in the actual price data.

When you have completed your research and formed your thesis, call the submit_report tool
with your structured analysis. Do NOT just write text — you MUST call submit_report."""


def _message_to_dict(message) -> dict:
    """Convert an OpenAI ChatCompletionMessage to a serializable dict."""
    d: dict = {"role": "assistant"}
    if message.content:
        d["content"] = message.content
    if message.tool_calls:
        d["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                },
            }
            for tc in message.tool_calls
        ]
    return d


def _ensure_list(val: Any) -> list:
    """Coerce a value to a list — handles string-encoded lists from weaker LLMs."""
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        val = val.strip()
        if val.startswith("["):
            try:
                parsed = json.loads(val)
                if isinstance(parsed, list):
                    return parsed
            except json.JSONDecodeError:
                pass
            # Try ast.literal_eval for Python-style lists
            try:
                import ast
                parsed = ast.literal_eval(val)
                if isinstance(parsed, list):
                    return parsed
            except (ValueError, SyntaxError):
                pass
        return [val] if val else []
    return []


def _synthesis_from_dict(data: dict) -> AISynthesis:
    outlook_str = str(data.get("overall_outlook", "neutral")).lower()
    outlook = (
        Direction.BULLISH if "bull" in outlook_str
        else Direction.BEARISH if "bear" in outlook_str
        else Direction.NEUTRAL
    )
    conf_str = str(data.get("confidence", "low")).lower()
    confidence = (
        Confidence.HIGH if "high" in conf_str
        else Confidence.MEDIUM if "med" in conf_str
        else Confidence.LOW
    )
    return AISynthesis(
        executive_summary=str(data.get("executive_summary", "")),
        company_analysis=str(data.get("company_analysis", "")),
        news_impact=str(data.get("news_impact", "")),
        technical_view=str(data.get("technical_view", "")),
        ml_model_assessment=str(data.get("ml_model_assessment", "")),
        historical_parallels=str(data.get("historical_parallels", "")),
        risk_factors=_ensure_list(data.get("risk_factors", [])),
        overall_outlook=outlook,
        confidence=confidence,
        key_drivers=_ensure_list(data.get("key_drivers", [])),
        reasoning_chain=str(data.get("reasoning_chain", "")),
    )


def _synthesis_from_text(text: str) -> AISynthesis:
    return AISynthesis(
        executive_summary=text[:500] if text else "No analysis produced.",
        company_analysis="", news_impact="", technical_view="",
        ml_model_assessment="", historical_parallels="",
        risk_factors=["Agent did not produce structured report"],
        overall_outlook=Direction.NEUTRAL, confidence=Confidence.LOW,
        key_drivers=["See raw analysis"],
        reasoning_chain=text or "",
    )


def _summarize_input(tool_input: dict) -> str:
    parts = []
    for k, v in tool_input.items():
        if isinstance(v, str) and len(v) > 30:
            v = v[:30] + "..."
        parts.append(f"{k}={v}")
    return ", ".join(parts)
