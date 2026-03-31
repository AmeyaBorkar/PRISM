"""FastAPI web app with SSE streaming for real-time agent visualization."""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path

from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from prism.core.config import load_config
from prism.core.logging import get_logger
from prism.data.sources.price_history import resolve_ticker
from prism.reporting.generator import ReportGenerator

logger = get_logger("web")

app = FastAPI(title="Prism", version="0.1.0")

STATIC_DIR = Path(__file__).parent / "static"


@app.get("/", response_class=HTMLResponse)
async def index():
    """Serve the main UI."""
    html_path = STATIC_DIR / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/analyze")
async def analyze(company: str = Query(..., description="Company name or ticker")):
    """SSE endpoint — streams agent events in real time."""

    queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_event_loop()

    def on_event(event_type: str, data: dict):
        """Thread-safe callback: push events from the sync agent into the async queue."""
        loop.call_soon_threadsafe(queue.put_nowait, {"type": event_type, "data": data})

    def run_agent():
        """Runs the agent in a background thread (it's synchronous)."""
        from dotenv import load_dotenv
        load_dotenv()

        try:
            config = load_config()

            # Resolve ticker
            on_event("status", {"message": f"Resolving ticker for '{company}'..."})
            try:
                ticker, company_name = resolve_ticker(company)
            except Exception as e:
                on_event("error", {"message": f"Could not resolve '{company}': {e}"})
                on_event("done", {})
                return

            on_event("status", {"message": f"Resolved to {ticker} ({company_name})"})

            # Run agent
            from prism.agent.analyst import AgentAnalyst
            agent = AgentAnalyst(config)
            result = agent.run(ticker, company_name, horizon_days=30, on_event=on_event)

            # Build report
            from prism.pipeline.orchestrator import PipelineOrchestrator
            orchestrator = PipelineOrchestrator(config)
            report = orchestrator._build_report(ticker, company_name, result)

            # Render markdown
            generator = ReportGenerator(config)
            markdown = generator.render(report, format="markdown")

            on_event("report", {
                "markdown": markdown,
                "outlook": report.overall_outlook.value,
                "confidence": report.confidence.value,
                "ticker": ticker,
                "company_name": company_name,
                "iterations": result.iterations,
                "tool_calls": len(result.actions),
            })

        except Exception as e:
            logger.error(f"Agent error: {e}")
            on_event("error", {"message": str(e)})

        finally:
            on_event("done", {})

    # Start agent in background thread
    thread = threading.Thread(target=run_agent, daemon=True)
    thread.start()

    async def event_stream():
        while True:
            event = await queue.get()
            yield f"data: {json.dumps(event)}\n\n"
            if event["type"] == "done":
                break

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
