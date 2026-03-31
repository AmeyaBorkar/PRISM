"""Historical event-impact analysis — correlates past events with price movements."""

from __future__ import annotations

from datetime import timedelta

import pandas as pd

from prism.core.logging import get_logger
from prism.core.models import HistoricalEvent, PriceData

logger = get_logger("analysis.historical")


def analyze_event_impact(
    events: list[HistoricalEvent],
    price_data: PriceData,
    impact_window_days: int = 5,
) -> list[HistoricalEvent]:
    """Calculate the price impact of each historical event.

    For each event, measures the price change in the days following it.
    """
    if not events or not price_data.dates:
        return events

    df = price_data.to_dataframe()

    enriched: list[HistoricalEvent] = []
    for event in events:
        event_date = pd.Timestamp(event.date)

        # Find the closest trading day on or after the event
        mask = df.index >= event_date
        if not mask.any():
            enriched.append(event)
            continue

        start_idx = df.index[mask][0]
        start_price = df.loc[start_idx, "close"]

        # Find price at end of impact window
        end_date = event_date + timedelta(days=impact_window_days)
        end_mask = df.index <= end_date
        if not end_mask.any():
            enriched.append(event)
            continue

        end_idx = df.index[end_mask][-1]
        end_price = df.loc[end_idx, "close"]

        if start_price > 0:
            impact_pct = ((end_price - start_price) / start_price) * 100
            event.price_impact_pct = round(impact_pct, 2)

        enriched.append(event)

    logger.info(f"Computed impact for {len(enriched)} events")
    return enriched


def categorize_events(events: list[HistoricalEvent]) -> dict[str, list[HistoricalEvent]]:
    """Group events by type."""
    categories: dict[str, list[HistoricalEvent]] = {}
    for event in events:
        categories.setdefault(event.event_type, []).append(event)
    return categories


def average_impact_by_type(events: list[HistoricalEvent]) -> dict[str, float]:
    """Calculate average price impact per event type."""
    categories = categorize_events(events)
    averages: dict[str, float] = {}
    for event_type, type_events in categories.items():
        impacts = [e.price_impact_pct for e in type_events if e.price_impact_pct is not None]
        if impacts:
            averages[event_type] = round(sum(impacts) / len(impacts), 2)
    return averages
