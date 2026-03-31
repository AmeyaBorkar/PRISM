"""Chart generation for reports."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from prism.core.models import AnalystReport, EnsemblePrediction, PriceData


def generate_price_chart(price_data: PriceData, output_path: Path) -> Path:
    """Generate a price chart with volume and save to file."""
    df = price_data.to_dataframe()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), height_ratios=[3, 1],
                                    sharex=True, gridspec_kw={"hspace": 0.1})

    # Price chart
    ax1.plot(df.index, df["close"], color="#2196F3", linewidth=1.5, label="Close")

    # Add moving averages if enough data
    if len(df) >= 20:
        sma20 = df["close"].rolling(20).mean()
        ax1.plot(df.index, sma20, color="#FF9800", linewidth=1, alpha=0.7, label="SMA 20")
    if len(df) >= 50:
        sma50 = df["close"].rolling(50).mean()
        ax1.plot(df.index, sma50, color="#4CAF50", linewidth=1, alpha=0.7, label="SMA 50")

    ax1.set_ylabel("Price ($)")
    ax1.set_title(f"{price_data.ticker} — Price History")
    ax1.legend(loc="upper left", fontsize=9)
    ax1.grid(True, alpha=0.3)

    # Volume chart
    colors = ["#4CAF50" if c >= o else "#F44336"
              for c, o in zip(df["close"], df["open"])]
    ax2.bar(df.index, df["volume"], color=colors, alpha=0.6, width=1)
    ax2.set_ylabel("Volume")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return output_path


def generate_prediction_chart(
    ensemble: EnsemblePrediction,
    output_path: Path,
) -> Path:
    """Generate a chart showing individual model predictions."""
    fig, ax = plt.subplots(figsize=(10, 5))

    models = [p.model_name for p in ensemble.individual_predictions]
    changes = [p.predicted_change_pct for p in ensemble.individual_predictions]
    confidences = [p.confidence for p in ensemble.individual_predictions]
    colors = ["#4CAF50" if c > 0 else "#F44336" for c in changes]

    bars = ax.barh(models, changes, color=colors, alpha=0.7, height=0.5)

    # Add confidence labels
    for bar, conf in zip(bars, confidences):
        width = bar.get_width()
        x_pos = width + 0.2 if width >= 0 else width - 0.2
        ha = "left" if width >= 0 else "right"
        ax.text(x_pos, bar.get_y() + bar.get_height() / 2,
                f"{conf:.0%}", va="center", ha=ha, fontsize=9, color="#666")

    # Ensemble line
    ax.axvline(x=ensemble.weighted_predicted_change_pct,
               color="#2196F3", linestyle="--", linewidth=2, label="Ensemble")

    ax.axvline(x=0, color="black", linewidth=0.5)
    ax.set_xlabel("Predicted Change (%)")
    ax.set_title("Model Predictions Comparison")
    ax.legend()
    ax.grid(True, axis="x", alpha=0.3)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return output_path
