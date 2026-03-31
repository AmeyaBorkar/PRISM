"""Abstract base class for all ML prediction models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd

from prism.core.models import MLPrediction


class BasePredictionModel(ABC):
    """Every ML model must implement this interface."""

    name: str = ""
    is_trained: bool = False

    @abstractmethod
    def train(self, df: pd.DataFrame, target_col: str = "close") -> dict:
        """Train the model on historical data. Returns metrics dict."""
        ...

    @abstractmethod
    def predict(self, df: pd.DataFrame, horizon_days: int = 30) -> MLPrediction:
        """Generate a prediction. Returns MLPrediction."""
        ...

    @abstractmethod
    def save(self, path: Path) -> None:
        """Persist model artifacts to disk."""
        ...

    @abstractmethod
    def load(self, path: Path) -> None:
        """Load model artifacts from disk."""
        ...
