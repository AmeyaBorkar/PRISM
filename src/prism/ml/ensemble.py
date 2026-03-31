"""Ensemble prediction — combines outputs from multiple ML models."""

from __future__ import annotations

import pandas as pd

from prism.core.config import EnsembleConfig
from prism.core.exceptions import InsufficientDataError
from prism.core.logging import get_logger
from prism.core.models import Direction, EnsemblePrediction, MLPrediction
from prism.ml.base import BasePredictionModel

logger = get_logger("ml.ensemble")


class EnsemblePredictor:
    """Runs all enabled ML models and combines their predictions."""

    def __init__(self, config: EnsembleConfig, models: list[BasePredictionModel]):
        self.config = config
        self.models = models

    def predict(self, df: pd.DataFrame, horizon_days: int = 30) -> EnsemblePrediction:
        """Run all models and combine results."""
        predictions: list[MLPrediction] = []

        for model in self.models:
            try:
                logger.info(f"Running {model.name}...")
                pred = model.predict(df, horizon_days)
                predictions.append(pred)
                logger.info(
                    f"  {model.name}: {pred.direction.value} "
                    f"({pred.confidence:.0%} conf, {pred.predicted_change_pct:+.2f}%)"
                )
            except Exception as e:
                logger.warning(f"Model {model.name} failed: {e}")

        if not predictions:
            raise InsufficientDataError("All ML models failed to produce predictions")

        return self._combine(predictions)

    def _combine(self, predictions: list[MLPrediction]) -> EnsemblePrediction:
        method = self.config.method
        if method == "voting":
            return self._majority_voting(predictions)
        elif method == "stacking":
            return self._weighted_average(predictions)  # Simplified stacking
        else:
            return self._weighted_average(predictions)

    def _weighted_average(self, predictions: list[MLPrediction]) -> EnsemblePrediction:
        """Weighted average of predictions."""
        weights = self.config.weights
        total_weight = sum(weights.get(p.model_name, 0.1) for p in predictions)

        if total_weight == 0:
            total_weight = len(predictions)
            weights = {p.model_name: 1.0 for p in predictions}

        # Weighted change
        weighted_change = sum(
            p.predicted_change_pct * weights.get(p.model_name, 0.1) / total_weight
            for p in predictions
        )

        # Consensus direction
        if weighted_change > 1.0:
            direction = Direction.BULLISH
        elif weighted_change < -1.0:
            direction = Direction.BEARISH
        else:
            direction = Direction.NEUTRAL

        # Agreement ratio
        agreeing = sum(1 for p in predictions if p.direction == direction)
        agreement_ratio = agreeing / len(predictions)

        # Confidence: weighted average modulated by agreement
        weighted_conf = sum(
            p.confidence * weights.get(p.model_name, 0.1) / total_weight
            for p in predictions
        )
        consensus_confidence = weighted_conf * (0.5 + 0.5 * agreement_ratio)

        return EnsemblePrediction(
            individual_predictions=predictions,
            consensus_direction=direction,
            consensus_confidence=round(min(consensus_confidence, 1.0), 3),
            weighted_predicted_change_pct=round(weighted_change, 2),
            agreement_ratio=round(agreement_ratio, 3),
        )

    def _majority_voting(self, predictions: list[MLPrediction]) -> EnsemblePrediction:
        """Simple majority vote on direction."""
        votes = {"bullish": 0, "bearish": 0, "neutral": 0}
        for p in predictions:
            votes[p.direction.value] += 1

        winner = max(votes, key=votes.get)  # type: ignore[arg-type]
        direction = Direction(winner)
        agreement_ratio = votes[winner] / len(predictions)

        weighted_change = sum(p.predicted_change_pct for p in predictions) / len(predictions)
        avg_conf = sum(p.confidence for p in predictions) / len(predictions)

        return EnsemblePrediction(
            individual_predictions=predictions,
            consensus_direction=direction,
            consensus_confidence=round(avg_conf * agreement_ratio, 3),
            weighted_predicted_change_pct=round(weighted_change, 2),
            agreement_ratio=round(agreement_ratio, 3),
        )
