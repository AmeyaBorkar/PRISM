"""ML model registry — creates and manages model instances from config."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from prism.core.logging import get_logger
from prism.ml.base import BasePredictionModel

logger = get_logger("ml.registry")


class ModelRegistry:
    """Discovers, creates, and manages ML model instances."""

    def __init__(self, ml_config: dict[str, Any]):
        self._models: dict[str, BasePredictionModel] = {}
        self._load_models(ml_config)

    def _load_models(self, ml_config: dict[str, Any]) -> None:
        """Instantiate enabled models from config."""
        model_factories = {
            "lstm": self._create_lstm,
            "xgboost": self._create_xgboost,
            "prophet": self._create_prophet,
            "arima": self._create_arima,
        }

        for model_name, factory in model_factories.items():
            model_cfg = ml_config.get(model_name, {})
            if not model_cfg.get("enabled", True):
                logger.debug(f"Model {model_name} is disabled")
                continue
            try:
                model = factory(model_cfg)
                self._models[model_name] = model
                logger.debug(f"Registered model: {model_name}")
            except Exception as e:
                logger.warning(f"Could not create model {model_name}: {e}")

    def _create_lstm(self, cfg: dict) -> BasePredictionModel:
        from prism.ml.models.lstm_model import LSTMModel
        return LSTMModel(
            lookback_window=cfg.get("lookback_window", 60),
            epochs=cfg.get("epochs", 50),
            batch_size=cfg.get("batch_size", 32),
            units=cfg.get("units", [64, 32]),
            dropout=cfg.get("dropout", 0.2),
            learning_rate=cfg.get("learning_rate", 0.001),
        )

    def _create_xgboost(self, cfg: dict) -> BasePredictionModel:
        from prism.ml.models.xgboost_model import XGBoostModel
        return XGBoostModel(
            n_estimators=cfg.get("n_estimators", 200),
            max_depth=cfg.get("max_depth", 6),
            learning_rate=cfg.get("learning_rate", 0.1),
            features=cfg.get("features"),
        )

    def _create_prophet(self, cfg: dict) -> BasePredictionModel:
        from prism.ml.models.prophet_model import ProphetModel
        return ProphetModel(
            changepoint_prior_scale=cfg.get("changepoint_prior_scale", 0.05),
            seasonality_mode=cfg.get("seasonality_mode", "multiplicative"),
            yearly_seasonality=cfg.get("yearly_seasonality", True),
            weekly_seasonality=cfg.get("weekly_seasonality", True),
        )

    def _create_arima(self, cfg: dict) -> BasePredictionModel:
        from prism.ml.models.arima_model import ARIMAModel
        return ARIMAModel(
            order=tuple(cfg.get("order", [5, 1, 0])),
            seasonal_order=tuple(cfg.get("seasonal_order", [1, 1, 0, 5])),
        )

    def get_enabled_models(self) -> list[BasePredictionModel]:
        return list(self._models.values())

    def get_model(self, name: str) -> BasePredictionModel | None:
        return self._models.get(name)

    def load_all(self, models_dir: Path) -> None:
        """Load saved model artifacts from disk."""
        for name, model in self._models.items():
            model_path = models_dir / name
            if model_path.exists():
                try:
                    model.load(model_path)
                    logger.info(f"Loaded saved model: {name}")
                except Exception as e:
                    logger.warning(f"Could not load saved model {name}: {e}")

    def save_all(self, models_dir: Path) -> None:
        """Save all trained models to disk."""
        for name, model in self._models.items():
            if model.is_trained:
                try:
                    model.save(models_dir / name)
                    logger.info(f"Saved model: {name}")
                except Exception as e:
                    logger.warning(f"Could not save model {name}: {e}")
