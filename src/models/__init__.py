"""Models module for time-series forecasting.

Layout (one file per architecture):
    config.py       shared ModelConfig
    lstm.py         LSTMForecaster
    gru.py          GRUForecaster
    transformer.py  TransformerForecaster + PositionalEncoding
    factory.py      MODEL_REGISTRY, create_model, count_parameters
    trainer.py      training loop / metrics
    forecasting.py  backward-compat facade (legacy import path)
"""

from src.models.config import ModelConfig
from src.models.factory import MODEL_REGISTRY, count_parameters, create_model
from src.models.gru import GRUForecaster
from src.models.lstm import LSTMForecaster
from src.models.transformer import TransformerForecaster
from src.models.trainer import (
    TrainingConfig,
    TrainingMetrics,
    ForecastingTrainer,
)

__all__ = [
    "ModelConfig",
    "LSTMForecaster",
    "GRUForecaster",
    "TransformerForecaster",
    "MODEL_REGISTRY",
    "create_model",
    "count_parameters",
    "TrainingConfig",
    "TrainingMetrics",
    "ForecastingTrainer",
]
