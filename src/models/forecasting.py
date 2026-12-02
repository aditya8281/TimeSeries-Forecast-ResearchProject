"""Backward-compatible facade — the implementations now live in dedicated files:

- ``src/models/config.py``       ModelConfig
- ``src/models/lstm.py``         LSTMForecaster
- ``src/models/gru.py``          GRUForecaster
- ``src/models/transformer.py``  TransformerForecaster, PositionalEncoding
- ``src/models/factory.py``      create_model, count_parameters, MODEL_REGISTRY

New code should import from those modules directly; this module only exists so
existing ``from src.models.forecasting import ...`` statements keep working.
"""

from src.models.config import ModelConfig
from src.models.factory import MODEL_REGISTRY, count_parameters, create_model
from src.models.gru import GRUForecaster
from src.models.lstm import LSTMForecaster
from src.models.transformer import PositionalEncoding, TransformerForecaster

__all__ = [
    "ModelConfig",
    "LSTMForecaster",
    "GRUForecaster",
    "TransformerForecaster",
    "PositionalEncoding",
    "MODEL_REGISTRY",
    "create_model",
    "count_parameters",
]
