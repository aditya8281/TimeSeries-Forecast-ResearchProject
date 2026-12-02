"""Model factory: registry + construction helpers.

To add a new forecasting architecture:
  1. create ``src/models/<name>.py`` with a ``nn.Module`` class whose
     ``__init__(self, config: ModelConfig)`` and
     ``forward(x: (batch, seq_len, input_size)) -> (batch, horizon, input_size)``
     follow the existing models,
  2. add one entry to ``MODEL_REGISTRY`` below.
"""

import logging

import torch
import torch.nn as nn

from src.models.config import ModelConfig
from src.models.gru import GRUForecaster
from src.models.lstm import LSTMForecaster
from src.models.transformer import TransformerForecaster

logger = logging.getLogger(__name__)

# Registry: model_type string → model class.
MODEL_REGISTRY: dict[str, type[nn.Module]] = {
    "lstm": LSTMForecaster,
    "gru": GRUForecaster,
    "transformer": TransformerForecaster,
    "lstm_attn": LSTMForecaster,  # LSTM with attention
    "gru_attn": GRUForecaster,    # GRU with attention
}


def create_model(config: ModelConfig, device: torch.device) -> nn.Module:
    """Factory function to create a forecasting model from ``MODEL_REGISTRY``."""
    if config.model_type not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model type: {config.model_type}. "
            f"Choose from {list(MODEL_REGISTRY.keys())}"
        )

    model = MODEL_REGISTRY[config.model_type](config).to(device)
    logger.info(
        "Created %s model with %d parameters",
        config.model_type,
        sum(p.numel() for p in model.parameters()),
    )
    return model


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)