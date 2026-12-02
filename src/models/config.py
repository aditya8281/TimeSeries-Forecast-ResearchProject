"""Shared configuration for all forecasting models."""

from dataclasses import dataclass, field
from typing import Literal


@dataclass
class ModelConfig:
    """
    Configuration for forecasting models.

    Shared across every architecture so the API/UI can pass a single object
    regardless of model type. Architecture-specific fields are ignored by
    models that do not use them (e.g. ``nhead`` only affects the transformer).

    To add a new architecture: create ``src/models/<name>.py``, then register
    it in ``src/models/factory.py`` (``MODEL_REGISTRY``).
    """

    model_type: Literal["lstm", "gru", "transformer", "lstm_attn", "gru_attn"] = "lstm"
    input_size: int = 3  # Number of channels
    hidden_size: int = 128
    num_layers: int = 3
    dropout: float = 0.2
    forecast_horizon: int = 20
    
    # Common improvements
    use_layer_norm: bool = True
    use_residual: bool = True
    bidirectional: bool = False
    activation: Literal["relu", "gelu", "tanh", "silu"] = "gelu"
    
    # Transformer specific
    nhead: int = 8
    dim_feedforward: int = 512
    transformer_layers: int = 4
    transformer_dropout: float = 0.1
    use_transformer_decoder: bool = True
    learnable_pos_enc: bool = False
    
    # Attention variants
    attention_type: Literal["none", "self", "cross", "multi_scale"] = "self"
    
    # Output head
    output_head_type: Literal["linear", "mlp", "residual"] = "mlp"
    output_head_layers: int = 2
    output_head_hidden: int = 256