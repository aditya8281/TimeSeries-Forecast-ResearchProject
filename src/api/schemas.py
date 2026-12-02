"""Pydantic schemas for API requests and responses."""

from typing import Literal, Optional
from pydantic import BaseModel, Field, ConfigDict
import numpy as np


class GenerationRequest(BaseModel):
    """Request for synthetic data generation."""
    model_config = ConfigDict(protected_namespaces=())

    num_channels: int = Field(default=3, ge=1, le=10, description="Number of channels")
    num_timesteps: int = Field(default=400, ge=50, le=5000, description="Number of time steps")
    noise_level: float = Field(default=0.1, ge=0.0, le=1.0, description="Noise standard deviation")
    trend_strength: float = Field(default=0.01, ge=0.0, le=0.5, description="Trend strength")
    seasonality_period: int = Field(default=50, ge=5, le=500, description="Seasonality period")
    seasonality_strength: float = Field(default=0.5, ge=0.0, le=2.0, description="Seasonality strength")
    pattern: Literal["sinusoidal", "random_walk", "ar", "mixed"] = Field(default="mixed", description="Pattern type")
    seed: Optional[int] = Field(default=None, description="Random seed for reproducibility")


class GenerationResponse(BaseModel):
    """Response with generated data."""
    model_config = ConfigDict(protected_namespaces=())

    data: list[list[float]] = Field(description="Generated data as list of lists (timesteps x channels)")
    shape: list[int] = Field(description="Data shape [timesteps, channels]")
    config: GenerationRequest = Field(description="Generation configuration used")


class PreprocessingConfigRequest(BaseModel):
    """Request for preprocessing configuration."""
    model_config = ConfigDict(protected_namespaces=())

    scaler_type: Literal["standard", "minmax", "robust", "none", "differencing"] = Field(default="standard")
    sequence_length: int = Field(default=50, ge=10, le=500)
    forecast_horizon: int = Field(default=20, ge=1, le=200)
    train_split: float = Field(default=0.8, ge=0.5, le=0.95)
    val_split: float = Field(default=0.1, ge=0.05, le=0.3)
    stride: int = Field(default=1, ge=1, le=10)
    augment_train: bool = Field(default=False, description="Apply noise augmentation to training data")
    noise_std: float = Field(default=0.01, ge=0.0, le=0.1, description="Noise std for augmentation")


class ModelConfigRequest(BaseModel):
    """Request for model configuration."""
    model_config = ConfigDict(protected_namespaces=())

    model_type: Literal["lstm", "gru", "transformer", "lstm_attn", "gru_attn"] = Field(default="lstm")
    hidden_size: int = Field(default=128, ge=16, le=1024)
    num_layers: int = Field(default=3, ge=1, le=8)
    dropout: float = Field(default=0.2, ge=0.0, le=0.5)
    learning_rate: float = Field(default=0.001, ge=1e-5, le=0.1)
    batch_size: int = Field(default=32, ge=8, le=512)
    epochs: int = Field(default=100, ge=1, le=1000)
    weight_decay: float = Field(default=1e-4, ge=0.0, le=0.1)
    scheduler: Literal["cosine", "plateau", "onecycle", "none"] = Field(default="plateau")
    gradient_clip: float = Field(default=1.0, ge=0.0, le=10.0)
    patience: int = Field(default=15, ge=1, le=50)
    min_delta: float = Field(default=1e-5, ge=1e-8, le=1e-2)
    
    # Common model improvements
    use_layer_norm: bool = Field(default=True, description="Use layer normalization")
    use_residual: bool = Field(default=True, description="Use residual connections")
    bidirectional: bool = Field(default=False, description="Use bidirectional RNN")
    activation: Literal["relu", "gelu", "tanh", "silu"] = Field(default="gelu", description="Activation function")
    attention_type: Literal["none", "self", "cross", "multi_scale"] = Field(default="self", description="Attention type")
    output_head_type: Literal["linear", "mlp", "residual"] = Field(default="mlp", description="Output head type")
    output_head_layers: int = Field(default=2, ge=1, le=4, description="Output head layers")
    output_head_hidden: int = Field(default=256, ge=64, le=1024, description="Output head hidden size")
    
    # Transformer specific
    nhead: int = Field(default=8, ge=1, le=16)
    dim_feedforward: int = Field(default=512, ge=64, le=4096)
    transformer_layers: int = Field(default=4, ge=1, le=12)
    transformer_dropout: float = Field(default=0.1, ge=0.0, le=0.5)
    use_transformer_decoder: bool = Field(default=True, description="Use decoder for autoregressive forecasting")
    learnable_pos_enc: bool = Field(default=False, description="Learnable positional encoding")


class ForecastRequest(BaseModel):
    """Request for training and forecasting."""
    model_config = ConfigDict(protected_namespaces=())

    data: list[list[float]] = Field(description="Input data as list of lists (timesteps x channels)")
    preprocessing: Optional[PreprocessingConfigRequest] = Field(default=None)
    model: Optional[ModelConfigRequest] = Field(default=None)
    forecast_steps: int = Field(default=20, ge=1, le=200, description="Additional future steps to forecast")


class MetricsResponse(BaseModel):
    """Training metrics."""
    model_config = ConfigDict(protected_namespaces=())

    train_loss: list[float]
    val_loss: list[float]
    train_mae: list[float]
    val_mae: list[float]
    train_rmse: list[float]
    val_rmse: list[float]
    learning_rates: list[float]
    epoch_times: list[float]
    best_epoch: int
    best_val_loss: float


class ForecastResponse(BaseModel):
    """Response with forecast results."""
    model_config = ConfigDict(protected_namespaces=())

    predictions: list[list[list[float]]] = Field(description="Test predictions [samples, horizon, channels]")
    targets: list[list[list[float]]] = Field(description="Test targets [samples, horizon, channels]")
    future_forecast: list[list[float]] = Field(description="Future forecast [steps, channels]")
    metrics: MetricsResponse
    device_info: dict
    model_info: dict


class HealthResponse(BaseModel):
    """Health check response."""
    model_config = ConfigDict(protected_namespaces=())

    status: str = "healthy"
    device: str
    device_info: dict


class DeviceResponse(BaseModel):
    """Device info response."""
    model_config = ConfigDict(protected_namespaces=())

    device_type: str
    device_name: Optional[str] = None
    cuda_available: bool
    pytorch_version: str