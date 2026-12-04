"""Configuration settings for the time-series forecasting application."""

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Server settings
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "info"

    # Device settings - supports auto, cuda, mps (Apple Silicon), cpu
    device: Literal["auto", "cuda", "mps", "cpu"] = "auto"

    # Default model settings
    default_model_type: Literal["lstm", "gru", "transformer"] = "lstm"
    default_hidden_size: int = 64
    default_num_layers: int = 2
    default_dropout: float = 0.2
    default_learning_rate: float = 0.001
    default_batch_size: int = 32
    default_epochs: int = 50
    default_sequence_length: int = 50
    default_forecast_horizon: int = 20
    default_train_split: float = 0.8

    # Data generation defaults
    default_num_channels: int = 3
    default_num_timesteps: int = 400
    default_noise_level: float = 0.1
    default_trend_strength: float = 0.01
    default_seasonality_period: int = 50
    default_seasonality_strength: float = 0.5

    # Visualization settings
    plot_height: int = 500
    plot_width: int = 900


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()