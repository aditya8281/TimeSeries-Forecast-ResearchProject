"""Tests for the time-series forecasting application."""

import numpy as np
import pytest
import torch

from src.data import (
    GenerationConfig,
    generate_synthetic_data,
    PreprocessingConfig,
    prepare_data,
    create_sequences,
)
from src.models import ModelConfig, create_model
from src.utils import get_device


def test_device_detection():
    """Test device detection works."""
    device = get_device()
    assert device.type in ("cuda", "cpu")
    print(f"Device: {device}")


def test_synthetic_data_generation():
    """Test synthetic data generation."""
    config = GenerationConfig(
        num_channels=3,
        num_timesteps=100,
        noise_level=0.1,
        trend_strength=0.01,
        seasonality_period=20,
        seasonality_strength=0.5,
        pattern="mixed",
        seed=42,
    )
    data = generate_synthetic_data(config)

    assert data.shape == (100, 3)
    assert not np.isnan(data).any()
    assert np.isfinite(data).all()


def test_different_patterns():
    """Test different generation patterns."""
    for pattern in ["sinusoidal", "random_walk", "ar", "mixed"]:
        config = GenerationConfig(
            num_channels=2,
            num_timesteps=50,
            pattern=pattern,
            seed=42,
        )
        data = generate_synthetic_data(config)
        assert data.shape == (50, 2)
        assert not np.isnan(data).any()


def test_create_sequences():
    """Test sequence creation."""
    data = np.random.randn(100, 3).astype(np.float32)
    X, y = create_sequences(data, sequence_length=20, forecast_horizon=5)

    assert X.shape == (76, 20, 3)  # (100 - 20 - 5) + 1 = 76
    assert y.shape == (76, 5, 3)


def test_preprocessing_pipeline():
    """Test full preprocessing pipeline."""
    data = np.random.randn(200, 3).astype(np.float32)

    config = PreprocessingConfig(
        scaler_type="standard",
        sequence_length=30,
        forecast_horizon=10,
        train_split=0.8,
    )

    result = prepare_data(data, config)

    assert "X_train" in result
    assert "y_train" in result
    assert "X_val" in result
    assert "y_val" in result
    assert "X_test" in result
    assert "y_test" in result
    assert "scaler" in result

    # Check shapes
    n_train = result["X_train"].shape[0]
    n_val = result["X_val"].shape[0]
    n_test = result["X_test"].shape[0]
    total = n_train + n_val + n_test
    expected = 200 - 30 - 10 + 1  # 161
    assert total == expected


def test_model_creation():
    """Test model creation for all types."""
    device = get_device()

    for model_type in ["lstm", "gru", "transformer"]:
        config = ModelConfig(
            model_type=model_type,
            input_size=3,
            hidden_size=32,
            num_layers=2,
            dropout=0.1,
            forecast_horizon=10,
        )
        model = create_model(config, device)
        assert model is not None

        # Test forward pass
        x = torch.randn(4, 20, 3).to(device)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (4, 10, 3)


def test_transformer_specific():
    """Test transformer specific config."""
    device = get_device()

    config = ModelConfig(
        model_type="transformer",
        input_size=3,
        hidden_size=64,
        nhead=4,
        dim_feedforward=128,
        transformer_layers=2,
        forecast_horizon=5,
    )
    model = create_model(config, device)

    x = torch.randn(2, 15, 3).to(device)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 5, 3)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])