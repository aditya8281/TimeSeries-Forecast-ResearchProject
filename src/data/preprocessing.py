"""Data preprocessing utilities for time-series forecasting."""

import logging
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler

logger = logging.getLogger(__name__)


@dataclass
class PreprocessingConfig:
    """Configuration for data preprocessing."""
    scaler_type: Literal["standard", "minmax", "robust", "none", "differencing"] = "standard"
    sequence_length: int = 50
    forecast_horizon: int = 20
    train_split: float = 0.8
    val_split: float = 0.1  # From training data
    stride: int = 1


class TimeSeriesScaler:
    """Scaler for time-series data that fits per channel."""

    def __init__(self, scaler_type: Literal["standard", "minmax", "robust"] = "standard"):
        self.scaler_type = scaler_type
        self.scalers: list = []
        self._fitted = False

    def _create_scaler(self):
        """Create a new scaler instance based on type."""
        if self.scaler_type == "standard":
            return StandardScaler()
        elif self.scaler_type == "minmax":
            return MinMaxScaler(feature_range=(-1, 1))
        elif self.scaler_type == "robust":
            return RobustScaler()
        else:
            raise ValueError(f"Unknown scaler type: {self.scaler_type}")

    def fit(self, data: np.ndarray) -> "TimeSeriesScaler":
        """Fit scalers for each channel."""
        n_channels = data.shape[1]
        self.scalers = [self._create_scaler() for _ in range(n_channels)]

        for ch in range(n_channels):
            channel_data = data[:, ch].reshape(-1, 1)
            self.scalers[ch].fit(channel_data)

        self._fitted = True
        logger.info("Fitted %s scalers for %d channels", self.scaler_type, n_channels)
        return self

    def transform(self, data: np.ndarray) -> np.ndarray:
        """Transform data using fitted scalers."""
        if not self._fitted:
            raise ValueError("Scaler not fitted. Call fit() first.")

        result = np.zeros_like(data, dtype=np.float32)
        for ch in range(data.shape[1]):
            channel_data = data[:, ch].reshape(-1, 1)
            result[:, ch] = self.scalers[ch].transform(channel_data).flatten()

        return result

    def fit_transform(self, data: np.ndarray) -> np.ndarray:
        """Fit and transform in one step."""
        return self.fit(data).transform(data)

    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        """Inverse transform data back to original scale."""
        if not self._fitted:
            raise ValueError("Scaler not fitted. Call fit() first.")

        result = np.zeros_like(data, dtype=np.float32)
        for ch in range(data.shape[1]):
            channel_data = data[:, ch].reshape(-1, 1)
            result[:, ch] = self.scalers[ch].inverse_transform(channel_data).flatten()

        return result


class DifferencingScaler:
    """Differencing transformation for non-stationary data."""
    
    def __init__(self, order: int = 1):
        self.order = order
        self.last_values: list[np.ndarray] = []
        self._fitted = False

    def fit(self, data: np.ndarray) -> "DifferencingScaler":
        """Store last values for inverse transform."""
        n_channels = data.shape[1]
        self.last_values = [data[-self.order:, ch].copy() for ch in range(n_channels)]
        self._fitted = True
        return self

    def transform(self, data: np.ndarray) -> np.ndarray:
        """Apply differencing."""
        result = data.copy()
        for _ in range(self.order):
            result = np.diff(result, axis=0, prepend=result[0:1])
        return result

    def fit_transform(self, data: np.ndarray) -> np.ndarray:
        """Fit and transform in one step."""
        return self.fit(data).transform(data)

    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        """Inverse differencing (cumulative sum)."""
        if not self._fitted:
            raise ValueError("DifferencingScaler not fitted. Call fit() first.")
        
        result = data.copy()
        for ch in range(data.shape[1]):
            # Start with the last values from training
            last_vals = self.last_values[ch]
            # Cumulative sum along time axis
            for _ in range(self.order):
                result[:, ch] = np.concatenate([last_vals[-1:], np.cumsum(result[:, ch])])
        return result


def create_sequences(
    data: np.ndarray,
    sequence_length: int,
    forecast_horizon: int,
    stride: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Create input-output sequences for time-series forecasting.

    Args:
        data: Array of shape (timesteps, channels)
        sequence_length: Length of input sequence
        forecast_horizon: Number of steps to predict
        stride: Step size between sequences

    Returns:
        X: Array of shape (n_samples, sequence_length, channels)
        y: Array of shape (n_samples, forecast_horizon, channels)
    """
    n_timesteps, n_channels = data.shape
    n_samples = (n_timesteps - sequence_length - forecast_horizon) // stride + 1

    if n_samples <= 0:
        raise ValueError(
            f"Not enough data: need at least {sequence_length + forecast_horizon} "
            f"timesteps, got {n_timesteps}"
        )

    X = np.zeros((n_samples, sequence_length, n_channels), dtype=np.float32)
    y = np.zeros((n_samples, forecast_horizon, n_channels), dtype=np.float32)

    for i in range(n_samples):
        start = i * stride
        end = start + sequence_length
        X[i] = data[start:end]
        y[i] = data[end:end + forecast_horizon]

    logger.info("Created sequences: X=%s, y=%s", X.shape, y.shape)
    return X, y


def train_val_test_split(
    X: np.ndarray,
    y: np.ndarray,
    train_split: float = 0.8,
    val_split: float = 0.1,
    shuffle: bool = False,
) -> tuple:
    """
    Split data into train, validation, and test sets.

    Args:
        X: Input sequences
        y: Target sequences
        train_split: Fraction for training
        val_split: Fraction for validation (from training data)
        shuffle: Whether to shuffle before splitting

    Returns:
        (X_train, y_train), (X_val, y_val), (X_test, y_test)
    """
    n_samples = len(X)
    indices = np.arange(n_samples)

    if shuffle:
        np.random.shuffle(indices)

    train_end = int(n_samples * train_split)
    val_end = train_end + int(n_samples * val_split)

    train_idx = indices[:train_end]
    val_idx = indices[train_end:val_end]
    test_idx = indices[val_end:]

    return (
        (X[train_idx], y[train_idx]),
        (X[val_idx], y[val_idx]),
        (X[test_idx], y[test_idx]),
    )


def prepare_data(
    data: np.ndarray,
    config: PreprocessingConfig,
) -> dict:
    """
    Complete data preparation pipeline.

    Returns:
        Dictionary with train/val/test data, scaler, and metadata
    """
    # Scale data
    if config.scaler_type == "differencing":
        scaler = DifferencingScaler(order=1)
    else:
        scaler = TimeSeriesScaler(config.scaler_type)
    scaled_data = scaler.fit_transform(data)

    # Create sequences
    X, y = create_sequences(
        scaled_data,
        config.sequence_length,
        config.forecast_horizon,
        config.stride,
    )

    # Split data
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = train_val_test_split(
        X, y, config.train_split, config.val_split
    )

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "scaler": scaler,
        "n_channels": data.shape[1],
        "sequence_length": config.sequence_length,
        "forecast_horizon": config.forecast_horizon,
    }


def to_torch_tensors(data_dict: dict, device: torch.device) -> dict:
    """Convert numpy arrays to PyTorch tensors on device."""
    result = {}
    for key, value in data_dict.items():
        if key != "scaler" and isinstance(value, np.ndarray):
            result[key] = torch.from_numpy(value).float().to(device)
        else:
            result[key] = value
    return result