"""Synthetic time-series data generator with configurable patterns."""

import logging
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch

logger = logging.getLogger(__name__)


@dataclass
class GenerationConfig:
    """Configuration for synthetic data generation."""
    num_channels: int = 3
    num_timesteps: int = 400
    noise_level: float = 0.1
    trend_strength: float = 0.01
    seasonality_period: int = 50
    seasonality_strength: float = 0.5
    pattern: Literal["sinusoidal", "random_walk", "ar", "mixed"] = "mixed"
    seed: int | None = None


def generate_synthetic_data(config: GenerationConfig) -> np.ndarray:
    """
    Generate synthetic multivariate time-series data.

    Args:
        config: Generation configuration

    Returns:
        Array of shape (num_timesteps, num_channels)
    """
    if config.seed is not None:
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)

    num_channels = config.num_channels
    num_timesteps = config.num_timesteps
    t = np.arange(num_timesteps)

    # Initialize data array
    data = np.zeros((num_timesteps, num_channels))

    for ch in range(num_channels):
        channel_data = np.zeros(num_timesteps)

        # Base pattern
        if config.pattern in ("sinusoidal", "mixed"):
            # Multiple sinusoidal components
            freq1 = 2 * np.pi / config.seasonality_period
            freq2 = 2 * np.pi / (config.seasonality_period / 2)
            freq3 = 2 * np.pi / (config.seasonality_period * 2)

            phase1 = np.random.uniform(0, 2 * np.pi)
            phase2 = np.random.uniform(0, 2 * np.pi)
            phase3 = np.random.uniform(0, 2 * np.pi)

            amp1 = config.seasonality_strength * np.random.uniform(0.5, 1.5)
            amp2 = config.seasonality_strength * np.random.uniform(0.3, 1.0)
            amp3 = config.seasonality_strength * np.random.uniform(0.1, 0.5)

            channel_data += (
                amp1 * np.sin(freq1 * t + phase1) +
                amp2 * np.sin(freq2 * t + phase2) +
                amp3 * np.sin(freq3 * t + phase3)
            )

        if config.pattern in ("random_walk", "mixed"):
            # Random walk component
            steps = np.random.normal(0, config.noise_level * 0.5, num_timesteps)
            channel_data += np.cumsum(steps)

        if config.pattern in ("ar", "mixed"):
            # AR(1) process
            phi = np.random.uniform(0.3, 0.9)
            ar_noise = np.random.normal(0, config.noise_level, num_timesteps)
            for i in range(1, num_timesteps):
                channel_data[i] += phi * channel_data[i-1] + ar_noise[i]

        # Add trend
        if config.trend_strength > 0:
            trend = config.trend_strength * t * np.random.uniform(-1, 1)
            channel_data += trend

        # Add noise
        if config.noise_level > 0:
            noise = np.random.normal(0, config.noise_level, num_timesteps)
            channel_data += noise

        # Normalize to reasonable range
        channel_data = (channel_data - channel_data.mean()) / (channel_data.std() + 1e-8)
        data[:, ch] = channel_data

    logger.info("Generated synthetic data: shape=%s, channels=%d", data.shape, num_channels)
    return data


def generate_multiple_series(config: GenerationConfig, n_series: int) -> list[np.ndarray]:
    """Generate multiple independent time series."""
    series_list = []
    for i in range(n_series):
        series_config = GenerationConfig(
            num_channels=config.num_channels,
            num_timesteps=config.num_timesteps,
            noise_level=config.noise_level,
            trend_strength=config.trend_strength,
            seasonality_period=config.seasonality_period,
            seasonality_strength=config.seasonality_strength,
            pattern=config.pattern,
            seed=config.seed + i if config.seed is not None else None,
        )
        series_list.append(generate_synthetic_data(series_config))
    return series_list


def add_missing_values(data: np.ndarray, missing_ratio: float = 0.1, seed: int | None = None) -> np.ndarray:
    """Add random missing values to the data."""
    if seed is not None:
        np.random.seed(seed)

    result = data.copy()
    mask = np.random.random(result.shape) < missing_ratio
    result[mask] = np.nan
    return result


def interpolate_missing(data: np.ndarray) -> np.ndarray:
    """Interpolate missing values (NaN) using linear interpolation."""
    result = data.copy()
    for ch in range(data.shape[1]):
        series = result[:, ch]
        nan_mask = np.isnan(series)
        if np.any(nan_mask):
            not_nan = ~nan_mask
            indices = np.arange(len(series))
            series[nan_mask] = np.interp(indices[nan_mask], indices[not_nan], series[not_nan])
    return result