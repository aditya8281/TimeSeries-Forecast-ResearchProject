"""Data module for time-series forecasting."""

from src.data.generator import GenerationConfig, generate_synthetic_data, generate_multiple_series
from src.data.preprocessing import (
    PreprocessingConfig,
    TimeSeriesScaler,
    create_sequences,
    train_val_test_split,
    prepare_data,
    to_torch_tensors,
)
from src.data.dataset import TimeSeriesDataset, create_dataloaders, create_inference_dataset

__all__ = [
    "GenerationConfig",
    "generate_synthetic_data",
    "generate_multiple_series",
    "PreprocessingConfig",
    "TimeSeriesScaler",
    "create_sequences",
    "train_val_test_split",
    "prepare_data",
    "to_torch_tensors",
    "TimeSeriesDataset",
    "create_dataloaders",
    "create_inference_dataset",
]