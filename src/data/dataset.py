"""PyTorch Dataset and DataLoader utilities for time-series forecasting."""

import logging
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset

logger = logging.getLogger(__name__)


class TimeSeriesDataset(Dataset):
    """Dataset for time-series forecasting with optional augmentation."""

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        augment: bool = False,
        noise_std: float = 0.01,
    ):
        """
        Args:
            X: Input sequences of shape (n_samples, sequence_length, n_channels)
            y: Target sequences of shape (n_samples, forecast_horizon, n_channels)
            augment: Whether to apply data augmentation
            noise_std: Standard deviation of Gaussian noise for augmentation
        """
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).float()
        self.augment = augment
        self.noise_std = noise_std

        logger.info("Created dataset: X=%s, y=%s", self.X.shape, self.y.shape)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.X[idx]
        y = self.y[idx]

        if self.augment and self.noise_std > 0:
            noise = torch.randn_like(x) * self.noise_std
            x = x + noise

        return x, y


def create_dataloaders(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    batch_size: int = 32,
    num_workers: int = 0,
    pin_memory: bool = True,
    augment_train: bool = False,
    noise_std: float = 0.01,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test DataLoaders.

    Args:
        X_train, y_train: Training data
        X_val, y_val: Validation data
        X_test, y_test: Test data
        batch_size: Batch size
        num_workers: Number of worker processes
        pin_memory: Whether to pin memory for GPU transfer
        augment_train: Whether to augment training data
        noise_std: Noise std for augmentation

    Returns:
        train_loader, val_loader, test_loader
    """
    train_dataset = TimeSeriesDataset(X_train, y_train, augment=augment_train, noise_std=noise_std)
    val_dataset = TimeSeriesDataset(X_val, y_val, augment=False)
    test_dataset = TimeSeriesDataset(X_test, y_test, augment=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    logger.info(
        "Created dataloaders: train=%d batches, val=%d batches, test=%d batches",
        len(train_loader), len(val_loader), len(test_loader)
    )

    return train_loader, val_loader, test_loader


def create_inference_dataset(
    last_sequence: np.ndarray,
    n_steps: int = 1,
) -> torch.Tensor:
    """
    Create dataset for inference from the last sequence.

    Args:
        last_sequence: Last sequence of shape (sequence_length, n_channels)
        n_steps: Number of future steps to predict iteratively

    Returns:
        Tensor of shape (1, sequence_length, n_channels)
    """
    return torch.from_numpy(last_sequence).float().unsqueeze(0)