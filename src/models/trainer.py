"""Training pipeline for forecasting models."""

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    ReduceLROnPlateau,
    OneCycleLR,
)

from src.models.config import ModelConfig
from src.models.factory import create_model
from src.utils.device import get_device

logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """Configuration for training."""
    learning_rate: float = 0.001
    weight_decay: float = 1e-4
    epochs: int = 100
    batch_size: int = 32
    patience: int = 15  # Early stopping patience
    min_delta: float = 1e-5  # Minimum improvement for early stopping
    scheduler: Literal["cosine", "plateau", "onecycle", "none"] = "plateau"
    gradient_clip: float = 1.0
    save_best: bool = True
    checkpoint_dir: str = "checkpoints"


@dataclass
class TrainingMetrics:
    """Training metrics container."""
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


class ForecastingTrainer:
    """Trainer for time-series forecasting models."""

    def __init__(
        self,
        model_config: ModelConfig,
        training_config: TrainingConfig,
        device: torch.device | None = None,
    ):
        self.model_config = model_config
        self.training_config = training_config
        self.device = device or get_device()

        self.model = create_model(model_config, self.device)
        self.criterion = nn.MSELoss()
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=training_config.learning_rate,
            weight_decay=training_config.weight_decay,
        )

        # Setup scheduler
        self.scheduler = self._create_scheduler()

        # Training state
        self.metrics = TrainingMetrics(
            train_loss=[],
            val_loss=[],
            train_mae=[],
            val_mae=[],
            train_rmse=[],
            val_rmse=[],
            learning_rates=[],
            epoch_times=[],
            best_epoch=0,
            best_val_loss=float('inf'),
        )
        self.epochs_no_improve = 0

        # Checkpoint directory
        self.checkpoint_dir = Path(training_config.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def _create_scheduler(self):
        """Create learning rate scheduler."""
        cfg = self.training_config
        if cfg.scheduler == "cosine":
            return CosineAnnealingLR(self.optimizer, T_max=cfg.epochs)
        elif cfg.scheduler == "plateau":
            return ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=0.5,
                patience=cfg.patience // 2,
                min_lr=1e-6,
            )
        elif cfg.scheduler == "onecycle":
            # OneCycleLR needs steps_per_epoch - we'll set it in train()
            return None
        return None

    def _compute_metrics(self, preds: torch.Tensor, targets: torch.Tensor) -> tuple[float, float]:
        """Compute MAE and RMSE."""
        mae = torch.mean(torch.abs(preds - targets)).item()
        rmse = torch.sqrt(torch.mean((preds - targets) ** 2)).item()
        return mae, rmse

    def train_epoch(self, train_loader) -> tuple[float, float, float]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        total_mae = 0.0
        total_rmse = 0.0
        n_batches = 0

        for batch_X, batch_y in train_loader:
            batch_X = batch_X.to(self.device)
            batch_y = batch_y.to(self.device)

            self.optimizer.zero_grad()

            preds = self.model(batch_X)
            loss = self.criterion(preds, batch_y)

            loss.backward()

            # Gradient clipping
            if self.training_config.gradient_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.training_config.gradient_clip
                )

            self.optimizer.step()

            total_loss += loss.item()
            mae, rmse = self._compute_metrics(preds, batch_y)
            total_mae += mae
            total_rmse += rmse
            n_batches += 1

        return (
            total_loss / n_batches,
            total_mae / n_batches,
            total_rmse / n_batches,
        )

    def validate(self, val_loader) -> tuple[float, float, float]:
        """Validate the model."""
        self.model.eval()
        total_loss = 0.0
        total_mae = 0.0
        total_rmse = 0.0
        n_batches = 0

        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)

                preds = self.model(batch_X)
                loss = self.criterion(preds, batch_y)

                total_loss += loss.item()
                mae, rmse = self._compute_metrics(preds, batch_y)
                total_mae += mae
                total_rmse += rmse
                n_batches += 1

        return (
            total_loss / n_batches,
            total_mae / n_batches,
            total_rmse / n_batches,
        )

    def train(self, train_loader, val_loader) -> TrainingMetrics:
        """Full training loop with early stopping."""
        logger.info("Starting training on %s", self.device)
        logger.info("Model: %s, Parameters: %d", self.model_config.model_type, sum(p.numel() for p in self.model.parameters()))

        # Initialize OneCycleLR if needed
        if self.training_config.scheduler == "onecycle" and self.scheduler is None:
            self.scheduler = OneCycleLR(
                self.optimizer,
                max_lr=self.training_config.learning_rate,
                epochs=self.training_config.epochs,
                steps_per_epoch=len(train_loader),
                pct_start=0.3,
                anneal_strategy='cos',
            )

        for epoch in range(1, self.training_config.epochs + 1):
            epoch_start = time.time()

            # Training
            train_loss, train_mae, train_rmse = self.train_epoch(train_loader)

            # Validation
            val_loss, val_mae, val_rmse = self.validate(val_loader)

            # Learning rate scheduling
            current_lr = self.optimizer.param_groups[0]['lr']
            if self.scheduler is not None:
                if isinstance(self.scheduler, ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()

            epoch_time = time.time() - epoch_start

            # Record metrics
            self.metrics.train_loss.append(train_loss)
            self.metrics.val_loss.append(val_loss)
            self.metrics.train_mae.append(train_mae)
            self.metrics.val_mae.append(val_mae)
            self.metrics.train_rmse.append(train_rmse)
            self.metrics.val_rmse.append(val_rmse)
            self.metrics.learning_rates.append(current_lr)
            self.metrics.epoch_times.append(epoch_time)

            # Logging
            logger.info(
                "Epoch %d/%d | Train Loss: %.6f | Val Loss: %.6f | "
                "Train MAE: %.6f | Val MAE: %.6f | LR: %.6f | Time: %.2fs",
                epoch, self.training_config.epochs,
                train_loss, val_loss, train_mae, val_mae, current_lr, epoch_time
            )

            # Check for improvement
            if val_loss < self.metrics.best_val_loss - self.training_config.min_delta:
                self.metrics.best_val_loss = val_loss
                self.metrics.best_epoch = epoch
                self.epochs_no_improve = 0

                # Save best model
                if self.training_config.save_best:
                    self.save_checkpoint("best_model.pt")
                    logger.info("Saved best model (val_loss=%.6f)", val_loss)
            else:
                self.epochs_no_improve += 1

            # Early stopping
            if self.epochs_no_improve >= self.training_config.patience:
                logger.info("Early stopping triggered after %d epochs without improvement", self.training_config.patience)
                break

        logger.info("Training completed. Best epoch: %d, Best val_loss: %.6f",
                   self.metrics.best_epoch, self.metrics.best_val_loss)
        return self.metrics

    def save_checkpoint(self, filename: str) -> Path:
        """Save model checkpoint."""
        filepath = self.checkpoint_dir / filename
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'model_config': self.model_config,
            'training_config': self.training_config,
            'metrics': self.metrics,
        }, filepath)
        return filepath

    def load_checkpoint(self, filepath: Path) -> None:
        """Load model checkpoint."""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if self.scheduler and checkpoint.get('scheduler_state_dict'):
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        logger.info("Loaded checkpoint from %s", filepath)

    @torch.no_grad()
    def predict(self, dataloader) -> tuple[np.ndarray, np.ndarray]:
        """Generate predictions on a dataloader."""
        self.model.eval()
        all_preds = []
        all_targets = []

        for batch_X, batch_y in dataloader:
            batch_X = batch_X.to(self.device)
            batch_y = batch_y.to(self.device)

            preds = self.model(batch_X)

            all_preds.append(preds.cpu().numpy())
            all_targets.append(batch_y.cpu().numpy())

        return np.concatenate(all_preds, axis=0), np.concatenate(all_targets, axis=0)

    @torch.no_grad()
    def forecast_future(
        self,
        last_sequence: torch.Tensor,
        n_steps: int,
    ) -> np.ndarray:
        """
        Iteratively forecast future values.

        Args:
            last_sequence: Shape (1, sequence_length, n_channels)
            n_steps: Number of steps to forecast

        Returns:
            Forecast of shape (n_steps, n_channels)
        """
        self.model.eval()
        current_seq = last_sequence.clone().to(self.device)
        forecasts = []

        for _ in range(n_steps):
            with torch.no_grad():
                pred = self.model(current_seq)  # (1, forecast_horizon, n_channels)
                next_step = pred[:, 0:1, :]  # Take first prediction step
                forecasts.append(next_step.cpu().numpy())

                # Update sequence: remove first step, add prediction
                current_seq = torch.cat([current_seq[:, 1:, :], next_step], dim=1)

        # forecasts is list of (1, 1, n_channels) -> concat to (n_steps, 1, n_channels) -> squeeze to (n_steps, n_channels)
        return np.concatenate(forecasts, axis=0).squeeze(1)