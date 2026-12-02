"""API routes for the forecasting application."""

import logging
from typing import Optional

import numpy as np
import torch
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from src.api.schemas import (
    GenerationRequest,
    GenerationResponse,
    ForecastRequest,
    ForecastResponse,
    HealthResponse,
    DeviceResponse,
    MetricsResponse,
    PreprocessingConfigRequest,
    ModelConfigRequest,
)
from src.config import get_settings
from src.data import (
    GenerationConfig,
    generate_synthetic_data,
    PreprocessingConfig,
    prepare_data,
    to_torch_tensors,
    create_dataloaders,
)
from src.models import ModelConfig, TrainingConfig, ForecastingTrainer
from src.utils import get_device, get_device_info
from src.utils.visualization import (
    create_forecast_plot,
    create_training_curves_plot,
    plot_to_json,
)

logger = logging.getLogger(__name__)

router = APIRouter()

# Templates
templates = Jinja2Templates(directory="src/templates")


def _to_matrix(payload, name: str = "data") -> np.ndarray:
    """
    Converts a request payload to a non-empty 2-D float array.

    Raises HTTPException(400) with a meaningful message for ragged, empty,
    or non-2D input instead of letting numpy/plotting fail downstream.
    """
    try:
        data = np.array(payload, dtype=np.float32)
    except (ValueError, TypeError) as e:
        raise HTTPException(status_code=400, detail=f"{name} must be a rectangular 2D array: {e}")
    if data.ndim != 2 or data.size == 0:
        raise HTTPException(
            status_code=400,
            detail=f"{name} must be a non-empty 2D array (timesteps x channels), got shape {data.shape}",
        )
    return data


@router.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """Serve the main web UI."""
    settings = get_settings()
    device_info = get_device_info()
    # Convert device_info to simple types to avoid Jinja2 cache issues
    device_type = device_info.get("device_type", "cpu")
    device_name = device_info.get("device_name", "Unknown")
    cuda_available = device_type == "cuda"
    
    # Render template manually to avoid Jinja2 cache issues with request object
    template = templates.env.get_template("index.html")
    html_content = template.render(
        request=request,
        device_type=device_type,
        device_name=device_name,
        cuda_available=cuda_available,
        default_num_channels=settings.default_num_channels,
        default_num_timesteps=settings.default_num_timesteps,
        default_noise_level=settings.default_noise_level,
        default_trend_strength=settings.default_trend_strength,
        default_seasonality_period=settings.default_seasonality_period,
        default_seasonality_strength=settings.default_seasonality_strength,
        default_sequence_length=settings.default_sequence_length,
        default_forecast_horizon=settings.default_forecast_horizon,
        default_train_split=settings.default_train_split,
        default_model_type=settings.default_model_type,
        default_hidden_size=settings.default_hidden_size,
        default_num_layers=settings.default_num_layers,
        default_dropout=settings.default_dropout,
        default_learning_rate=settings.default_learning_rate,
        default_batch_size=settings.default_batch_size,
        default_epochs=settings.default_epochs,
    )
    return HTMLResponse(content=html_content)


@router.get("/api/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    device_info = get_device_info()
    return HealthResponse(
        status="healthy",
        device=device_info["device_type"],
        device_info=device_info,
    )


@router.get("/api/device", response_model=DeviceResponse)
async def get_device_endpoint():
    """Get device information."""
    device_info = get_device_info()
    return DeviceResponse(
        device_type=device_info["device_type"],
        device_name=device_info.get("device_name"),
        cuda_available=device_info["device_type"] == "cuda",
        pytorch_version=device_info["pytorch_version"],
    )


@router.post("/api/generate", response_model=GenerationResponse)
async def generate_data(request: GenerationRequest):
    """Generate synthetic time-series data."""
    try:
        config = GenerationConfig(
            num_channels=request.num_channels,
            num_timesteps=request.num_timesteps,
            noise_level=request.noise_level,
            trend_strength=request.trend_strength,
            seasonality_period=request.seasonality_period,
            seasonality_strength=request.seasonality_strength,
            pattern=request.pattern,
            seed=request.seed,
        )

        data = generate_synthetic_data(config)

        return GenerationResponse(
            data=data.tolist(),
            shape=list(data.shape),
            config=request,
        )
    except Exception as e:
        logger.error("Data generation failed: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/api/forecast", response_model=ForecastResponse)
async def run_forecast(request: ForecastRequest):
    """Train model and generate forecasts."""
    try:
        # Convert input data (validates shape/emptiness with a meaningful 400)
        data = _to_matrix(request.data)
        n_timesteps, n_channels = data.shape
        logger.info("Received data: %d timesteps, %d channels", n_timesteps, n_channels)

        # Preprocessing config
        prep_config = request.preprocessing or PreprocessingConfigRequest()
        preprocessing_config = PreprocessingConfig(
            scaler_type=prep_config.scaler_type,
            sequence_length=prep_config.sequence_length,
            forecast_horizon=prep_config.forecast_horizon,
            train_split=prep_config.train_split,
            val_split=prep_config.val_split,
            stride=prep_config.stride,
        )

        # Prepare data
        data_dict = prepare_data(data, preprocessing_config)

        # Create dataloaders with augmentation
        model_config = request.model or ModelConfigRequest()
        train_loader, val_loader, test_loader = create_dataloaders(
            data_dict["X_train"], data_dict["y_train"],
            data_dict["X_val"], data_dict["y_val"],
            data_dict["X_test"], data_dict["y_test"],
            batch_size=model_config.batch_size,
            augment_train=prep_config.augment_train,
            noise_std=prep_config.noise_std,
        )

        # Model config - map all parameters
        model_cfg = ModelConfig(
            model_type=model_config.model_type,
            input_size=n_channels,
            hidden_size=model_config.hidden_size,
            num_layers=model_config.num_layers,
            dropout=model_config.dropout,
            forecast_horizon=preprocessing_config.forecast_horizon,
            # Common improvements
            use_layer_norm=model_config.use_layer_norm,
            use_residual=model_config.use_residual,
            bidirectional=model_config.bidirectional,
            activation=model_config.activation,
            attention_type=model_config.attention_type,
            output_head_type=model_config.output_head_type,
            output_head_layers=model_config.output_head_layers,
            output_head_hidden=model_config.output_head_hidden,
            # Transformer specific
            nhead=model_config.nhead,
            dim_feedforward=model_config.dim_feedforward,
            transformer_layers=model_config.transformer_layers,
            transformer_dropout=model_config.transformer_dropout,
            use_transformer_decoder=model_config.use_transformer_decoder,
            learnable_pos_enc=model_config.learnable_pos_enc,
        )

        # Training config
        training_config = TrainingConfig(
            learning_rate=model_config.learning_rate,
            weight_decay=model_config.weight_decay,
            epochs=model_config.epochs,
            batch_size=model_config.batch_size,
            patience=model_config.patience,
            min_delta=model_config.min_delta,
            scheduler=model_config.scheduler,
            gradient_clip=model_config.gradient_clip,
        )

        # Train model
        device = get_device()
        trainer = ForecastingTrainer(model_cfg, training_config, device)
        metrics = trainer.train(train_loader, val_loader)

        # Evaluate on test set
        test_preds, test_targets = trainer.predict(test_loader)

        # Inverse transform predictions and targets
        scaler = data_dict["scaler"]
        test_preds_orig = scaler.inverse_transform(
            test_preds.reshape(-1, n_channels)
        ).reshape(test_preds.shape)
        test_targets_orig = scaler.inverse_transform(
            test_targets.reshape(-1, n_channels)
        ).reshape(test_targets.shape)

        # Future forecast
        future_steps = request.forecast_steps
        last_sequence = data_dict["X_test"][-1:]  # Last test sequence (numpy array)
        # Convert to tensor for forecast_future
        last_sequence_tensor = torch.from_numpy(last_sequence).float().to(device)
        future_forecast = trainer.forecast_future(last_sequence_tensor, future_steps)
        future_forecast_orig = scaler.inverse_transform(future_forecast)

        # Prepare response
        device_info = get_device_info()
        model_info = {
            "model_type": model_cfg.model_type,
            "parameters": sum(p.numel() for p in trainer.model.parameters()),
            "input_size": model_cfg.input_size,
            "hidden_size": model_cfg.hidden_size,
            "num_layers": model_cfg.num_layers,
        }

        return ForecastResponse(
            predictions=test_preds_orig.tolist(),
            targets=test_targets_orig.tolist(),
            future_forecast=future_forecast_orig.tolist(),
            metrics=MetricsResponse(
                train_loss=metrics.train_loss,
                val_loss=metrics.val_loss,
                train_mae=metrics.train_mae,
                val_mae=metrics.val_mae,
                train_rmse=metrics.train_rmse,
                val_rmse=metrics.val_rmse,
                learning_rates=metrics.learning_rates,
                epoch_times=metrics.epoch_times,
                best_epoch=metrics.best_epoch,
                best_val_loss=metrics.best_val_loss,
            ),
            device_info=device_info,
            model_info=model_info,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Forecast failed: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/api/plot/forecast")
async def get_forecast_plot(request: ForecastRequest):
    """Generate forecast plot as JSON."""
    try:
        # Reuse forecast logic but return plot
        data = _to_matrix(request.data)
        n_timesteps, n_channels = data.shape

        prep_config = request.preprocessing or PreprocessingConfigRequest()
        preprocessing_config = PreprocessingConfig(
            scaler_type=prep_config.scaler_type,
            sequence_length=prep_config.sequence_length,
            forecast_horizon=prep_config.forecast_horizon,
            train_split=prep_config.train_split,
            val_split=prep_config.val_split,
            stride=prep_config.stride,
        )

        data_dict = prepare_data(data, preprocessing_config)
        device = get_device()

        model_config = request.model or ModelConfigRequest()
        train_loader, val_loader, test_loader = create_dataloaders(
            data_dict["X_train"], data_dict["y_train"],
            data_dict["X_val"], data_dict["y_val"],
            data_dict["X_test"], data_dict["y_test"],
            batch_size=model_config.batch_size,
            augment_train=prep_config.augment_train,
            noise_std=prep_config.noise_std,
        )

        model_cfg = ModelConfig(
            model_type=model_config.model_type,
            input_size=n_channels,
            hidden_size=model_config.hidden_size,
            num_layers=model_config.num_layers,
            dropout=model_config.dropout,
            forecast_horizon=preprocessing_config.forecast_horizon,
            use_layer_norm=model_config.use_layer_norm,
            use_residual=model_config.use_residual,
            bidirectional=model_config.bidirectional,
            activation=model_config.activation,
            attention_type=model_config.attention_type,
            output_head_type=model_config.output_head_type,
            output_head_layers=model_config.output_head_layers,
            output_head_hidden=model_config.output_head_hidden,
            nhead=model_config.nhead,
            dim_feedforward=model_config.dim_feedforward,
            transformer_layers=model_config.transformer_layers,
            transformer_dropout=model_config.transformer_dropout,
            use_transformer_decoder=model_config.use_transformer_decoder,
            learnable_pos_enc=model_config.learnable_pos_enc,
        )

        training_config = TrainingConfig(
            learning_rate=model_config.learning_rate,
            weight_decay=model_config.weight_decay,
            epochs=model_config.epochs,
            batch_size=model_config.batch_size,
            patience=model_config.patience,
            min_delta=model_config.min_delta,
            scheduler=model_config.scheduler,
            gradient_clip=model_config.gradient_clip,
        )

        trainer = ForecastingTrainer(model_cfg, training_config, device)
        metrics = trainer.train(train_loader, val_loader)

        test_preds, test_targets = trainer.predict(test_loader)
        scaler = data_dict["scaler"]
        test_preds_orig = scaler.inverse_transform(
            test_preds.reshape(-1, n_channels)
        ).reshape(test_preds.shape)
        test_targets_orig = scaler.inverse_transform(
            test_targets.reshape(-1, n_channels)
        ).reshape(test_targets.shape)

        future_steps = request.forecast_steps
        last_sequence = data_dict["X_test"][-1:]
        future_forecast = trainer.forecast_future(last_sequence, future_steps)
        future_forecast_orig = scaler.inverse_transform(future_forecast)

        # Create plot
        channel_names = [f"Channel {i+1}" for i in range(n_channels)]
        fig = create_forecast_plot(
            historical_data=data,
            predictions=test_preds_orig,
            targets=test_targets_orig,
            future_forecast=future_forecast_orig,
            channel_names=channel_names,
            title=f"Forecast Results ({model_cfg.model_type.upper()})",
        )

        return {"plot_json": plot_to_json(fig)}

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Plot generation failed: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/api/plot/training")
async def get_training_plot(request: ForecastRequest):
    """Generate training curves plot as JSON."""
    try:
        data = _to_matrix(request.data)
        n_channels = data.shape[1]

        prep_config = request.preprocessing or PreprocessingConfigRequest()
        preprocessing_config = PreprocessingConfig(
            scaler_type=prep_config.scaler_type,
            sequence_length=prep_config.sequence_length,
            forecast_horizon=prep_config.forecast_horizon,
            train_split=prep_config.train_split,
            val_split=prep_config.val_split,
            stride=prep_config.stride,
        )

        data_dict = prepare_data(data, preprocessing_config)
        device = get_device()

        model_config = request.model or ModelConfigRequest()
        train_loader, val_loader, test_loader = create_dataloaders(
            data_dict["X_train"], data_dict["y_train"],
            data_dict["X_val"], data_dict["y_val"],
            data_dict["X_test"], data_dict["y_test"],
            batch_size=model_config.batch_size,
            augment_train=prep_config.augment_train,
            noise_std=prep_config.noise_std,
        )

        model_cfg = ModelConfig(
            model_type=model_config.model_type,
            input_size=n_channels,
            hidden_size=model_config.hidden_size,
            num_layers=model_config.num_layers,
            dropout=model_config.dropout,
            forecast_horizon=preprocessing_config.forecast_horizon,
            use_layer_norm=model_config.use_layer_norm,
            use_residual=model_config.use_residual,
            bidirectional=model_config.bidirectional,
            activation=model_config.activation,
            attention_type=model_config.attention_type,
            output_head_type=model_config.output_head_type,
            output_head_layers=model_config.output_head_layers,
            output_head_hidden=model_config.output_head_hidden,
            nhead=model_config.nhead,
            dim_feedforward=model_config.dim_feedforward,
            transformer_layers=model_config.transformer_layers,
            transformer_dropout=model_config.transformer_dropout,
            use_transformer_decoder=model_config.use_transformer_decoder,
            learnable_pos_enc=model_config.learnable_pos_enc,
        )

        training_config = TrainingConfig(
            learning_rate=model_config.learning_rate,
            weight_decay=model_config.weight_decay,
            epochs=model_config.epochs,
            batch_size=model_config.batch_size,
            patience=model_config.patience,
            min_delta=model_config.min_delta,
            scheduler=model_config.scheduler,
            gradient_clip=model_config.gradient_clip,
        )

        trainer = ForecastingTrainer(model_cfg, training_config, device)
        metrics = trainer.train(train_loader, val_loader)

        fig = create_training_curves_plot(metrics)
        return {"plot_json": plot_to_json(fig)}

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Training plot generation failed: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))