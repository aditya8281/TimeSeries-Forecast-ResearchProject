"""Visualization utilities for time-series forecasting.

All builders validate their inputs and raise ``ValueError`` with a clear
message instead of failing later with an opaque shape/indexing error.
Figures are guaranteed to serialize to valid JSON for the browser Plotly
library: non-finite values become ``null`` (rendered as gaps) and no
attribute container (``marker``/``line``/...) is ever emitted as ``null``
— Plotly.js crashes on traces that own a ``marker``/``line`` key with a
``null``/``undefined`` value (``TypeError: Cannot use 'in' operator ...``).
"""

import logging
from typing import Optional

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

logger = logging.getLogger(__name__)


def _as_2d(values, name: str) -> np.ndarray:
    """Coerces input to a non-empty float array of shape (timesteps, channels)."""
    try:
        arr = np.asarray(values, dtype=float)
    except (ValueError, TypeError) as e:
        raise ValueError(f"{name} must be a rectangular numeric array: {e}") from e
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2-D array (timesteps x channels), got shape {arr.shape}")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} must not be empty, got shape {arr.shape}")
    return arr


def _as_windows(values, name: str, n_channels: int, ndim: int = 3) -> Optional[np.ndarray]:
    """
    Coerces prediction/target/future input to a window array.
    Returns None when the input is empty/absent (nothing to plot).
    Raises ValueError when the shape is incompatible with the dataset.
    """
    if values is None:
        return None
    try:
        arr = np.asarray(values, dtype=float)
    except (ValueError, TypeError) as e:
        raise ValueError(f"{name} must be a rectangular numeric array: {e}") from e
    if arr.size == 0:
        return None
    if arr.ndim < ndim - 1:
        arr = arr.reshape((1,) * (ndim - arr.ndim) + arr.shape)
    if arr.ndim != ndim:
        raise ValueError(f"{name} must be a {ndim}-D array, got shape {arr.shape}")
    if arr.shape[-1] != n_channels:
        raise ValueError(
            f"{name} has {arr.shape[-1]} channel(s) but the dataset has {n_channels}"
        )
    return arr


def _channel_names(channel_names: Optional[list], n_channels: int) -> list[str]:
    """Returns a channel-name list of exactly `n_channels` entries."""
    names = list(channel_names) if channel_names else []
    if len(names) < n_channels:
        names += [f"Channel {i + 1}" for i in range(len(names), n_channels)]
    elif len(names) > n_channels:
        logger.warning("channel_names has %d entries for %d channels — truncating",
                       len(names), n_channels)
        names = names[:n_channels]
    return [str(n) for n in names]


def _gapify(values):
    """
    Replaces non-finite floats (NaN/±Infinity) with ``None`` so they serialize
    as JSON ``null`` and render as gaps in Plotly.js. All-finite arrays are
    returned unchanged (they binary-encode safely).

    Raises ValueError when the values cannot be read as numbers.
    """
    try:
        arr = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as e:
        raise ValueError(f"values are not numeric: {e}") from e
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    mask = np.isfinite(arr)
    if mask.all():
        return arr
    return [v if ok else None for v, ok in zip(arr.tolist(), mask.tolist())]


def _metric(metrics, key: str) -> Optional[list]:
    """Reads a metric series from an object or dict; returns None when absent."""
    if isinstance(metrics, dict):
        value = metrics.get(key)
    else:
        value = getattr(metrics, key, None)
    if value is None or isinstance(value, (str, bytes)):
        # A string is never a metric series (list("abc") would split to chars)
        return None
    try:
        series = list(value)
    except TypeError:
        return None
    return series if series else None


def create_forecast_plot(
    historical_data: np.ndarray,
    predictions: np.ndarray,
    targets: np.ndarray | None = None,
    future_forecast: np.ndarray | None = None,
    channel_names: list[str] | None = None,
    title: str = "Time-Series Forecast",
    height: int = 500,
    width: int = 900,
) -> go.Figure:
    """
    Create an interactive forecast plot with historical data, predictions, and future forecast.

    Args:
        historical_data: Shape (timesteps, channels) - historical data
        predictions: Shape (n_samples, forecast_horizon, channels) - model predictions on test set
        targets: Shape (n_samples, forecast_horizon, channels) - ground truth (optional)
        future_forecast: Shape (n_steps, channels) - future forecast beyond data (optional)
        channel_names: Names for each channel
        title: Plot title
        height: Plot height
        width: Plot width

    Returns:
        Plotly Figure

    Raises:
        ValueError: when input shapes are invalid or incompatible.
    """
    historical_data = _as_2d(historical_data, "historical_data")
    n_channels = historical_data.shape[1]
    n_timesteps = historical_data.shape[0]

    channel_names = _channel_names(channel_names, n_channels)

    pred_windows = _as_windows(predictions, "predictions", n_channels, ndim=3)
    target_windows = _as_windows(targets, "targets", n_channels, ndim=3)
    future = _as_windows(future_forecast, "future_forecast", n_channels, ndim=2)

    # Create subplots - one per channel
    fig = make_subplots(
        rows=n_channels,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        subplot_titles=channel_names,
    )

    # Time axis for historical data
    hist_time = np.arange(n_timesteps)

    for ch in range(n_channels):
        row = ch + 1

        # Historical data
        fig.add_trace(
            go.Scatter(
                x=hist_time,
                y=_gapify(historical_data[:, ch]),
                mode='lines',
                name=f'{channel_names[ch]} (Historical)',
                line=dict(color='blue', width=1),
                showlegend=(ch == 0),
                legendgroup=f'ch{ch}',
            ),
            row=row, col=1
        )

        # Predictions vs targets on test set (use the last test sample)
        if pred_windows is not None:
            pred_indices = np.arange(n_timesteps - pred_windows.shape[1], n_timesteps)

            fig.add_trace(
                go.Scatter(
                    x=pred_indices,
                    y=_gapify(pred_windows[-1, :, ch]),
                    mode='lines',
                    name=f'{channel_names[ch]} (Predicted)',
                    line=dict(color='red', width=1, dash='dash'),
                    showlegend=(ch == 0),
                    legendgroup=f'ch{ch}',
                ),
                row=row, col=1
            )

            if target_windows is not None:
                fig.add_trace(
                    go.Scatter(
                        x=pred_indices,
                        y=_gapify(target_windows[-1, :, ch]),
                        mode='lines',
                        name=f'{channel_names[ch]} (Actual)',
                        line=dict(color='green', width=1, dash='dot'),
                        showlegend=(ch == 0),
                        legendgroup=f'ch{ch}',
                    ),
                    row=row, col=1
                )

        # Future forecast
        if future is not None:
            future_time = np.arange(n_timesteps, n_timesteps + future.shape[0])
            fig.add_trace(
                go.Scatter(
                    x=future_time,
                    y=_gapify(future[:, ch]),
                    mode='lines',
                    name=f'{channel_names[ch]} (Forecast)',
                    line=dict(color='orange', width=2),
                    showlegend=(ch == 0),
                    legendgroup=f'ch{ch}',
                ),
                row=row, col=1
            )

    fig.update_layout(
        title=title,
        height=height,
        width=width,
        hovermode='x unified',
        template='plotly_white',
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
    )

    fig.update_xaxes(title_text="Time Step", row=n_channels, col=1)
    fig.update_yaxes(title_text="Value")

    return fig


def create_training_curves_plot(metrics, height: int = 400, width: int = 800) -> go.Figure:
    """
    Create training curves plot from metrics.

    Only series that are present, non-empty and aligned with the epoch axis
    are plotted; missing series are skipped with a warning instead of
    producing malformed traces.

    Raises:
        ValueError: when metrics has no usable train_loss series.
    """
    train_loss = _metric(metrics, "train_loss")
    if not train_loss:
        raise ValueError("metrics.train_loss is missing or empty — cannot plot training curves")

    n_epochs = len(train_loss)
    epochs = list(range(1, n_epochs + 1))

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=('Loss (MSE)', 'MAE', 'RMSE', 'Learning Rate'),
        vertical_spacing=0.1,
    )

    def add_aligned(key: str, name: str, row: int, col: int, color: str,
                    showlegend: bool = True) -> None:
        series = _metric(metrics, key)
        if series is None:
            logger.warning("training metric %r missing — skipped", key)
            return
        if len(series) != n_epochs:
            logger.warning(
                "training metric %r has length %d, expected %d — skipped",
                key, len(series), n_epochs,
            )
            return
        try:
            y = _gapify(series)
        except ValueError as e:
            logger.warning("training metric %r unusable — skipped (%s)", key, e)
            return
        fig.add_trace(
            go.Scatter(
                x=epochs, y=y, mode='lines', name=name,
                line=dict(color=color), showlegend=showlegend,
            ),
            row=row, col=col,
        )

    # Loss
    add_aligned("train_loss", "Train Loss", 1, 1, 'blue')
    add_aligned("val_loss", "Val Loss", 1, 1, 'red')

    # MAE
    add_aligned("train_mae", "Train MAE", 1, 2, 'blue', showlegend=False)
    add_aligned("val_mae", "Val MAE", 1, 2, 'red', showlegend=False)

    # RMSE
    add_aligned("train_rmse", "Train RMSE", 2, 1, 'blue', showlegend=False)
    add_aligned("val_rmse", "Val RMSE", 2, 1, 'red', showlegend=False)

    # Learning rate
    add_aligned("learning_rates", "LR", 2, 2, 'green', showlegend=False)

    # Mark best epoch (only when it is a valid epoch index)
    if isinstance(metrics, dict):
        best_epoch = metrics.get("best_epoch")
    else:
        best_epoch = getattr(metrics, "best_epoch", None)
    if isinstance(best_epoch, (int, np.integer)) and 0 < best_epoch <= n_epochs:
        for row in [1, 2]:
            for col in [1, 2]:
                fig.add_vline(
                    x=int(best_epoch),
                    line_dash="dash",
                    line_color="gray",
                    row=row, col=col
                )

    fig.update_layout(
        title="Training Metrics",
        height=height,
        width=width,
        template='plotly_white',
        showlegend=True,
    )

    fig.update_xaxes(title_text="Epoch", row=2, col=1)
    fig.update_xaxes(title_text="Epoch", row=2, col=2)

    return fig


def create_multivariate_comparison_plot(
    data_dict: dict[str, np.ndarray],
    channel_names: list[str] | None = None,
    title: str = "Multivariate Time-Series Comparison",
    height: int = 600,
    width: int = 900,
) -> go.Figure:
    """
    Plot multiple multivariate time series for comparison.

    Args:
        data_dict: Dict mapping series name to array of shape (timesteps, channels)
        channel_names: Names for each channel
        title: Plot title
        height: Plot height
        width: Plot width

    Raises:
        ValueError: when data_dict is empty or series have inconsistent shapes.
    """
    if not data_dict:
        raise ValueError("data_dict is empty — nothing to plot")

    series = []
    expected_channels = None
    for name, values in data_dict.items():
        arr = _as_2d(values, f"data_dict[{name!r}]")
        if expected_channels is None:
            expected_channels = arr.shape[1]
        elif arr.shape[1] != expected_channels:
            raise ValueError(
                f"series {name!r} has {arr.shape[1]} channels, "
                f"expected {expected_channels}"
            )
        series.append((str(name), arr))

    n_channels = expected_channels
    channel_names = _channel_names(channel_names, n_channels)

    fig = make_subplots(
        rows=n_channels,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        subplot_titles=channel_names,
    )

    colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown', 'pink', 'gray']

    for ch in range(n_channels):
        row = ch + 1
        for idx, (name, data) in enumerate(series):
            time_axis = np.arange(data.shape[0])
            kwargs = dict(
                x=time_axis,
                y=_gapify(data[:, ch]),
                mode='lines',
                name=name,  # hover label; hidden from legend via showlegend
                line=dict(color=colors[idx % len(colors)], width=1),
                showlegend=(ch == 0),
                legendgroup=name,
            )
            fig.add_trace(go.Scatter(**kwargs), row=row, col=1)

    fig.update_layout(
        title=title,
        height=height,
        width=width,
        hovermode='x unified',
        template='plotly_white',
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    fig.update_xaxes(title_text="Time Step", row=n_channels, col=1)

    return fig


def assert_serializable(fig: go.Figure) -> None:
    """
    Verifies a figure serializes to strict JSON without attribute containers
    set to null (the browser-side Plotly crash class) and without bare
    NaN/Infinity constants.

    Raises ValueError/AssertionError with a descriptive message when the
    figure would be unsafe to send to the browser.
    """
    import json as _json

    def _reject_constant(name: str):
        raise AssertionError(
            f"figure JSON contains non-finite constant {name!r} — "
            "it must be serialized as null (gap)"
        )

    payload = _json.loads(fig.to_json(), parse_constant=_reject_constant)

    for i, trace in enumerate(payload.get("data", [])):
        for key in ("marker", "line", "error_x", "error_y", "textfont", "hoverlabel"):
            if key in trace and trace[key] is None:
                raise AssertionError(
                    f"trace {i} has `{key}: null` — Plotly.js crashes on this"
                )


def plot_to_json(fig: go.Figure) -> str:
    """Convert plotly figure to JSON string for web frontend."""
    assert_serializable(fig)
    return fig.to_json()


def plot_to_html(fig: go.Figure, include_plotlyjs: bool = True) -> str:
    """Convert plotly figure to HTML string."""
    return fig.to_html(include_plotlyjs=include_plotlyjs, full_html=False)
