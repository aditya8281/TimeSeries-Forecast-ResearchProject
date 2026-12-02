"""Regression tests for src/utils/visualization.py.

Covers the browser-facing contract of the Python plot builders:
  * inputs are validated with meaningful ValueErrors (no opaque shape crashes)
  * figures serialize to strict JSON with no `marker`/`line: null` containers
    (the Plotly.js `Cannot use 'in' operator ...` crash class)
  * NaN/Infinity data serializes as `null` (rendered as gaps)
  * empty/partial metrics produce usable figures instead of exceptions
"""

import json

import numpy as np
import pytest

from src.utils.visualization import (
    create_forecast_plot,
    create_training_curves_plot,
    create_multivariate_comparison_plot,
    assert_serializable,
    plot_to_json,
)


def _parse_strict(fig):
    """Parses figure JSON, rejecting bare NaN/Infinity constants."""

    def _reject(name):
        raise AssertionError(f"non-finite JSON constant {name!r} emitted")

    return json.loads(fig.to_json(), parse_constant=_reject)


# ============================================================================
# create_forecast_plot
# ============================================================================

@pytest.mark.parametrize("n_channels", [1, 3, 10])
def test_forecast_plot_channel_counts(n_channels):
    timesteps = 50
    horizon = 8
    hist = np.random.randn(timesteps, n_channels)
    preds = np.random.randn(4, horizon, n_channels)
    targets = np.random.randn(4, horizon, n_channels)
    future = np.random.randn(10, n_channels)

    fig = create_forecast_plot(hist, preds, targets, future)
    payload = _parse_strict(fig)

    # historical + predicted + actual + forecast per channel
    assert len(payload["data"]) == 4 * n_channels
    assert_serializable(fig)
    for trace in payload["data"]:
        assert "marker" not in trace or trace["marker"] is not None
        assert "line" not in trace or trace["line"] is not None


def test_forecast_plot_without_optional_segments():
    hist = np.random.randn(30, 2)
    fig = create_forecast_plot(hist, predictions=None, targets=None, future_forecast=None)
    payload = _parse_strict(fig)
    assert len(payload["data"]) == 2  # historical only
    assert_serializable(fig)


def test_forecast_plot_empty_predictions_are_skipped():
    hist = np.random.randn(30, 2)
    fig = create_forecast_plot(hist, predictions=[], targets=[], future_forecast=[])
    payload = _parse_strict(fig)
    assert len(payload["data"]) == 2


def test_forecast_plot_nan_values_become_null_gaps():
    hist = np.random.randn(30, 2)
    hist[5, 0] = np.nan
    hist[6, 1] = np.inf
    fig = create_forecast_plot(hist, predictions=None)
    payload = _parse_strict(fig)
    y0 = payload["data"][0]["y"]
    y1 = payload["data"][1]["y"]
    # non-finite values must arrive as JSON null (gap), never NaN/Infinity
    assert isinstance(y0, list), "gapified y must serialize as a JSON array"
    assert isinstance(y1, list)
    assert y0[5] is None
    assert y1[6] is None
    # neighbouring points survive
    assert isinstance(y0[4], float)
    assert isinstance(y1[7], float)
    assert_serializable(fig)


@pytest.mark.parametrize(
    "bad_hist, message",
    [
        (np.empty((0, 3)), "empty"),
        (np.empty((10, 0)), "empty"),
        (np.zeros((10, 2, 3)), "2-D"),
        ([], "empty"),
        ([[1, 2], [3]], "rectangular"),
    ],
)
def test_forecast_plot_invalid_history_raises_value_error(bad_hist, message):
    with pytest.raises(ValueError, match=message):
        create_forecast_plot(bad_hist, predictions=None)


def test_forecast_plot_channel_count_mismatch_raises():
    hist = np.random.randn(30, 3)
    with pytest.raises(ValueError, match="channel"):
        create_forecast_plot(hist, predictions=np.random.randn(2, 5, 2))
    with pytest.raises(ValueError, match="channel"):
        create_forecast_plot(hist, predictions=None, future_forecast=np.random.randn(5, 4))


def test_forecast_plot_channel_names_padded_and_truncated():
    hist = np.random.randn(20, 3)
    short = create_forecast_plot(hist, predictions=None, channel_names=["A"])
    assert "Channel 2" in short.layout.annotations[1].text

    long = create_forecast_plot(
        hist, predictions=None, channel_names=["A", "B", "C", "D", "E"]
    )
    assert len(long.layout.annotations) == 3


# ============================================================================
# create_training_curves_plot
# ============================================================================

def _metrics(epochs=5, **overrides):
    loss = [1.0 / (i + 1) for i in range(epochs)]
    base = {
        "train_loss": loss,
        "val_loss": [v * 1.1 for v in loss],
        "train_mae": [v * 0.5 for v in loss],
        "val_mae": [v * 0.55 for v in loss],
        "train_rmse": [v * 0.7 for v in loss],
        "val_rmse": [v * 0.77 for v in loss],
        "learning_rates": [0.001] * epochs,
        "epoch_times": [1.0] * epochs,
        "best_epoch": 3,
        "best_val_loss": loss[-1] * 1.1,
    }
    base.update(overrides)
    return base


def test_training_curves_full_metrics():
    fig = create_training_curves_plot(_metrics())
    payload = _parse_strict(fig)
    # 7 series (loss x2, mae x2, rmse x2, lr) + vlines are layout shapes
    assert len(payload["data"]) == 7
    assert_serializable(fig)


def test_training_curves_missing_and_mismatched_series_skipped():
    m = _metrics()
    del m["val_loss"]                  # missing key
    m["train_mae"] = [1, 2]            # wrong length
    m["val_rmse"] = None               # null series
    m["learning_rates"] = "garbage"    # non-list

    fig = create_training_curves_plot(m)
    payload = _parse_strict(fig)
    names = [t.get("name") for t in payload["data"]]
    assert "Train Loss" in names
    assert "Val Loss" not in names
    assert "Train MAE" not in names
    assert "Val RMSE" not in names
    assert "LR" not in names
    assert_serializable(fig)


def test_training_curves_missing_train_loss_raises():
    with pytest.raises(ValueError, match="train_loss"):
        create_training_curves_plot({})
    with pytest.raises(ValueError, match="train_loss"):
        create_training_curves_plot({"train_loss": []})


def test_training_curves_dict_and_object_metrics():
    class M:
        train_loss = [1.0, 0.5]
        val_loss = [1.1, 0.6]
        best_epoch = 2

    for metrics in (_metrics(2), M()):
        fig = create_training_curves_plot(metrics)
        assert_serializable(fig)


def test_training_curves_invalid_best_epoch_ignored():
    for best in (0, -1, 99, 2.5, None, "three"):
        fig = create_training_curves_plot(_metrics(4, best_epoch=best))
        assert_serializable(fig)
        # no vertical line shapes for invalid best epochs
        if not isinstance(best, int) or not (0 < best <= 4):
            assert not fig.layout.shapes


def test_training_curves_nan_metrics_become_null():
    m = _metrics(4, train_loss=[1.0, float("nan"), 0.5, 0.25])
    fig = create_training_curves_plot(m)
    payload = _parse_strict(fig)
    train = next(t for t in payload["data"] if t.get("name") == "Train Loss")
    assert train["y"][1] is None
    assert_serializable(fig)


# ============================================================================
# create_multivariate_comparison_plot
# ============================================================================

def test_comparison_plot_basic():
    data = {
        "a": np.random.randn(40, 3),
        "b": np.random.randn(40, 3),
    }
    fig = create_multivariate_comparison_plot(data)
    payload = _parse_strict(fig)
    # 2 series x 3 channels
    assert len(payload["data"]) == 6
    # no null names (hidden legend entries omit the key instead)
    for trace in payload["data"]:
        assert trace.get("name") is not None
    assert_serializable(fig)


def test_comparison_plot_empty_dict_raises():
    with pytest.raises(ValueError, match="empty"):
        create_multivariate_comparison_plot({})


def test_comparison_plot_inconsistent_channels_raise():
    with pytest.raises(ValueError, match="channel"):
        create_multivariate_comparison_plot({
            "a": np.random.randn(40, 3),
            "b": np.random.randn(40, 2),
        })


def test_comparison_plot_ragged_series_raise():
    with pytest.raises(ValueError, match="rectangular"):
        create_multivariate_comparison_plot({"a": [[1, 2], [3]]})


# ============================================================================
# assert_serializable / plot_to_json guard
# ============================================================================

def test_assert_serializable_rejects_null_containers():
    class FakeFigure:
        def to_json(self):
            return json.dumps({"data": [{"x": [1], "y": [2], "marker": None}]})

    with pytest.raises(AssertionError, match="marker"):
        assert_serializable(FakeFigure())


def test_assert_serializable_rejects_bare_nan():
    class FakeFigure:
        def to_json(self):
            return '{"data": [{"x": [1], "y": [NaN]}]}'

    with pytest.raises(AssertionError, match="non-finite"):
        assert_serializable(FakeFigure())


def test_plot_to_json_round_trips():
    fig = create_forecast_plot(np.random.randn(30, 2), predictions=None)
    text = plot_to_json(fig)
    parsed = json.loads(text)
    assert parsed["data"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
