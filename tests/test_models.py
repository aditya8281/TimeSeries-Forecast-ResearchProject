"""Tests for the split model package (one file per architecture).

Guards the refactor:
  * every architecture lives in its own module,
  * MODEL_REGISTRY drives create_model and matches ModelConfig's Literal types,
  * the legacy ``src.models.forecasting`` import path keeps working,
  * every registered model builds and produces the contract shape.
"""

import inspect
from pathlib import Path
from typing import get_args

import pytest
import torch
import torch.nn as nn

from src.models import (
    MODEL_REGISTRY,
    GRUForecaster,
    LSTMForecaster,
    ModelConfig,
    TransformerForecaster,
    count_parameters,
    create_model,
)
from src.models import config as config_module
from src.models import factory as factory_module
from src.models import forecasting as legacy_module
from src.models import gru as gru_module
from src.models import lstm as lstm_module
from src.models import transformer as transformer_module
from src.models.trainer import ForecastingTrainer, TrainingConfig
from src.utils import get_device

MODELS_DIR = Path(__file__).resolve().parent.parent / "src" / "models"


# ============================================================================
# Layout: one architecture per file
# ============================================================================

def test_each_model_has_its_own_file():
    for name in ("config", "lstm", "gru", "transformer", "factory", "trainer"):
        assert (MODELS_DIR / f"{name}.py").is_file(), f"src/models/{name}.py missing"


def test_model_classes_are_defined_in_their_own_modules():
    assert LSTMForecaster.__module__ == "src.models.lstm"
    assert GRUForecaster.__module__ == "src.models.gru"
    assert TransformerForecaster.__module__ == "src.models.transformer"
    assert ModelConfig.__module__ == "src.models.config"


def test_model_source_files_stay_small():
    """The whole point of the split: no monolithic model file again."""
    for name in ("lstm", "gru", "transformer"):
        lines = (MODELS_DIR / f"{name}.py").read_text(encoding="utf-8").count("\n")
        assert lines < 400, f"{name}.py grew to {lines} lines — split it further"


# ============================================================================
# Registry
# ============================================================================

def test_registry_matches_model_config_literal():
    allowed = set(get_args(ModelConfig.__annotations__["model_type"]))
    assert set(MODEL_REGISTRY) == allowed


def test_registry_entries_are_nn_modules():
    for name, cls in MODEL_REGISTRY.items():
        assert issubclass(cls, nn.Module), f"{name} is not an nn.Module"


@pytest.mark.parametrize("model_type", sorted(MODEL_REGISTRY))
def test_create_model_builds_registered_model(model_type):
    device = get_device()
    config = ModelConfig(model_type=model_type, input_size=3, hidden_size=32,
                         forecast_horizon=7, nhead=4, transformer_layers=1)
    model = create_model(config, device)

    assert isinstance(model, MODEL_REGISTRY[model_type])
    x = torch.randn(4, 20, 3).to(device)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (4, 7, 3)
    assert torch.isfinite(out).all()
    assert count_parameters(model) > 0


def test_unknown_model_type_raises_meaningful_error():
    device = get_device()
    config = ModelConfig()
    config.model_type = "tcn"  # not registered
    with pytest.raises(ValueError, match="Unknown model type"):
        create_model(config, device)


def test_factory_module_owns_the_registry():
    assert factory_module.MODEL_REGISTRY is MODEL_REGISTRY


# ============================================================================
# Legacy import path (backward compatibility)
# ============================================================================

def test_legacy_forecasting_module_reexports_everything():
    assert legacy_module.ModelConfig is ModelConfig
    assert legacy_module.LSTMForecaster is LSTMForecaster
    assert legacy_module.GRUForecaster is GRUForecaster
    assert legacy_module.TransformerForecaster is TransformerForecaster
    assert legacy_module.create_model is create_model
    assert legacy_module.count_parameters is count_parameters
    assert legacy_module.MODEL_REGISTRY is MODEL_REGISTRY
    assert callable(legacy_module.PositionalEncoding)


def test_legacy_import_statement_works():
    # the exact import style used by older code / external scripts
    from src.models.forecasting import (  # noqa: F401
        GRUForecaster,
        LSTMForecaster,
        ModelConfig,
        TransformerForecaster,
        create_model,
    )


def test_trainer_imports_from_new_modules():
    import src.models.trainer as trainer_module

    trainer_source = inspect.getsource(trainer_module)
    # trainer must not depend on the legacy facade anymore
    assert "from src.models.forecasting" not in trainer_source
    assert "from src.models.config import" in trainer_source
    assert "from src.models.factory import" in trainer_source
    assert ForecastingTrainer is not None


# ============================================================================
# Adding a model stays a two-step change
# ============================================================================

def test_registry_documentation_documents_how_to_add_models():
    doc = factory_module.__doc__ or ""
    assert "MODEL_REGISTRY" in doc
    assert "src/models/<name>.py" in doc
