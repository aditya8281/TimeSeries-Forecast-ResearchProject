# Time-Series Forecasting

A FastAPI-based web application for multivariate time-series forecasting with GPU acceleration support. The project provides a complete pipeline: synthetic data generation, configurable preprocessing, multiple neural network architectures (LSTM, GRU, Transformer), training with early stopping and learning rate scheduling, and interactive visualization via Plotly.

## Capabilities

- **Data generation**: Synthetic multivariate time series with configurable patterns (sinusoidal, random walk, AR, mixed), trend, seasonality, and noise
- **Preprocessing**: Per-channel scaling (Standard, MinMax, Robust), differencing for non-stationary data, sliding window sequence generation with configurable stride, train/validation/test splits
- **Models**: LSTM, GRU, Transformer (encoder-only or encoder-decoder), plus attention-augmented variants; all share a common `ModelConfig` interface
- **Training**: AdamW optimizer, MSE loss, multiple LR schedulers (ReduceLROnPlateau, CosineAnnealing, OneCycleLR), gradient clipping, early stopping, checkpointing
- **Inference**: Autoregressive multi-step forecasting with inverse transform to original scale
- **Visualization**: Interactive Plotly charts served via REST endpoints and a browser UI
- **GPU support**: Automatic CUDA detection with CPU fallback; Windows launcher script handles CUDA PyTorch installation

## Architecture

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│   Web UI        │     │   FastAPI        │     │   PyTorch       │
│   (Plotly.js)   │────▶│   REST API       │────▶│   Models        │
└─────────────────┘     └────────┬─────────┘     └────────┬────────┘
                                 │                      │
                    ┌────────────┼────────────┐          │
                    ▼            ▼            ▼          ▼
               ┌─────────┐  ┌───────────┐ ┌────────┐ ┌─────────┐
               │ Data    │  │ Models    │ │ Trainer│ │ Device  │
               │ Pipeline│  │ (LSTM/    │ │ Loop   │ │ Manager │
               │         │  │  GRU/     │ │        │ │         │
               │         │  │  Transf.) │ │        │ │         │
               └─────────┘  └───────────┘ └────────┘ └─────────┘
```

**Request flow** (`POST /api/forecast`):
1. Validate input payload as rectangular 2D array (timesteps × channels)
2. Preprocess: fit per-channel scaler → create sliding windows → train/val/test split → DataLoaders
3. Instantiate model from registry via `ModelConfig` → `ForecastingTrainer`
4. Training loop with validation, LR scheduling, early stopping
5. Test set evaluation + inverse transform
6. Autoregressive future forecast
6. Return predictions, targets, future forecast, metrics, device/model info

## Technology Stack

| Layer | Technology |
|-------|------------|
| API   | FastAPI 0.165+, Uvicorn |
| ML    | PyTorch 2.1+, NumPy, scikit-learn |
| Data  | pandas, NumPy |
| Viz   | Plotly.js 7.2+ (served as static ES modules) |
| Config| Pydantic Settings, python-dotenv |
| Packaging | uv, pyproject.toml |
| Container | Docker multi-stage (CPU/GPU) |

## Repository Structure

```
timeseries-forecast/
├── .python-version          # uv Python pin (3.11)
├── .env.example             # Configuration template
├── .gitignore
├── pyproject.toml           # Project metadata, dependencies, tool config
├── uv.lock                  # Locked dependencies
├── requirements.txt         # pip-compatible export
├── run_app.py               # Cross-platform launcher (OS/GPU detection, uv sync, port allocation)
├── Dockerfile               # Multi-stage: cpu | gpu targets
├── docker-compose.yml       # CPU deployment
├── docker-compose.gpu.yml   # GPU override (NVIDIA runtime)
├── src/
│   ├── main.py              # FastAPI app, lifespan, static files, port resolution
│   ├── config.py            # Pydantic Settings (.env → Settings)
│   ├── models/
│   │   ├── config.py        # ModelConfig dataclass (all architectures)
│   │   ├── base.py          # Shared: LayerNorm, ResidualBlock, AttentionBlock, OutputHead
│   │   ├── lstm.py          # LSTMForecaster (+ attention variant)
│   │   ├── gru.py           # GRUForecaster (+ attention variant)
│   │   ├── transformer.py   # TransformerForecaster (encoder / encoder-decoder)
│   │   ├── factory.py       # MODEL_REGISTRY, create_model()
│   │   ├── forecasting.py   # Legacy re-exports
│   │   └── trainer.py       # ForecastingTrainer, TrainingConfig, TrainingMetrics
│   ├── data/
│   │   ├── generator.py     # Synthetic data (sinusoidal, RW, AR, mixed)
│   │   ├── preprocessing.py # Scalers, differencing, sequences, splits
│   │   └── dataset.py       # PyTorch Dataset/DataLoader
│   ├── api/
│   │   ├── routes.py        # REST endpoints
│   │   └── schemas.py       # Pydantic request/response models
│   ├── utils/
│   │   ├── device.py        # DeviceManager (CUDA/CPU, memory info)
│   │   └── visualization.py # Plotly figure factories
│   ├── static/              # ES modules (app.js, api.js, charts.js, styles.css)
│   └── templates/
│       └── index.html       # Jinja2 template for web UI
└── tests/
    ├── test_models.py       # Model registry, forward passes, config validation
    ├── test_app.py          # API integration tests
    ├── test_visualization.py# Plotly output validation
    ├── charts.test.mjs      # JS chart builder unit tests (Node)
    └── api.test.mjs         # JS API utility tests (Node)
```

## Prerequisites

- **Python 3.11** (pinned in `.python-version` for uv)
- **uv** ([install](https://github.com/astral-sh/uv): `curl -LsSf https://astral.sh/uv/install.sh | sh`)
- **NVIDIA GPU + CUDA 12.x drivers** (optional, for GPU acceleration)
- **Docker + NVIDIA Container Toolkit** (optional, for containerized GPU deployment)

## Installation

```bash
# Clone
git clone <repository-url>
cd timeseries-forecast

# Install dependencies (creates .venv with CPU PyTorch)
uv sync

# For GPU: install CUDA PyTorch in the environment
# Windows: run_app.py handles this interactively
# Linux/macOS:
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

## Configuration

Environment variables (loaded from `.env`, see `.env.example`):

| Variable | Default | Description |
|----------|---------|-------------|
| `HOST` | `0.0.0.0` | Server bind address |
| `PORT` | `8000` | Preferred port (auto-increments if busy) |
| `LOG_LEVEL` | `info` | Logging level |
| `DEVICE` | `auto` | `auto` \| `cuda` \| `cpu` |
| `DEFAULT_MODEL_TYPE` | `lstm` | `lstm` \| `gru` \| `transformer` |
| `DEFAULT_HIDDEN_SIZE` | `128` | Model hidden dimension |
| `DEFAULT_NUM_LAYERS` | `3` | Recurrent/Transformer layers |
| `DEFAULT_DROPOUT` | `0.2` | Dropout probability |
| `DEFAULT_LEARNING_RATE` | `0.001` | Optimizer LR |
| `DEFAULT_BATCH_SIZE` | `32` | Training batch size |
| `DEFAULT_EPOCHS` | `100` | Max training epochs |
| `DEFAULT_SEQUENCE_LENGTH` | `50` | Input window size |
| `DEFAULT_FORECAST_HORIZON` | `20` | Prediction horizon |
| `DEFAULT_TRAIN_SPLIT` | `0.8` | Train fraction |

## Running the Application

### Option 1: Python launcher (recommended)

```bash
# Interactive (prompts for CUDA install if GPU detected)
python run_app.py

# Non-interactive (CI/CD)
python run_app.py --auto-yes

# Force CPU
python run_app.py --no-cuda

# Skip dependency sync
python run_app.py --skip-deps
```

The launcher:
1. Detects OS and GPU (via `nvidia-smi`)
2. Checks `uv` availability
3. Runs `uv sync` (pins Python 3.11)
4. Detects CUDA PyTorch in `.venv`; offers upgrade if GPU present
5. Finds free port (starts at 8000)
6. Starts Uvicorn via `uv run`
7. Prints both `http://localhost:PORT` and `http://LAN_IP:PORT`

### Option 2: Direct Uvicorn

```bash
uv run python -m src.main
# or
uv run uvicorn src.main:app --host 0.0.0.0 --port 8000 --reload
```

### Option 3: Docker

```bash
# CPU
docker compose up --build

# GPU (requires NVIDIA Container Toolkit)
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

The Dockerfile uses multi-stage builds:
- `cpu` target: `python:3.11-slim` + PyPI PyTorch
- `gpu` target: `nvidia/cuda:12.1-runtime-ubuntu22.04` + CUDA PyTorch from `download.pytorch.org/whl/cu121`

## Usage

### Web UI

Open `http://localhost:8000` (or the printed LAN URL). The interface provides:

1. **Dataset tab**: Generate synthetic data or upload CSV (columns = channels, rows = timesteps)
2. **Preprocessing tab**: Choose scaler, sequence length, horizon, train/val split, stride, augmentation
3. **Model tab**: Select architecture (LSTM, GRU, Transformer, LSTM+Attn, GRU+Attn), configure hyperparameters
4. **Training tab**: Set epochs, batch size, LR scheduler, early stopping, gradient clipping
5. **Start Training**: Runs `/api/forecast`, displays live progress, renders Plotly charts on completion
6. **Results tab**: Forecast plot (historical + predictions + future), training curves (log-scale loss/MAE/RMSE)

### REST API

```bash
# Generate synthetic data
curl -X POST http://localhost:8000/api/generate \
  -H "Content-Type: application/json" \
  -d '{"num_channels": 3, "num_timesteps": 400, "pattern": "mixed", "seed": 42}'

# Train and forecast (with custom config)
curl -X POST http://localhost:8000/api/forecast \
  -H "Content-Type: application/json" \
  -d '{
    "data": [[0.1, 0.2, 0.3], [0.2, 0.3, 0.4], ...],
    "preprocessing": {"scaler_type": "standard", "sequence_length": 50, "forecast_horizon": 20},
    "model": {"model_type": "lstm", "hidden_size": 128, "num_layers": 3},
    "forecast_steps": 20
  }'

# Health check
curl http://localhost:8000/api/health

# Device info
curl http://localhost:8000/api/device

# Plotly JSON for custom rendering
curl -X POST http://localhost:8000/api/plot/forecast -d '{"data": [...]}'
curl -X POST http://localhost:8000/api/plot/training -d '{"data": [...]}'
```

**Key endpoints**:

| Method | Path | Description |
|--------|------|-------------|
| GET | `/` | Web UI (HTML) |
| POST | `/api/generate` | Synthetic data generation |
| POST | `/api/forecast` | Train + forecast (blocking) |
| POST | `/api/plot/forecast` | Forecast Plotly JSON |
| POST | `/api/plot/training` | Training curves Plotly JSON |
| GET | `/api/health` | Health + device |
| GET | `/api/device` | Detailed device info |
| GET | `/health` | Docker health check |

## Data Format

Input data: **2D array** `[timesteps, channels]` (JSON list of lists). Example 3-channel, 5-timestep:

```json
[[0.1, 0.2, 0.3], [0.2, 0.3, 0.4], [0.3, 0.4, 0.5], [0.4, 0.5, 0.6], [0.5, 0.6, 0.7]]
```

CSV upload: header row optional, columns = channels.

## Model Configuration

All models share `ModelConfig` (see `src/models/config.py`). Architecture-specific fields are ignored by models that don't use them.

| Parameter | Type | Default | Applies To |
|-----------|------|---------|------------|
| `model_type` | `lstm\|gru\|transformer\|lstm_attn\|gru_attn` | `lstm` | All |
| `hidden_size` | int | 128 | All |
| `num_layers` | int | 3 | All |
| `dropout` | float | 0.2 | All |
| `forecast_horizon` | int | 20 | All |
| `use_layer_norm` | bool | true | LSTM/GRU |
| `use_residual` | bool | true | LSTM/GRU |
| `bidirectional` | bool | false | LSTM/GRU |
| `activation` | `relu\|gelu\|tanh\|silu` | `gelu` | LSTM/GRU |
| `attention_type` | `none\|self\|cross\|multi_scale` | `self` | LSTM/GRU (attn variants) |
| `output_head_type` | `linear\|mlp\|residual` | `mlp` | All |
| `nhead` | int | 8 | Transformer |
| `dim_feedforward` | int | 512 | Transformer |
| `transformer_layers` | int | 4 | Transformer |
| `transformer_dropout` | float | 0.1 | Transformer |
| `use_transformer_decoder` | bool | true | Transformer |
| `learnable_pos_enc` | bool | false | Transformer |

## Training Configuration

| Parameter | Type | Default |
|-----------|------|---------|
| `learning_rate` | float | 0.001 |
| `weight_decay` | float | 1e-4 |
| `epochs` | int | 100 |
| `batch_size` | int | 32 |
| `patience` | int | 15 |
| `min_delta` | float | 1e-5 |
| `scheduler` | `cosine\|plateau\|onecycle\|none` | `plateau` |
| `gradient_clip` | float | 1.0 |

## Preprocessing Configuration

| Parameter | Type | Default |
|-----------|------|---------|
| `scaler_type` | `standard\|minmax\|robust\|none\|differencing` | `standard` |
| `sequence_length` | int | 50 |
| `forecast_horizon` | int | 20 |
| `train_split` | float | 0.8 |
| `val_split` | float | 0.1 |
| `stride` | int | 1 |
| `augment_train` | bool | false |
| `noise_std` | float | 0.01 |

## Testing

```bash
# Python tests (pytest)
uv run pytest tests/ -v

# JavaScript tests (Node.js --test)
node --test tests/charts.test.mjs tests/api.test.mjs

# All
uv run pytest tests/ -q && node --test tests/charts.test.mjs tests/api.test.mjs
```

**Coverage**:
- 49 Python tests: model registry, config validation, forward passes, training loop, legacy imports, data preprocessing
- 42 JavaScript tests: CSV parsing, data validation, Plotly trace sanitization, chart builders, layouts, regression tests for Plotly 2.27 crashes

## Known Limitations

1. **Blocking training**: `/api/forecast` runs the full training loop synchronously in the request handler. No WebSocket/SSE progress streaming; the UI simulates progress.
2. **Single-process**: No worker pool, message queue, or distributed training. One request at a time in development mode.
3. **Memory**: Entire dataset loaded into RAM; no streaming/chunked preprocessing for large files.
4. **CUDA version coupling**: GPU Docker target hardcodes CUDA 12.1; host driver must be ≥ 525.60.13.
5. **No model persistence API**: Checkpoints saved to `checkpoints/best_model.pt` but no REST endpoint to load/resume.
6. **Single-node only**: No multi-GPU (DataParallel/DDP) or distributed training support.
7. **Plotly version**: Tested against 7.2+; older versions may have trace validation issues.

## License

MIT