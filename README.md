# Time-Series Forecasting

FastAPI web application for multivariate time-series forecasting with GPU acceleration (CUDA and Apple Silicon MPS).

## Capabilities

- **Data generation**: Synthetic multivariate time series (sinusoidal, random walk, AR, mixed) with configurable trend, seasonality, and noise
- **Preprocessing**: Per-channel scaling (Standard, MinMax, Robust, differencing), sliding windows, train/validation/test splits
- **Models**: LSTM, GRU, Transformer (encoder/encoder-decoder), plus attention-augmented variants; shared `ModelConfig` interface
- **Training**: AdamW, MSE loss, LR schedulers (ReduceLROnPlateau, CosineAnnealing, OneCycleLR), gradient clipping, early stopping, checkpointing
- **Inference**: Autoregressive multi-step forecasting with inverse transform
- **Visualization**: Interactive Plotly charts via REST endpoints and browser UI
- **GPU**: Automatic CUDA detection (NVIDIA) and MPS detection (Apple Silicon) with CPU fallback

## Platform Support

| Platform | CPU | CUDA | MPS |
|----------|-----|------|-----|
| Windows 10/11 | ✅ | ✅ | N/A |
| Linux | ✅ | ✅ | N/A |
| macOS Intel | ✅ | ❌ | N/A |
| macOS Apple Silicon | ✅ | N/A | ✅ |
| WSL2 | ✅ | ✅* | N/A |
| Docker CPU | ✅ | N/A | N/A |
| Docker GPU | ✅ | ✅ | N/A |

*Requires NVIDIA drivers in WSL2

## Quick Start

```bash
# Clone and install
git clone https://github.com/aditya8281/TimeSeries-Forecast-ResearchProject
cd TimeSeries-Forecast-ResearchProject
uv sync

# Run (interactive GPU detection)
python run_app.py

# Force CPU
python run_app.py --no-cuda

# CI/CD (non-interactive)
python run_app.py --auto-yes
```

Open http://localhost:8000 for the web UI.

## Configuration

Environment variables (from `.env`):

| Variable | Default | Description |
|----------|---------|-------------|
| `HOST` | `0.0.0.0` | Bind address |
| `PORT` | `8000` | Port (auto-increments if busy) |
| `LOG_LEVEL` | `info` | Logging level |
| `DEVICE` | `auto` | `auto` \| `cuda` \| `mps` \| `cpu` |

Device selection:
- `auto`: CUDA → MPS → CPU
- `cuda`: Force NVIDIA CUDA (fails if unavailable)
- `mps`: Force Apple MPS (fails if unavailable)
- `cpu`: Force CPU

Model, training, and preprocessing defaults are defined in `src/config.py`, `src/models/config.py`, and `src/data/preprocessing.py`.

## Running

### Python Launcher (recommended)

```bash
python run_app.py              # Interactive
python run_app.py --auto-yes   # Non-interactive
python run_app.py --no-cuda    # Force CPU
python run_app.py --skip-deps  # Use existing .venv
python run_app.py --host 0.0.0.0 --port 8080
```

The launcher detects OS/GPU, installs `uv` if missing, runs `uv sync`, upgrades to CUDA PyTorch if NVIDIA GPU detected, finds a free port, and starts Uvicorn.

### Direct Uvicorn

```bash
uv run python -m src.main
# or
uv run uvicorn src.main:app --host 0.0.0.0 --port 8000 --reload
```

### Docker

**CPU (all platforms):**
```bash
docker compose up --build
# or
docker compose --profile cpu up --build
```

**GPU (Linux with NVIDIA GPU):**
```bash
# Requires NVIDIA Container Toolkit
docker compose -f docker-compose.yml -f docker-compose.gpu.yml --profile gpu up --build
```

**CPU fallback from GPU compose (macOS/Windows/no-GPU Linux):**
```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml --profile cpu up --build
```

**Override CUDA version:**
```bash
CUDA_VERSION=12.4 docker compose -f docker-compose.yml -f docker-compose.gpu.yml --profile gpu up --build
```

Build args: `PYTHON_VERSION`, `CUDA_VERSION`, `UBUNTU_VERSION`, `CUDA_INDEX_URL`.

## API Usage

```bash
# Generate synthetic data
curl -X POST http://localhost:8000/api/generate \
  -H "Content-Type: application/json" \
  -d '{"num_channels": 3, "num_timesteps": 400, "pattern": "mixed", "seed": 42}'

# Train and forecast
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

# Plotly JSON
curl -X POST http://localhost:8000/api/plot/forecast -d '{"data": [...]}'
curl -X POST http://localhost:8000/api/plot/training -d '{"data": [...]}'
```

**Endpoints:**

| Method | Path | Description |
|--------|------|-------------|
| GET | `/` | Web UI |
| POST | `/api/generate` | Synthetic data |
| POST | `/api/forecast` | Train + forecast (blocking) |
| POST | `/api/plot/forecast` | Forecast Plotly JSON |
| POST | `/api/plot/training` | Training curves Plotly JSON |
| GET | `/api/health` | Health + device |
| GET | `/api/device` | Detailed device info |
| GET | `/health` | Docker health check |

**Data format:** 2D array `[timesteps, channels]` (JSON list of lists). CSV upload: header optional, columns = channels.

## Testing

```bash
# Python tests
uv run pytest tests/ -v

# JavaScript tests (Node.js)
node --test tests/charts.test.mjs tests/api.test.mjs

# All
uv run pytest tests/ -q && node --test tests/charts.test.mjs tests/api.test.mjs
```

Coverage: 49 Python tests (models, API, preprocessing), 42 JS tests (CSV parsing, validation, Plotly).

## Known Limitations

1. **Blocking training**: `/api/forecast` runs synchronously; no streaming progress.
2. **Single-process**: One request at a time; no worker pool or queue.
3. **In-memory**: Full dataset loaded into RAM; no streaming for large files.
4. **No model persistence API**: Checkpoints saved to `checkpoints/best_model.pt` but no REST endpoint to load/resume.
5. **Single-node**: No multi-GPU or distributed training.

## License

MIT