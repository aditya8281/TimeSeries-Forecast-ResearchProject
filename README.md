# Time-Series Forecasting

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.109%2B-009688)](https://fastapi.tiangolo.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C)](https://pytorch.org/)
[![uv](https://img.shields.io/badge/uv-0.1%2B-purple)](https://github.com/astral-sh/uv)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

A fully offline, cross-platform time-series forecasting web application with GPU acceleration support. Built for researchers and practitioners who need to experiment with deep learning architectures for multivariate time-series prediction without cloud dependencies.

## ✨ Features

- **Multivariate Time-Series Support** — Process multiple aligned channels (e.g., 400 timesteps × 3 channels) with configurable sequence/horizon lengths
- **Synthetic Data Generator** — Create reproducible time series with configurable patterns (sinusoidal, random walk, AR, mixed), trends, seasonality, and noise
- **GPU Acceleration** — Automatic CUDA detection with CPU fallback; Windows launcher (`run_app.bat`) offers one-click CUDA PyTorch installation
- **Interactive Web UI** — Plotly-based visualizations for historical data, predictions, targets, and future forecasts with per-channel toggles
- **Multiple Architectures** — LSTM, GRU, Transformer (encoder/encoder-decoder), plus attention-augmented variants
- **Modern Model Improvements** — LayerNorm, residual connections, bidirectional RNNs, flexible output heads (Linear/MLP/Residual), self-attention blocks, learnable positional encodings
- **Full Training Pipeline** — AdamW optimizer, multiple LR schedulers (Cosine, ReduceLROnPlateau, OneCycleLR), gradient clipping, early stopping, checkpointing
- **Data Preprocessing** — Per-channel Standard/MinMax/Robust scaling, differencing for non-stationary data, configurable train/val/test splits, stride, data augmentation
- **Comprehensive Metrics** — MSE, MAE, RMSE tracked per epoch with training curves (log-scale loss, MAE, RMSE)
- **REST API** — FastAPI endpoints for generation, training, forecasting, health checks, and Plotly chart JSON
- **Fully Offline** — No cloud APIs or external services required at runtime
- **Cross-Platform** — Windows, Linux, macOS; Docker support with GPU compose override

## 🏗 Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────┐
│                           Web UI (Browser)                              │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐   │
│  │  Dataset    │  │   Model     │  │  Training   │  │  Results    │   │
│  │  Config     │  │  Config     │  │  Config     │  │  / Plots    │   │
│  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘   │
└─────────┼────────────────┼────────────────┼────────────────┼──────────┘
          │                │                │                │
          ▼                ▼                ▼                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                        FastAPI Backend                                  │
│  ┌────────────┐ ┌────────────┐ ┌────────────┐ ┌────────────────────┐  │
│  │ /generate  │ │ /forecast  │ │  /health   │ │ /plot/forecast     │  │
│  │ /plot/     │ │ /plot/     │ │ /device    │ │ /plot/training     │  │
│  │ training   │ │            │ │            │ │                    │  │
│  └────────────┘ └────────────┘ └────────────┘ └────────────────────┘  │
└────────────────────────────────┬──────────────────────────────────────┘
                                 │
          ┌──────────────────────┼──────────────────────┐
          ▼                      ▼                      ▼
┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐
│  Data Module    │  │  Models Module  │  │  Trainer Module │
│  • Generator    │  │  • LSTM         │  │  • TrainingLoop │
│  • Preprocessing│  │  • GRU          │  │  • Schedulers   │
│  • Dataset      │  │  • Transformer  │  │  • EarlyStop    │
│  • DataLoaders  │  │  • Factory      │  │  • Checkpoints  │
└─────────────────┘  └─────────────────┘  └─────────────────┘
          │                      │                      │
          ▼                      ▼                      ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                      PyTorch + CUDA (Device Manager)                    │
└─────────────────────────────────────────────────────────────────────────┘
```

## 🚀 Quick Start

### Prerequisites

- **Python 3.11 or 3.12**
- **[uv](https://github.com/astral-sh/uv)** — Fast Python package installer (recommended) or pip
- **NVIDIA GPU + CUDA 12.x** (optional, for GPU acceleration)

### Installation

```bash
# 1. Install uv (if not already installed)
# Windows (PowerShell):
irm https://astral.sh/uv/install.ps1 | iex
# macOS/Linux:
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Clone the repository
git clone https://github.com/yourusername/timeseries-forecast.git
cd timeseries-forecast

# 3. Create virtual environment and install dependencies
uv sync

# 4. (Optional) Enable GPU support
# Windows: run the launcher - detects GPU and offers CUDA PyTorch install
.\run_app.bat

# Linux/macOS: manual install for your CUDA version
# See https://pytorch.org/get-started/locally/
uv pip install torch --index-url https://download.pytorch.org/whl/cu121
```

> **Note:** `uv sync` installs the CPU build of PyTorch pinned in `uv.lock`. If you install CUDA PyTorch manually, run the launcher again (`run_app.bat` on Windows) — it re-checks on every start and re-offers the CUDA install if needed.

### Running the Application

```bash
# Windows (recommended): GPU check + optional CUDA PyTorch install + start
.\run_app.bat

# Development mode (auto-reload)
uv run python -m src.main

# Or directly with uvicorn
uv run uvicorn src.main:app --host 0.0.0.0 --port 8000 --reload
```

Open **http://localhost:8000** in your browser.

## 📖 Usage Workflow

### 1. Prepare Data
- **Generate synthetic data** via the "Dataset" sidebar tab: configure channels, timesteps, pattern type, noise, trend, seasonality
- **Or upload a CSV** — columns = channels, rows = timesteps (header row optional)

### 2. Configure Preprocessing
- **Scaler**: Standard (z-score), MinMax [-1,1], Robust (median/IQR), Differencing (1st order), or None
- **Sequence Length**: Input window size (10–500)
- **Forecast Horizon**: Steps to predict per sample (1–200)
- **Train/Val Split**: e.g., 0.8 / 0.1 (test gets the remainder)
- **Stride**: Step between sequences (1–10)
- **Augmentation**: Optional Gaussian noise on training samples

### 3. Choose Model & Hyperparameters
| Model | Best For |
|-------|----------|
| **LSTM** | General-purpose sequential modeling |
| **GRU** | Faster training, similar to LSTM |
| **Transformer** | Long-range dependencies, attention |
| **LSTM+Attn** | LSTM with self-attention over sequence |
| **GRU+Attn** | GRU with self-attention over sequence |

Key hyperparameters exposed in UI:
- Hidden size (16–1024), Layers (1–8), Dropout (0–0.5)
- Activation: GELU / ReLU / SiLU / Tanh
- Bidirectional RNN, LayerNorm, Residual connections
- Output head: Linear / MLP / Residual MLP
- Transformer: heads, FFN dim, layers, dropout, encoder-decoder mode, learnable pos encoding

### 4. Configure Training
- Batch size (8–512), Epochs (1–1000)
- Weight decay, Gradient clipping
- LR Scheduler: Plateau / Cosine / OneCycle / None
- Early stopping: Patience (1–50), Min delta

### 5. Train & Visualize
- Click **"Start Training"** — live metrics update in the Training tab
- View **Forecast** tab: historical data, last-sample predictions vs actuals, future forecast
- View **Training** tab: log-scale loss/MAE/RMSE curves with best-epoch marker
- Download results: forecast CSV, plot PNG, dataset CSV

## 🔌 API Reference

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Web UI (HTML) |
| `/api/generate` | POST | Generate synthetic data |
| `/api/forecast` | POST | Train model + forecast |
| `/api/plot/forecast` | POST | Forecast Plotly JSON |
| `/api/plot/training` | POST | Training curves Plotly JSON |
| `/api/health` | GET | Health check |
| `/api/device` | GET | Device info (CPU/CUDA) |
| `/health` | GET | Docker health check |
| `/docs` | GET | FastAPI Swagger UI |

### Example: Generate Data
```bash
curl -X POST http://localhost:8000/api/generate \
  -H "Content-Type: application/json" \
  -d '{"num_channels": 3, "num_timesteps": 400, "pattern": "mixed", "seed": 42}'
```

### Example: Forecast
```bash
curl -X POST http://localhost:8000/api/forecast \
  -H "Content-Type: application/json" \
  -d '{
    "data": [[0.1, 0.2, 0.3], [0.2, 0.3, 0.4], ...],
    "preprocessing": {"scaler_type": "standard", "sequence_length": 50, "forecast_horizon": 20},
    "model": {"model_type": "lstm", "hidden_size": 128, "num_layers": 3},
    "forecast_steps": 20
  }'
```

## 🐳 Docker Deployment

```bash
# CPU-only
docker-compose up --build

# GPU (NVIDIA Container Toolkit required)
docker-compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

The Docker image uses the same `run_app.bat` logic for CUDA detection on Windows containers, or you can pre-bake CUDA PyTorch in the Dockerfile for Linux.

## ⚙️ Configuration

Environment variables (`.env` file, copy from `.env.example`):

| Variable | Default | Description |
|----------|---------|-------------|
| `HOST` | `0.0.0.0` | Server bind address |
| `PORT` | `8000` | Server port |
| `LOG_LEVEL` | `info` | Logging level |
| `DEVICE` | `auto` | `auto` \| `cuda` \| `cpu` |
| `DEFAULT_MODEL_TYPE` | `lstm` | Default model architecture |
| `DEFAULT_HIDDEN_SIZE` | `128` | Default hidden dimension |
| `DEFAULT_NUM_LAYERS` | `3` | Default number of layers |
| `DEFAULT_DROPOUT` | `0.2` | Default dropout rate |
| `DEFAULT_LEARNING_RATE` | `0.001` | Default learning rate |
| `DEFAULT_BATCH_SIZE` | `32` | Default batch size |
| `DEFAULT_EPOCHS` | `100` | Default training epochs |
| `DEFAULT_SEQUENCE_LENGTH` | `50` | Default input window |
| `DEFAULT_FORECAST_HORIZON` | `20` | Default prediction horizon |
| `DEFAULT_TRAIN_SPLIT` | `0.8` | Default train fraction |

## 🧪 Testing

```bash
# Python tests (pytest)
uv run pytest tests/ -v

# JavaScript tests (Node.js --test)
node --test tests/charts.test.mjs tests/api.test.mjs

# All tests
uv run pytest tests/ -q && node --test tests/charts.test.mjs tests/api.test.mjs
```

**Test Coverage:**
- 49 Python tests: model registry, config validation, forward passes, training loop, legacy imports, data preprocessing
- 42 JavaScript tests: CSV parsing, data validation, Plotly trace sanitization, chart builders, layouts, regression tests for Plotly 2.27 crashes

## 📁 Project Structure

```
timeseries-forecast/
├── .github/                    # GitHub workflows (CI/CD)
├── docs/                       # Technical documentation
│   ├── index.html              # Documentation hub
│   ├── architecture/           # Architecture diagrams & deep-dives
│   ├── data-flow/              # Data preprocessing & pipeline
│   ├── models/                 # Model architecture references
│   └── training/               # Training pipeline & metrics
├── scripts/                    # Utility scripts
├── src/
│   ├── main.py                 # FastAPI entry point
│   ├── config.py               # Pydantic settings (.env)
│   ├── models/
│   │   ├── base.py             # Shared components (LayerNorm, Residual, Attention, OutputHead)
│   │   ├── config.py           # ModelConfig dataclass
│   │   ├── lstm.py             # LSTMForecaster (+ attention variant)
│   │   ├── gru.py              # GRUForecaster (+ attention variant)
│   │   ├── transformer.py      # TransformerForecaster (encoder/encoder-decoder)
│   │   ├── factory.py          # MODEL_REGISTRY + create_model()
│   │   ├── forecasting.py      # Backward-compat facade
│   │   └── trainer.py          # ForecastingTrainer (training loop, schedulers, checkpoints)
│   ├── data/
│   │   ├── generator.py        # Synthetic data generation
│   │   ├── preprocessing.py    # Scaling, differencing, sequences, splits
│   │   └── dataset.py          # PyTorch Dataset/DataLoader
│   ├── api/
│   │   ├── routes.py           # FastAPI endpoints
│   │   └── schemas.py          # Pydantic request/response models
│   ├── utils/
│   │   ├── device.py           # CUDA/CPU device manager
│   │   └── visualization.py    # Plotly figure creation
│   ├── static/
│   │   ├── app.js              # Main UI logic (ES modules)
│   │   ├── api.js              # API client + CSV parsing
│   │   ├── charts.js           # Plotly builders + validation (DOM-free, tested)
│   │   └── styles.css          # UI styles
│   └── templates/
│       └── index.html          # Jinja2 template for web UI
├── tests/
│   ├── test_models.py          # Model architecture tests
│   ├── test_app.py             # API integration tests
│   ├── test_visualization.py   # Plotly visualization tests
│   ├── charts.test.mjs         # JS chart builder tests
│   └── api.test.mjs            # JS API utility tests
├── .env.example                # Example environment config
├── .gitignore                  # Comprehensive ignore rules
├── pyproject.toml              # Project metadata, dependencies, tool config
├── uv.lock                     # Locked dependencies (uv)
├── requirements.txt            # pip-compatible requirements
├── Dockerfile                  # Container image
├── docker-compose.yml          # CPU deployment
├── docker-compose.gpu.yml      # GPU override
├── run_app.bat                 # Windows GPU-aware launcher
└── README.md                   # This file
```

## 🔬 Technical Deep Dive

See the **[documentation](./docs/index.html)** for detailed guides on:

- **System Architecture** — Component interaction, data flow, async boundaries
- **Time-Series Preprocessing** — Per-channel scaling, differencing, sequence generation, train/val/test splits
- **Model Architectures** — LSTM/GRU/Transformer internals, attention mechanisms, output heads
- **Training Pipeline** — Optimizers, schedulers, early stopping, checkpointing, metrics
- **GPU Acceleration** — Device detection, CUDA version requirements, memory management
- **Frontend Architecture** — ES modules, Plotly safety, state management, chart rendering

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/my-feature`
3. Make changes with tests
4. Run the test suite: `uv run pytest tests/ -q && node --test tests/charts.test.mjs tests/api.test.mjs`
5. Submit a Pull Request

**Code Style:**
- Python: `ruff` (line-length=100, target-version=py311)
- Type checking: `mypy` (strict-ish)
- JavaScript: ES modules, no build step required

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

## 🙏 Acknowledgments

- [PyTorch](https://pytorch.org/) for the deep learning framework
- [FastAPI](https://fastapi.tiangolo.com/) for the web framework
- [Plotly.js](https://plotly.com/javascript/) for interactive visualizations
- [uv](https://github.com/astral-sh/uv) for fast Python packaging