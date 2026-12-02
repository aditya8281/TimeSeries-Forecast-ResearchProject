# Dockerfile for Time-Series Forecasting Application
# Supports both CPU and GPU (CUDA) builds
# Usage:
#   CPU:  docker build --target cpu -t timeseries-forecast .
#   GPU:  docker build --target gpu -t timeseries-forecast:gpu .

# ─── Build Stage ─────────────────────────────────────────────────────────
FROM python:3.11-slim as builder

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

# Copy project files
COPY pyproject.toml README.md ./
COPY src/ ./src/

# Install dependencies (CPU torch from PyPI)
RUN uv sync --frozen --no-dev

# ─── CPU Runtime Stage ───────────────────────────────────────────────────
FROM python:3.11-slim as cpu

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy from builder
COPY --from=builder /app /app
COPY --from=builder /root/.cache/uv /root/.cache/uv

WORKDIR /app

# Non-root user
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/api/health || exit 1

CMD ["uv", "run", "python", "-m", "src.main"]

# ─── GPU Runtime Stage (CUDA 12.1) ──────────────────────────────────────
FROM nvidia/cuda:12.1-runtime-ubuntu22.04 as gpu

# Python + system deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-venv \
    python3-pip \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Python symlinks
RUN ln -sf /usr/bin/python3.11 /usr/bin/python \
    && ln -sf /usr/bin/python3.11 /usr/bin/python3

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

# Copy project files
COPY pyproject.toml README.md ./
COPY src/ ./src/

# Install CUDA PyTorch first, then sync remaining deps
RUN uv pip install --system torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121 && \
    uv sync --frozen --no-dev

# Non-root user
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8000/api/health || exit 1

CMD ["uv", "run", "python", "-m", "src.main"]