# Dockerfile for Time-Series Forecasting Application
# Supports both CPU and GPU (CUDA) builds
# Usage:
#   CPU:  docker build --target cpu -t timeseries-forecast .
#   GPU:  docker build --target gpu --build-arg CUDA_VERSION=12.1 -t timeseries-forecast:gpu .

# ─── Build Args ────────────────────────────────────────────────────────────
ARG PYTHON_VERSION=3.11
ARG CUDA_VERSION=12.1
ARG UBUNTU_VERSION=22.04
ARG CUDA_INDEX_URL=https://download.pytorch.org/whl/cu121

# ─── Build Stage ─────────────────────────────────────────────────────────
FROM python:${PYTHON_VERSION}-slim as builder

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

# Copy project files
COPY pyproject.toml README.md ./
COPY src/ ./src/

# Install dependencies (CPU torch from PyPI)
RUN uv sync --frozen --no-dev

# ─── CPU Runtime Stage ───────────────────────────────────────────────────
FROM python:${PYTHON_VERSION}-slim as cpu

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

ENV DEVICE=cpu

HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/api/health || exit 1

CMD ["uv", "run", "python", "-m", "src.main"]

# ─── GPU Runtime Stage (Configurable CUDA) ────────────────────────────────
FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu${UBUNTU_VERSION} as gpu

# Python + system deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    python${PYTHON_VERSION} \
    python${PYTHON_VERSION}-venv \
    python3-pip \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Python symlinks
RUN ln -sf /usr/bin/python${PYTHON_VERSION} /usr/bin/python \
    && ln -sf /usr/bin/python${PYTHON_VERSION} /usr/bin/python3

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

# Copy project files
COPY pyproject.toml README.md ./
COPY src/ ./src/

# Install CUDA PyTorch first, then sync remaining deps
# CUDA_INDEX_URL can be overridden via build arg
ARG CUDA_INDEX_URL
RUN uv pip install --system torch torchvision torchaudio --index-url ${CUDA_INDEX_URL} && \
    uv sync --frozen --no-dev

# Add NVIDIA Container Toolkit validation script
RUN echo '#!/bin/bash\n\
if ! command -v nvidia-smi &> /dev/null; then\n\
  echo "ERROR: nvidia-smi not found. NVIDIA Container Toolkit may not be installed."\n\
  echo "Please install NVIDIA Container Toolkit: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html"\n\
  exit 1\n\
fi\n\
nvidia-smi\n' > /usr/local/bin/check-nvidia && chmod +x /usr/local/bin/check-nvidia

# Non-root user
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

ENV DEVICE=cuda

HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD /usr/local/bin/check-nvidia && curl -f http://localhost:8000/api/health || exit 1

CMD ["uv", "run", "python", "-m", "src.main"]