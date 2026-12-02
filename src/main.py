"""Main entry point for the time-series forecasting web application."""

import logging
import socket
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from src.api.routes import router
from src.config import get_settings
from src.utils import get_device, get_device_info

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

settings = get_settings()


def find_available_port(start_port: int, max_attempts: int = 100) -> int:
    """Find an available port starting from start_port."""
    for port in range(start_port, start_port + max_attempts):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind((settings.host, port))
                return port
        except OSError:
            continue
    raise RuntimeError(f"No available port found in range {start_port}-{start_port + max_attempts}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    # Startup
    logger.info("Starting Time-Series Forecasting Application")
    device = get_device()
    device_info = get_device_info()
    logger.info("Device: %s", device_info["device_type"])
    if device_info["device_type"] == "cuda":
        logger.info("GPU: %s", device_info.get("device_name", "Unknown"))
        logger.info("CUDA Version: %s", device_info.get("cuda_version", "Unknown"))

    yield

    # Shutdown
    logger.info("Shutting down Time-Series Forecasting Application")


# Create FastAPI app
app = FastAPI(
    title="Time-Series Forecasting API",
    description="Offline cross-platform time-series forecasting with GPU acceleration",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS middleware for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(router, prefix="")


# Health check at root level too (for Docker health checks)
@app.get("/health")
async def health_check_root():
    """Health check endpoint at root level."""
    device_info = get_device_info()
    return {
        "status": "healthy",
        "device": device_info["device_type"],
        "device_info": device_info,
    }


# Redirect root to docs if needed
@app.get("/docs", include_in_schema=False)
async def docs_redirect():
    return RedirectResponse(url="/docs")


# Mount static files if directory exists
import os
if os.path.exists("src/static"):
    app.mount("/static", StaticFiles(directory="src/static"), name="static")


if __name__ == "__main__":
    import uvicorn
    # Find available port
    port = find_available_port(settings.port)
    if port != settings.port:
        logger.info("Port %d in use, using port %d instead", settings.port, port)
    uvicorn.run(
        "src.main:app",
        host=settings.host,
        port=port,
        log_level=settings.log_level,
        reload=True,
    )