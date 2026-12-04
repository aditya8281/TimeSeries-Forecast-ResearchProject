#!/usr/bin/env python
"""Setup script for the time-series forecasting application."""

import subprocess
import sys
import os
from pathlib import Path


def run_command(cmd: list[str], cwd: Path | None = None) -> bool:
    """Run a command and return success status."""
    try:
        result = subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True)
        print(result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error running {' '.join(cmd)}:")
        print(e.stderr)
        return False


def detect_os() -> str:
    """Return 'windows', 'linux', or 'darwin'."""
    system = sys.platform.lower()
    if system.startswith('win'):
        return 'windows'
    elif system == 'darwin':
        return 'darwin'
    return 'linux'


def get_cuda_install_hint(os_name: str) -> str:
    """Get platform-appropriate CUDA install hint."""
    if os_name == 'windows':
        return ("       For GPU support run run_app.py (Windows) - it detects the GPU\n"
                "       and offers to install CUDA PyTorch, or install manually:\n"
                "       uv pip install torch --index-url https://download.pytorch.org/whl/cu121")
    elif os_name == 'darwin':
        return ("       For GPU support on Apple Silicon, run run_app.py - it detects MPS (Metal)\n"
                "       and uses it automatically. No CUDA installation needed on macOS.")
    else:
        return ("       For GPU support run run_app.py - it detects the GPU\n"
                "       and offers to install CUDA PyTorch, or install manually:\n"
                "       uv pip install torch --index-url https://download.pytorch.org/whl/cu121")


def main():
    project_root = Path(__file__).parent.parent
    os.chdir(project_root)

    os_name = detect_os()

    print("=" * 60)
    print("Time-Series Forecasting Application Setup")
    print("=" * 60)

    # Check Python version
    python_version = sys.version_info
    if python_version.major < 3 or (python_version.major == 3 and python_version.minor < 11) or (python_version.major == 3 and python_version.minor >= 13):
        print(f"Error: Python 3.11 or 3.12 required, found {python_version.major}.{python_version.minor}")
        return 1

    print(f"[OK] Python {python_version.major}.{python_version.minor}.{python_version.micro}")

    # Check if uv is installed
    try:
        subprocess.run(["uv", "--version"], check=True, capture_output=True)
        print("[OK] uv is installed")
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("Installing uv...")
        if not run_command([sys.executable, "-m", "pip", "install", "uv"]):
            return 1
        print("[OK] uv installed")

    # Create .env if not exists
    env_file = project_root / ".env"
    env_example = project_root / ".env.example"
    if not env_file.exists() and env_example.exists():
        import shutil
        shutil.copy(env_example, env_file)
        print("[OK] Created .env from .env.example")

    # Install dependencies
    print("\nInstalling dependencies...")
    if not run_command(["uv", "sync"]):
        return 1
    print("[OK] Dependencies installed")

    # Check for CUDA/MPS and offer GPU installation
    try:
        import torch
        if torch.cuda.is_available():
            print(f"[OK] CUDA available: {torch.cuda.get_device_name(0)}")
            print(f"  CUDA Version: {torch.version.cuda}")
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available() and sys.platform == 'darwin':
            print("[OK] MPS (Metal Performance Shaders) available on Apple Silicon")
            print("  GPU acceleration enabled via MPS")
        else:
            print("[INFO] GPU acceleration not available with current PyTorch installation")
            print(get_cuda_install_hint(os_name))
    except ImportError:
        print("[INFO] PyTorch not yet installed (will be installed via uv sync)")

    print("\n" + "=" * 60)
    print("Setup complete!")
    print("=" * 60)
    print("\nTo run the application:")
    print("  uv run python -m src.main")
    print("\nOr with Docker:")
    print("  docker-compose up --build")
    print("\nFor GPU support:")
    if os_name == 'darwin':
        print("  docker-compose up --build  # Uses MPS on Apple Silicon")
    else:
        print("  docker-compose -f docker-compose.yml -f docker-compose.gpu.yml up --build")
    print("\nThen open http://localhost:8000 in your browser")

    return 0


if __name__ == "__main__":
    sys.exit(main())