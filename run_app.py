#!/usr/bin/env python3
"""
Cross-platform startup script for Time-Series Forecasting application.

Features:
- OS detection (Windows/Linux/macOS)
- GPU detection with CUDA support check
- Interactive CUDA PyTorch installation prompt
- Dependency verification and installation via uv
- Dynamic port allocation
- Starts FastAPI app with Uvicorn
- Reports both localhost and LAN URLs
"""

import argparse
import asyncio
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Optional, Tuple, List

# ─── Colors ──────────────────────────────────────────────────────────────
class Colors:
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'
    END = '\033[0m'

    @staticmethod
    def disable():
        Colors.HEADER = Colors.BLUE = Colors.CYAN = Colors.GREEN = ''
        Colors.YELLOW = Colors.RED = Colors.BOLD = Colors.UNDERLINE = Colors.END = ''

if platform.system() == 'Windows':
    # Windows cmd/PowerShell may not support ANSI by default
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        kernel32.SetConsoleMode(kernel32.GetStdHandle(-11), 7)
    except Exception:
        Colors.disable()


# ─── Helpers ─────────────────────────────────────────────────────────────
def log_info(msg: str): print(f"{Colors.CYAN}[INFO]{Colors.END} {msg}")
def log_ok(msg: str): print(f"{Colors.GREEN}[OK]{Colors.END} {msg}")
def log_warn(msg: str): print(f"{Colors.YELLOW}[WARN]{Colors.END} {msg}")
def log_error(msg: str): print(f"{Colors.RED}[ERROR]{Colors.END} {msg}")
def log_step(msg: str): print(f"\n{Colors.BLUE}{'='*60}{Colors.END}\n{Colors.BOLD}{msg}{Colors.END}\n{Colors.BLUE}{'='*60}{Colors.END}")

def run_cmd(cmd: List[str], cwd: Optional[Path] = None, capture: bool = True) -> Tuple[int, str, str]:
    """Run command, return (exit_code, stdout, stderr)."""
    try:
        result = subprocess.run(cmd, cwd=cwd, capture_output=capture, text=True, check=False)
        if capture:
            return result.returncode, (result.stdout or "").strip(), (result.stderr or "").strip()
        else:
            return result.returncode, "", ""
    except FileNotFoundError:
        return -1, '', f"Command not found: {cmd[0]}"
    except Exception as e:
        return -1, '', str(e)

def get_lan_ip() -> str:
    """Get the primary LAN IP address."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except Exception:
        try:
            return socket.gethostbyname(socket.gethostname())
        except Exception:
            return "127.0.0.1"

def find_free_port(start: int = 8000, max_tries: int = 100) -> int:
    """Find a free TCP port."""
    for port in range(start, start + max_tries):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                s.bind(("0.0.0.0", port))
                return port
        except OSError:
            continue
    raise RuntimeError(f"No free port in range {start}-{start+max_tries}")

def find_uv() -> Optional[str]:
    """Find uv executable with platform-specific search."""
    # Try PATH first
    for path in os.environ.get("PATH", "").split(os.pathsep):
        uv_path = Path(path) / ("uv.exe" if os.name == "nt" else "uv")
        if uv_path.exists():
            return str(uv_path)
    
    # Common install locations
    if os.name == "nt":
        candidates = [
            Path(os.environ.get("LOCALAPPDATA", "")) / "uv" / "uv.exe",
            Path(os.environ.get("USERPROFILE", "")) / ".cargo" / "bin" / "uv.exe",
            Path("C:/Program Files/uv/uv.exe"),
        ]
    else:
        candidates = [
            Path.home() / ".cargo" / "bin" / "uv",
            Path.home() / ".local" / "bin" / "uv",
            Path("/usr/local/bin/uv"),
            Path("/opt/homebrew/bin/uv"),
        ]
    
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    
    return None


def check_uv() -> bool:
    """Check if uv is available."""
    return find_uv() is not None


def install_uv() -> bool:
    """Install uv using the official installer script (works on all platforms)."""
    log_info("Installing uv...")
    if os.name == "nt":
        # Windows: use PowerShell to download and run installer
        code, out, err = run_cmd([
            "powershell", "-Command",
            "irm https://astral.sh/uv/install.ps1 | iex"
        ], capture=False)
    else:
        # Linux/macOS: use curl + sh
        code, out, err = run_cmd([
            "sh", "-c", "curl -LsSf https://astral.sh/uv/install.sh | sh"
        ], capture=False)
    
    if code == 0:
        # Verify installation by checking if uv is now findable
        if find_uv():
            log_ok("uv installed")
            return True
    
    log_error(f"Failed to install uv: {err}")
    log_error("Please install uv manually: https://github.com/astral-sh/uv")
    return False

def detect_os() -> str:
    """Return 'windows', 'linux', or 'darwin'."""
    system = platform.system().lower()
    if system == 'windows':
        return 'windows'
    elif system == 'darwin':
        return 'darwin'
    return 'linux'

def detect_gpu() -> Tuple[bool, str, Optional[str]]:
    """
    Detect GPU and CUDA availability.
    Returns: (has_gpu, gpu_name, cuda_version_or_None)
    """
    os_name = detect_os()

    # 1) Try nvidia-smi (works on Windows/Linux if driver installed)
    code, out, _ = run_cmd(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"])
    if code == 0 and out.strip():
        lines = out.strip().split('\n')
        gpu_name = lines[0].split(',')[0].strip()
        return True, gpu_name, None

    # 2) Try PyTorch CUDA detection (if torch installed)
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            cuda_ver = torch.version.cuda
            return True, gpu_name, cuda_ver
    except ImportError:
        pass

    # 3) macOS Metal (Apple Silicon)
    if os_name == 'darwin' and platform.processor() == 'arm':
        try:
            import torch
            if torch.backends.mps.is_available():
                return True, "Apple Silicon (MPS)", "mps"
        except ImportError:
            pass

    return False, "None detected", None

def get_cuda_index_url(cuda_version: Optional[str] = None) -> str:
    """
    Return the PyTorch index URL for the given CUDA version.
    Defaults to cu121 (widely compatible).
    """
    if cuda_version:
        major_minor = cuda_version.split('.')[:2]
        if len(major_minor) == 2:
            cu = f"cu{major_minor[0]}{major_minor[1]}"
            return f"https://download.pytorch.org/whl/{cu}"
    # Default fallback
    return "https://download.pytorch.org/whl/cu121"

def check_pytorch_cuda() -> Tuple[bool, str, bool]:
    """
    Check current PyTorch installation.
    Returns: (torch_installed, torch_version, has_cuda)
    """
    try:
        import torch
        version = torch.__version__
        has_cuda = torch.cuda.is_available()
        return True, version, has_cuda
    except ImportError:
        return False, "not installed", False

def install_pytorch(cuda: bool, index_url: Optional[str] = None) -> bool:
    """Install PyTorch via current Python's pip with appropriate index."""
    log_info(f"Installing PyTorch {'with CUDA' if cuda else 'CPU-only'}...")
    cmd = [sys.executable, "-m", "pip", "install", "torch", "torchvision", "torchaudio"]
    if cuda and index_url:
        cmd.extend(["--index-url", index_url])
    elif cuda and not index_url:
        cmd.extend(["--index-url", "https://download.pytorch.org/whl/cu121"])
    # CPU-only from PyPI (no extra flags needed)
    code, out, err = run_cmd(cmd, capture=False)
    if code == 0:
        log_ok("PyTorch installed")
        return True
    log_error(f"PyTorch installation failed: {err}")
    return False

def create_venv(project_root: Path, python_exe: str) -> bool:
    """Create a virtual environment using Python's built-in venv module."""
    venv_path = project_root / ".venv"
    pyvenv_cfg = venv_path / "pyvenv.cfg"
    
    if venv_path.exists() and pyvenv_cfg.exists():
        log_info("Virtual environment already exists")
        return True
    
    if venv_path.exists():
        log_warn("Found incomplete venv, recreating...")
        # Try to remove the incomplete venv
        if os.name == "nt":
            # On Windows, try multiple approaches to remove locked directory
            # First try cmd rmdir
            run_cmd(["cmd", "/c", "rmdir", "/s", "/q", str(venv_path)], capture=False)
            # If that fails, try PowerShell with force
            if venv_path.exists():
                run_cmd(["powershell", "-Command", f"Remove-Item -Recurse -Force -ErrorAction SilentlyContinue '{venv_path}'"], capture=False)
            # If still exists, try rename approach
            if venv_path.exists():
                old_path = venv_path.with_name(".venv_old")
                if old_path.exists():
                    run_cmd(["cmd", "/c", "rmdir", "/s", "/q", str(old_path)], capture=False)
                try:
                    venv_path.rename(old_path)
                except Exception:
                    pass
        else:
            import shutil
            try:
                shutil.rmtree(venv_path)
            except Exception as e:
                log_error(f"Failed to remove incomplete venv: {e}")
                return False
    
    log_info("Creating virtual environment with Python's venv module...")
    # Use Python's built-in venv module - most reliable cross-platform
    code, out, err = run_cmd([python_exe, "-m", "venv", ".venv", "--clear"], cwd=project_root, capture=False)
    if code == 0:
        log_ok("Virtual environment created")
        return True
    log_error(f"Failed to create venv: {err}")
    return False


def install_dependencies(project_root: Path) -> bool:
    """Install dependencies using uv pip into the venv."""
    log_info("Installing dependencies with uv...")
    uv_path = find_uv()
    if not uv_path:
        log_error("uv not found. Please install uv first.")
        return False
    # uv pip install will automatically use the project's .venv
    code, out, err = run_cmd([uv_path, "pip", "install", "-e", "."], cwd=project_root, capture=False)
    if code == 0:
        log_ok("Dependencies installed")
        return True
    log_error(f"Dependency installation failed: {err}")
    return False

def verify_imports() -> bool:
    """Verify critical imports work."""
    try:
        import torch
        import fastapi
        import uvicorn
        import numpy
        import pandas
        import sklearn
        import pydantic
        import matplotlib
        import plotly
        log_ok(f"PyTorch {torch.__version__} (CUDA: {torch.cuda.is_available()})")
        log_ok(f"FastAPI {fastapi.__version__}")
        return True
    except ImportError as e:
        log_error(f"Import verification failed: {e}")
        return False

def create_env_if_missing(project_root: Path):
    """Copy .env.example to .env if .env doesn't exist."""
    env_file = project_root / ".env"
    env_example = project_root / ".env.example"
    if not env_file.exists() and env_example.exists():
        shutil.copy(env_example, env_file)
        log_ok("Created .env from .env.example")


# ─── Main Startup Flow ───────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Time-Series Forecasting App Launcher")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="Preferred port (default: 8000)")
    parser.add_argument("--no-cuda", action="store_true", help="Force CPU-only mode")
    parser.add_argument("--auto-yes", action="store_true", help="Auto-confirm prompts (CI mode)")
    parser.add_argument("--skip-deps", action="store_true", help="Skip dependency sync")
    args = parser.parse_args()

    # Disable colors if not a TTY or forced
    if not sys.stdout.isatty() or os.environ.get("NO_COLOR"):
        Colors.disable()

    project_root = Path(__file__).parent.absolute()
    os.chdir(project_root)

    print(f"{Colors.HEADER}{Colors.BOLD}")
    print("+==============================================================+")
    print("|     Time-Series Forecasting — Cross-Platform Launcher        |")
    print("+==============================================================+")
    print(f"{Colors.END}")

    # 1) OS Detection
    log_step("1. Environment Detection")
    os_name = detect_os()
    log_info(f"OS: {platform.system()} {platform.release()} ({os_name})")
    log_info(f"Python: {sys.version.split()[0]}")

    # 2) GPU Detection
    log_step("2. GPU Detection")
    has_gpu, gpu_name, cuda_driver_ver = detect_gpu()
    if has_gpu:
        log_ok(f"GPU detected: {gpu_name}")
        if cuda_driver_ver:
            log_info(f"CUDA Driver: {cuda_driver_ver}")
    else:
        log_warn("No NVIDIA GPU detected (or drivers not installed)")

    # 3) Check uv (for CUDA PyTorch installs if needed)
    log_step("3. Package Manager (uv)")
    if not check_uv():
        log_warn("uv not found")
        if not install_uv():
            log_error("Cannot continue without uv. Install manually: https://github.com/astral-sh/uv")
            sys.exit(1)
    else:
        log_ok("uv available")

    # 4) Create .env if needed
    create_env_if_missing(project_root)

    # 5) Create venv and install dependencies
    system_python = sys.executable
    if not args.skip_deps:
        log_step("5. Dependency Setup")
        if not create_venv(project_root, system_python):
            sys.exit(1)
        if not install_dependencies(project_root):
            sys.exit(1)
    else:
        log_step("5. Dependency Setup (skipped)")

    # Determine venv python path
    if os.name == "nt":
        venv_python = str(project_root / ".venv" / "Scripts" / "python.exe")
    else:
        venv_python = str(project_root / ".venv" / "bin" / "python")

    # 6) PyTorch / CUDA Decision & Upgrade
    log_step("6. PyTorch & CUDA Setup")
    # Check PyTorch in the venv
    code, out, err = run_cmd([venv_python, "-c", "import torch; print(torch.__version__, torch.cuda.is_available())"])
    if code == 0:
        parts = out.strip().split()
        torch_ver = parts[0] if parts else "unknown"
        torch_cuda = "True" in out
        log_info(f"Current PyTorch (in .venv): {torch_ver} (CUDA: {'yes' if torch_cuda else 'no'})")
    else:
        log_warn("Could not detect PyTorch in venv")
        torch_ver = "unknown"
        torch_cuda = False

    want_cuda = False
    if has_gpu and not args.no_cuda:
        if torch_cuda:
            log_ok("CUDA PyTorch already installed in .venv — good to go!")
            want_cuda = True
        else:
            cuda_idx_url = get_cuda_index_url(cuda_driver_ver)
            print(f"\n{Colors.YELLOW}A GPU is available but PyTorch in .venv is CPU-only.{Colors.END}")
            print(f"CUDA index URL: {cuda_idx_url}")
            if args.auto_yes:
                want_cuda = True
                print("Auto-yes: Will install CUDA PyTorch in .venv")
            else:
                resp = input(f"{Colors.CYAN}Install CUDA-enabled PyTorch in .venv? [Y/n]: {Colors.END}").strip().lower()
                want_cuda = resp in ('', 'y', 'yes')
    else:
        if args.no_cuda:
            log_info("CUDA disabled by --no-cuda flag")
        else:
            log_info("Running in CPU-only mode")

    # 7) Upgrade PyTorch in .venv if CUDA requested
    if want_cuda and not torch_cuda:
        cuda_idx_url = get_cuda_index_url(cuda_driver_ver)
        log_info(f"Installing CUDA PyTorch in .venv from {cuda_idx_url}...")
        code, out, err = run_cmd(
            [venv_python, "-m", "pip", "install", "torch", "torchvision", "torchaudio", "--index-url", cuda_idx_url],
            cwd=project_root, capture=False
        )
        if code == 0:
            log_ok("CUDA PyTorch installed in .venv")
        else:
            log_error(f"CUDA PyTorch install failed: {err}")
            log_warn("Falling back to CPU PyTorch")
            want_cuda = False

    # 8) Verify
    log_step("7. Verification")
    code, out, err = run_cmd([venv_python, "-c", "import torch, fastapi, uvicorn, numpy, pandas, sklearn, pydantic, matplotlib, plotly; print('OK:', torch.__version__, 'CUDA:', torch.cuda.is_available())"])
    if code == 0:
        log_ok(out.strip())
    else:
        log_error(f"Import verification failed: {err}")
        sys.exit(1)

    # 9) Dynamic Port
    log_step("8. Port Allocation")
    port = find_free_port(args.port)
    if port != args.port:
        log_warn(f"Port {args.port} busy, using {port}")
    else:
        log_ok(f"Port {port} available")

    # 10) Launch
    log_step("9. Starting Application")
    lan_ip = get_lan_ip()

    print(f"\n{Colors.GREEN}{Colors.BOLD}+-----------------------+{Colors.END}")
    print(f"{Colors.GREEN}|  Local:   http://localhost:{port}{Colors.END}")
    print(f"{Colors.GREEN}|  Network: http://{lan_ip}:{port}{Colors.END}")
    print(f"{Colors.GREEN}|  Docs:    http://localhost:{port}/docs{Colors.END}")
    print(f"{Colors.GREEN}+-----------------------+{Colors.END}\n")

    # Run uvicorn via venv python
    os.environ["PORT"] = str(port)
    os.environ["HOST"] = args.host

    cmd = [
        venv_python, "-m", "uvicorn",
        "src.main:app",
        "--host", args.host,
        "--port", str(port),
        "--log-level", "info",
    ]

    try:
        subprocess.run(cmd, cwd=project_root, check=True)
    except KeyboardInterrupt:
        print(f"\n{Colors.YELLOW}Shutting down...{Colors.END}")
    except subprocess.CalledProcessError as e:
        log_error(f"Server exited with code {e.returncode}")
        sys.exit(e.returncode)


if __name__ == "__main__":
    main()