"""Cross-platform utilities for OS detection, paths, and process management."""

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Literal, Optional


class Platform:
    WINDOWS = "windows"
    LINUX = "linux"
    DARWIN = "darwin"


def get_platform() -> Literal["windows", "linux", "darwin"]:
    """Return normalized platform identifier."""
    system = platform.system().lower()
    if system == "windows":
        return Platform.WINDOWS
    elif system == "darwin":
        return Platform.DARWIN
    return Platform.LINUX


def is_windows() -> bool:
    return get_platform() == Platform.WINDOWS


def is_macos() -> bool:
    return get_platform() == Platform.DARWIN


def is_linux() -> bool:
    return get_platform() == Platform.LINUX


def get_venv_python(project_root: Path) -> Path:
    """Get the venv Python executable path for current platform."""
    if is_windows():
        return project_root / ".venv" / "Scripts" / "python.exe"
    return project_root / ".venv" / "bin" / "python"


def remove_venv(venv_path: Path) -> bool:
    """Robustly remove a venv directory, handling Windows file locking."""
    if not venv_path.exists():
        return True

    if is_windows():
        # Try multiple approaches for Windows
        # 1. cmd rmdir
        result = subprocess.run(
            ["cmd", "/c", "rmdir", "/s", "/q", str(venv_path)],
            capture_output=True, text=True, timeout=30
        )
        if result.returncode == 0:
            return True

        # 2. PowerShell with force
        if venv_path.exists():
            result = subprocess.run([
                "powershell", "-Command",
                f"Remove-Item -Recurse -Force -ErrorAction SilentlyContinue '{venv_path}'"
            ], capture_output=True, text=True, timeout=30)
            if result.returncode == 0:
                return True

        # 3. Rename and delete later (last resort)
        if venv_path.exists():
            old_path = venv_path.with_name(".venv_old")
            if old_path.exists():
                remove_venv(old_path)  # Recursive cleanup
            try:
                venv_path.rename(old_path)
                return True
            except Exception:
                pass
        return False
    else:
        # Unix: simple recursive removal
        try:
            shutil.rmtree(venv_path)
            return True
        except Exception:
            return False


def create_venv(project_root: Path, python_exe: str) -> bool:
    """Create a virtual environment using Python's built-in venv module."""
    venv_path = project_root / ".venv"

    # Remove existing if invalid
    pyvenv_cfg = venv_path / "pyvenv.cfg"
    if venv_path.exists() and not pyvenv_cfg.exists():
        if not remove_venv(venv_path):
            return False

    # Create with --clear to ensure clean state
    result = subprocess.run(
        [sys.executable, "-m", "venv", ".venv", "--clear"],
        cwd=project_root,
        capture_output=True,
        text=True,
        timeout=60
    )
    return result.returncode == 0


def find_uv() -> Optional[str]:
    """Find uv executable with platform-specific search."""
    # Try PATH first
    for path in os.environ.get("PATH", "").split(os.pathsep):
        uv_path = Path(path) / ("uv.exe" if is_windows() else "uv")
        if uv_path.exists():
            return str(uv_path)

    # Common install locations
    if is_windows():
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
    from .platform import log_info, log_ok, log_error  # Will import from run_app later
    # This is a placeholder - actual implementation will be in run_app.py
    if is_windows():
        code, out, err = run_cmd([
            "powershell", "-Command",
            "irm https://astral.sh/uv/install.ps1 | iex"
        ], capture=False)
    else:
        code, out, err = run_cmd([
            "sh", "-c", "curl -LsSf https://astral.sh/uv/install.sh | sh"
        ], capture=False)

    if code == 0:
        if find_uv():
            return True

    return False


def run_cmd(cmd: list[str], cwd: Optional[Path] = None, capture: bool = True) -> tuple[int, str, str]:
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


def is_wsl2() -> bool:
    """Check if running in WSL2."""
    try:
        with open('/proc/version', 'r') as f:
            content = f.read().lower()
            return 'microsoft' in content and 'wsl2' in content
    except Exception:
        return False


def get_cuda_version_from_system() -> Optional[str]:
    """Detect CUDA version from nvcc or nvidia-smi driver version."""
    # Try nvcc first (more reliable)
    try:
        result = subprocess.run(["nvcc", "--version"], capture_output=True, text=True, timeout=5)
        if result.returncode == 0:
            for line in result.stdout.split('\n'):
                if 'release' in line.lower():
                    parts = line.split('release')
                    if len(parts) > 1:
                        ver = parts[1].strip().split(',')[0].strip()
                        return ver
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    # Fallback: nvidia-smi driver version to CUDA mapping
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            driver_ver = result.stdout.strip()
            return map_driver_to_cuda(driver_ver)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    return None


def map_driver_to_cuda(driver_version: str) -> Optional[str]:
    """Map NVIDIA driver version to CUDA version."""
    try:
        major = int(driver_version.split('.')[0])
        if major >= 550:
            return "12.4"
        if major >= 535:
            return "12.2"
        if major >= 525:
            return "12.0"
        if major >= 515:
            return "11.7"
        if major >= 470:
            return "11.4"
        if major >= 450:
            return "11.0"
    except Exception:
        pass
    return None


def get_cuda_index_url(cuda_version: Optional[str] = None) -> str:
    """Get PyTorch index URL for CUDA version."""
    if cuda_version:
        major_minor = cuda_version.split('.')[:2]
        if len(major_minor) == 2:
            return f"https://download.pytorch.org/whl/cu{major_minor[0]}{major_minor[1]}"

    # Try to detect from system
    detected = get_cuda_version_from_system()
    if detected:
        return get_cuda_index_url(detected)

    # Configurable default via env var
    import os
    default_cuda = os.environ.get("DEFAULT_CUDA_VERSION", "12.1")
    return f"https://download.pytorch.org/whl/cu{default_cuda.replace('.', '')}"


def detect_gpu() -> tuple[bool, str, Optional[str]]:
    """Cross-platform GPU detection with multiple fallbacks."""
    # Try nvidia-smi first (Linux/Windows with NVIDIA)
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0 and result.stdout.strip():
            lines = result.stdout.strip().split('\n')
            return True, lines[0].split(',')[0].strip(), None
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    # Try PyTorch CUDA detection
    try:
        import torch
        if torch.cuda.is_available():
            return True, torch.cuda.get_device_name(0), torch.version.cuda
    except ImportError:
        pass

    # macOS Metal (Apple Silicon)
    if is_macos() and platform.processor() == 'arm':
        try:
            import torch
            if torch.backends.mps.is_available():
                return True, "Apple Silicon (MPS)", "mps"
        except ImportError:
            pass

    # WSL2 GPU detection
    if is_linux() and is_wsl2():
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=5
            )
            if result.returncode == 0 and result.stdout.strip():
                return True, result.stdout.strip().split('\n')[0], None
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass

    return False, "None detected", None


def setup_colors():
    """Detect terminal color support and configure accordingly."""
    if not sys.stdout.isatty() or os.environ.get("NO_COLOR"):
        return False

    if is_windows():
        # Modern Windows 10+ supports ANSI
        try:
            import ctypes
            kernel32 = ctypes.windll.kernel32
            # Enable virtual terminal processing
            handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
            mode = ctypes.c_ulong()
            kernel32.GetConsoleMode(handle, ctypes.byref(mode))
            kernel32.SetConsoleMode(handle, mode.value | 0x0004)  # ENABLE_VIRTUAL_TERMINAL_PROCESSING
            return True
        except Exception:
            return False

    # Unix terminals generally support ANSI
    return True
