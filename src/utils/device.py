"""GPU/CPU device detection and management utilities."""

import logging
import os
import platform
import sys
from typing import Literal

import torch

from src.config import get_settings

logger = logging.getLogger(__name__)


class DeviceManager:
    """Manages device selection (CUDA/MPS/CPU) with automatic detection."""

    def __init__(self, preferred_device: Literal["auto", "cuda", "mps", "cpu"] = "auto"):
        self.preferred_device = preferred_device
        self._device: torch.device | None = None
        self._device_info: dict = {}

    @property
    def device(self) -> torch.device:
        """Get the current device, initializing if needed."""
        if self._device is None:
            self._device = self._select_device()
        return self._device

    @property
    def device_info(self) -> dict:
        """Get detailed device information."""
        if not self._device_info:
            self._device_info = self._get_device_info()
        return self._device_info

    def _select_device(self) -> torch.device:
        """Select the appropriate device based on availability and preference."""
        settings = get_settings()

        # Check if CUDA is available
        cuda_available = torch.cuda.is_available()

        # Check if MPS is available (macOS Apple Silicon)
        mps_available = False
        if platform.system() == "darwin" and platform.processor() == "arm":
            try:
                mps_available = torch.backends.mps.is_available()
            except Exception:
                pass

        if self.preferred_device == "cuda":
            if cuda_available:
                device = torch.device("cuda")
                logger.info("Using CUDA device: %s", torch.cuda.get_device_name(0))
            else:
                logger.warning("CUDA requested but not available, falling back to CPU")
                device = torch.device("cpu")
        elif self.preferred_device == "mps":
            if mps_available:
                device = torch.device("mps")
                logger.info("Using MPS device (Apple Silicon)")
            else:
                logger.warning("MPS requested but not available, falling back to CPU")
                device = torch.device("cpu")
        elif self.preferred_device == "cpu":
            device = torch.device("cpu")
            logger.info("Using CPU device as requested")
        else:  # auto
            if cuda_available:
                device = torch.device("cuda")
                logger.info("Auto-detected CUDA device: %s", torch.cuda.get_device_name(0))
            elif mps_available:
                device = torch.device("mps")
                logger.info("Auto-detected MPS device (Apple Silicon)")
            else:
                device = torch.device("cpu")
                logger.info("CUDA/MPS not available, using CPU")

        return device

    def _get_device_info(self) -> dict:
        """Get detailed device information."""
        info = {
            "device_type": self.device.type,
            "platform": platform.platform(),
            "python_version": sys.version,
            "pytorch_version": torch.__version__,
        }

        if self.device.type == "cuda":
            info.update({
                "cuda_version": torch.version.cuda,
                "cudnn_version": torch.backends.cudnn.version(),
                "device_name": torch.cuda.get_device_name(0),
                "device_count": torch.cuda.device_count(),
                "memory_allocated": torch.cuda.memory_allocated(0),
                "memory_reserved": torch.cuda.memory_reserved(0),
                "max_memory_allocated": torch.cuda.max_memory_allocated(0),
            })
        elif self.device.type == "mps":
            info.update({
                "device_name": "Apple Silicon (MPS)",
            })
        else:
            info.update({
                "cpu_count": os.cpu_count(),
            })

        return info

    def to_device(self, *tensors: torch.Tensor) -> tuple[torch.Tensor, ...] | torch.Tensor:
        """Move tensors to the current device."""
        moved = [t.to(self.device) for t in tensors]
        return moved[0] if len(moved) == 1 else tuple(moved)

    def empty_cache(self) -> None:
        """Empty CUDA cache if using GPU."""
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        elif self.device.type == "mps":
            torch.mps.empty_cache()

    def synchronize(self) -> None:
        """Synchronize CUDA/MPS operations if using GPU."""
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elif self.device.type == "mps":
            torch.mps.synchronize()


# Global device manager instance
_device_manager: DeviceManager | None = None


def get_device_manager() -> DeviceManager:
    """Get or create the global device manager."""
    global _device_manager
    if _device_manager is None:
        settings = get_settings()
        _device_manager = DeviceManager(settings.device)
    return _device_manager


def get_device() -> torch.device:
    """Get the current device."""
    return get_device_manager().device


def get_device_info() -> dict:
    """Get device information."""
    return get_device_manager().device_info