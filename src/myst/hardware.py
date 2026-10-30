"""Capability detection; estimates are never presented as measured throughput."""

from __future__ import annotations

import ctypes
import importlib.util
import platform
import sys


def _torch():
    try:
        import torch
        return torch
    except ImportError:
        return None


def idle_seconds() -> float | None:
    if sys.platform != "win32":
        # Conservative: do not guess desktop idleness on platforms without a reliable API.
        return None
    class LastInput(ctypes.Structure):
        _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]
    info = LastInput(ctypes.sizeof(LastInput), 0)
    if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(info)):
        return None
    return max(0.0, (ctypes.windll.kernel32.GetTickCount() - info.dwTime) / 1000)


def snapshot() -> dict:
    torch = _torch()
    result = {"os": platform.system(), "python": platform.python_version(),
              "torch_installed": torch is not None, "cuda": False,
              "device": "unavailable", "gpu_name": None, "vram_total_gb": None,
              "vram_free_gb": None, "bf16": False, "flash_attention_2": False,
              "unsloth_installed": importlib.util.find_spec("unsloth") is not None,
              "on_ac_power": None, "idle_seconds": idle_seconds()}
    try:
        import psutil
        memory = psutil.virtual_memory()
        result.update(ram_total_gb=round(memory.total / 2**30, 2),
                      ram_available_gb=round(memory.available / 2**30, 2))
        battery = psutil.sensors_battery()
        result["on_ac_power"] = battery.power_plugged if battery else True
    except ImportError:
        pass
    if torch is None:
        return result
    result["torch_version"] = torch.__version__
    if torch.cuda.is_available():
        try:
            free, total = torch.cuda.mem_get_info(0)
            major, _ = torch.cuda.get_device_capability(0)
            result.update(cuda=True, device="cuda", gpu_name=torch.cuda.get_device_name(0),
                          vram_total_gb=round(total / 2**30, 2), vram_free_gb=round(free / 2**30, 2),
                          bf16=torch.cuda.is_bf16_supported(), compute_capability=major)
            result["flash_attention_2"] = bool(major >= 8 and importlib.util.find_spec("flash_attn"))
        except (RuntimeError, AssertionError):
            pass
    if not result["cuda"]:
        result["device"] = "cpu"
    return result


def choose_device(requested: str = "auto") -> str:
    torch = _torch()
    if torch is None:
        raise RuntimeError("PyTorch is missing. Install the ml extra or run scripts/setup_windows.ps1.")
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable. Install a CUDA-enabled PyTorch build.")
    if requested not in ("cpu",) and not requested.startswith("cuda"):
        raise ValueError("Device must be auto, cpu or cuda[:index].")
    return requested
