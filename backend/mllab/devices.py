"""Compute-device discovery.

The API server process never allocates on the GPU (no CUDA context): memory figures come from nvidia-smi,
so an idle lab costs zero VRAM. Training happens in separate job processes.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from functools import lru_cache
from typing import Any


def _nvidia_smi() -> list[dict[str, Any]]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        out = subprocess.run(  # noqa: S603 - fixed argv, no shell
            [exe, "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout
    except (subprocess.SubprocessError, OSError):
        return []
    gpus = []
    for line in out.strip().splitlines():
        idx, name, used, total, util, temp = (p.strip() for p in line.split(","))
        gpus.append({
            "index": int(idx), "name": name, "memory_used_mib": int(used), "memory_total_mib": int(total),
            "utilization_pct": int(util), "temperature_c": int(temp),
        })
    return gpus


@lru_cache
def _torch_info() -> dict[str, Any]:
    try:
        import torch
    except ImportError:
        return {"torch": None, "cuda": False, "mps": False, "cuda_devices": []}
    cuda = torch.cuda.is_available()
    devices = []
    if cuda:
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            devices.append({"index": i, "name": p.name, "capability": f"{p.major}.{p.minor}",
                            "memory_total_mib": p.total_memory // 2**20})
    return {
        "torch": torch.__version__,
        "cuda": cuda,
        "cuda_runtime": torch.version.cuda,
        "mps": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()),
        "cuda_devices": devices,
    }


def best_device() -> str:
    info = _torch_info()
    if info["cuda"]:
        return "cuda"
    if info["mps"]:
        return "mps"
    return "cpu"


def available_devices() -> list[str]:
    info = _torch_info()
    devs = ["cpu"]
    if info["mps"]:
        devs.insert(0, "mps")
    if info["cuda"]:
        devs.insert(0, "cuda")
    return devs


def describe() -> dict[str, Any]:
    info = _torch_info()
    return {
        "platform": f"{platform.system()} {platform.machine()}",
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "torch": info["torch"],
        "cuda_runtime": info.get("cuda_runtime"),
        "default": best_device(),
        "available": available_devices(),
        "gpus": _nvidia_smi() or info["cuda_devices"],
    }
