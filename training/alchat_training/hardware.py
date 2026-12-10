"""Descrição do hardware para registrar em cada experimento (reprodutibilidade)."""

from __future__ import annotations

import os
import platform
from typing import Any


def describe_hardware() -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
    }
    try:
        import psutil

        vm = psutil.virtual_memory()
        info["ram_total_gb"] = round(vm.total / 1024**3, 2)
        info["ram_available_gb"] = round(vm.available / 1024**3, 2)
    except ImportError:
        pass
    try:
        import torch

        info["torch"] = torch.__version__
        info["torch_threads"] = torch.get_num_threads()
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2)
            info["bf16_supported"] = torch.cuda.is_bf16_supported()
    except ImportError:
        pass
    for lib in ("transformers", "peft", "trl", "datasets"):
        try:
            info[lib] = __import__(lib).__version__
        except ImportError:
            pass
    return info
