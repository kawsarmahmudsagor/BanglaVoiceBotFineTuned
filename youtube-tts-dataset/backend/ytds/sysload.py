"""Machine load for the UI's top bar: CPU and RAM from psutil, GPU from nvidia-smi (no NVML dependency)."""
from __future__ import annotations

import shutil
import subprocess
from typing import Callable

import psutil

GB = 1024**3
NVSMI_TIMEOUT_S = 2.0
_QUERY = "name,utilization.gpu,memory.used,memory.total,temperature.gpu"

psutil.cpu_percent(interval=None)  # prime: the first non-blocking call always reads 0


def _num(s: str) -> float | None:
    try:
        return float(s)
    except ValueError:  # "[N/A]" on some boards
        return None


def parse_nvidia_smi(out: str) -> list[dict]:
    """One dict per GPU from `nvidia-smi --query-gpu=<fields> --format=csv,noheader,nounits`."""
    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 5:
            continue
        name, util, used, total, temp = parts
        used_mb, total_mb = _num(used), _num(total)
        gpus.append({
            "name": name,
            "util_pct": _num(util),
            "mem_used_gb": None if used_mb is None else round(used_mb / 1024, 2),
            "mem_total_gb": None if total_mb is None else round(total_mb / 1024, 2),
            "temp_c": _num(temp),
        })
    return gpus


def _nvidia_smi() -> str | None:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)  # no console flash on Windows
    try:
        r = subprocess.run([exe, f"--query-gpu={_QUERY}", "--format=csv,noheader,nounits"], capture_output=True,
                           text=True, timeout=NVSMI_TIMEOUT_S, creationflags=flags)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 else None


def snapshot(gpu_query: Callable[[], str | None] | None = None) -> dict:
    """CPU % since the previous call, RAM in GB, and every NVIDIA GPU (an empty list when there is none)."""
    mem = psutil.virtual_memory()
    out = (gpu_query or _nvidia_smi)()
    return {
        "cpu_pct": round(psutil.cpu_percent(interval=None), 1),
        "ram_used_gb": round((mem.total - mem.available) / GB, 2),
        "ram_total_gb": round(mem.total / GB, 2),
        "gpus": parse_nvidia_smi(out) if out else [],
    }
