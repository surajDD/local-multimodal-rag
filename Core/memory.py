"""Cross-platform memory profiling, 8 GB RAM tuning helpers, and binary path resolution."""

from __future__ import annotations

import gc
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import psutil

LOW_8GB_THRESHOLD_BYTES = int(9.5 * (1024**3))

_VALID_MEMORY_PROFILES = {"auto", "standard", "low_8gb"}
_VALID_CELERY_POOLS = {"auto", "prefork", "solo", "threads"}


def detect_memory_profile(
    configured_profile: str = "auto",
    *,
    total_ram_bytes: int | None = None,
) -> str:
    """Resolve effective memory profile ('standard' or 'low_8gb').

    When configured as 'auto', systems with <= 9.5 GB physical RAM (including
    Windows 11 8 GB machines where hardware reserves drop reported total to
    ~7.7-7.9 GB) automatically select 'low_8gb'.
    """
    cleaned = (configured_profile or "auto").strip().lower()
    if cleaned not in _VALID_MEMORY_PROFILES:
        cleaned = "auto"
    if cleaned in {"standard", "low_8gb"}:
        return cleaned

    total = (
        int(total_ram_bytes)
        if total_ram_bytes is not None
        else int(psutil.virtual_memory().total)
    )
    return "low_8gb" if total <= LOW_8GB_THRESHOLD_BYTES else "standard"


def resolve_celery_pool(
    configured_pool: str = "auto",
    *,
    platform_name: str | None = None,
) -> str:
    """Choose a safe Celery worker pool for the active OS.

    Windows does not support POSIX fork(), so 'auto' resolves to 'solo' on
    win32 and 'prefork' on macOS/Linux.
    """
    cleaned = (configured_pool or "auto").strip().lower()
    if cleaned not in _VALID_CELERY_POOLS:
        cleaned = "auto"
    if cleaned != "auto":
        return cleaned
    plat = (platform_name or sys.platform).lower()
    return "solo" if plat.startswith("win") else "prefork"


def resolve_tesseract_cmd(
    configured_cmd: str = "tesseract",
    *,
    platform_name: str | None = None,
) -> str | None:
    """Locate the Tesseract OCR binary across PATH and standard Windows/macOS install locations."""
    raw = (configured_cmd or "tesseract").strip()
    if not raw:
        raw = "tesseract"

    found = shutil.which(raw)
    if found:
        return found

    expanded = Path(raw).expanduser()
    if expanded.is_file():
        return str(expanded)

    if Path(raw).name.lower() not in {"tesseract", "tesseract.exe"}:
        return None

    plat = (platform_name or sys.platform).lower()
    candidates: list[Path] = []
    if plat.startswith("win"):
        prog_files = os.environ.get("ProgramFiles", r"C:\Program Files")
        prog_files_x86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
        local_app = os.environ.get("LOCALAPPDATA", "")
        candidates.extend(
            [
                Path(prog_files) / "Tesseract-OCR" / "tesseract.exe",
                Path(prog_files_x86) / "Tesseract-OCR" / "tesseract.exe",
            ]
        )
        if local_app:
            candidates.extend(
                [
                    Path(local_app) / "Programs" / "Tesseract-OCR" / "tesseract.exe",
                    Path(local_app) / "Tesseract-OCR" / "tesseract.exe",
                ]
            )
    elif plat == "darwin":
        candidates.extend(
            [
                Path("/opt/homebrew/bin/tesseract"),
                Path("/usr/local/bin/tesseract"),
            ]
        )
    else:
        candidates.extend(
            [
                Path("/usr/bin/tesseract"),
                Path("/usr/local/bin/tesseract"),
            ]
        )

    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


def apply_low_memory_torch_limits(profile: str) -> None:
    """Bound PyTorch CPU thread count on 8 GB hosts to avoid thread-pool RAM bloat."""
    if profile != "low_8gb":
        return
    try:
        import torch

        cpu_threads = min(4, max(1, (os.cpu_count() or 4) // 2))
        torch.set_num_threads(cpu_threads)
    except Exception:
        pass


def release_process_memory() -> None:
    """Run Python GC and release any cached MPS/CUDA GPU buffers."""
    gc.collect()
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return
    try:
        if hasattr(torch_mod, "mps") and torch_mod.backends.mps.is_available():
            torch_mod.mps.empty_cache()
    except Exception:
        pass
    try:
        if torch_mod.cuda.is_available():
            torch_mod.cuda.empty_cache()
    except Exception:
        pass


def get_memory_budget_snapshot(configured_profile: str = "auto") -> dict[str, Any]:
    """Return cross-platform host memory, swap, and resolved profile telemetry."""
    vm = psutil.virtual_memory()
    swap = psutil.swap_memory()
    proc = psutil.Process()
    profile = detect_memory_profile(configured_profile, total_ram_bytes=vm.total)
    return {
        "platform": sys.platform,
        "memory_profile": profile,
        "cpu_count": os.cpu_count() or 1,
        "host_total_gb": round(vm.total / (1024**3), 2),
        "host_available_gb": round(vm.available / (1024**3), 2),
        "host_used_percent": vm.percent,
        "swap_total_gb": round(swap.total / (1024**3), 2),
        "swap_used_gb": round(swap.used / (1024**3), 2),
        "process_rss_mb": round(proc.memory_info().rss / (1024**2), 2),
    }
