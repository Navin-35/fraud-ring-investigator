"""Structured experiment result writer for the results ledger."""

from __future__ import annotations

import ctypes
import json
import os
import platform
import re
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def _get_git_commit() -> str:
    """Return the short HEAD commit hash or 'uncommitted' when unavailable."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return "uncommitted"

    if proc.returncode != 0:
        return "uncommitted"
    commit = proc.stdout.strip()
    return commit if commit else "uncommitted"


def _get_ram_gb() -> float | None:
    """Estimate total system memory in GB using standard-library calls."""
    if os.name == "nt":

        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        windll = getattr(ctypes, "windll", None)
        if windll is not None and windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return float(round(float(status.ullTotalPhys) / (1024**3), 2))
        return None

    sysconf = getattr(os, "sysconf", None)
    if callable(sysconf):
        try:
            page_size = int(sysconf("SC_PAGE_SIZE"))
            phys_pages = int(sysconf("SC_PHYS_PAGES"))
            return round((page_size * phys_pages) / (1024**3), 2)
        except (OSError, ValueError):
            return None
    return None


def _get_hardware_info() -> dict[str, Any]:
    """Collect lightweight hardware metadata without heavy runtime dependencies."""
    cpu = platform.processor() or platform.machine() or "unknown"
    return {
        "cpu": cpu,
        "ram_gb": _get_ram_gb(),
        "gpu": None,
    }


def save_result(
    name: str,
    stage: int,
    metrics: dict[str, Any],
    config: dict[str, Any] | None = None,
    seed: int = 42,
    results_dir: Path | str = Path("results"),
) -> Path:
    """Write a standardized result JSON file under ``results/<name>.json``.

    Args:
        name: Logical result identifier (letters, digits, ``_``, ``-``, ``.``).
        stage: Integer pipeline stage number (0..16).
        metrics: Measured metrics dictionary to record.
        config: Non-secret configuration snapshot used to produce the metrics.
        seed: Random seed used for the run.
        results_dir: Directory where result JSON files are stored.

    Returns:
        Path to the written JSON file.
    """
    if not _SAFE_NAME_RE.match(name):
        raise ValueError(
            f"Invalid result name '{name}'. Use only letters, digits, '_', '-', and '.'."
        )
    if stage < 0:
        raise ValueError(f"Stage must be non-negative, got {stage}")

    target_dir = Path(results_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    output_path = target_dir / f"{name}.json"

    payload: dict[str, Any] = {
        "stage": stage,
        "name": name,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "git_commit": _get_git_commit(),
        "seed": seed,
        "hardware": _get_hardware_info(),
        "config": config or {},
        "metrics": metrics,
    }

    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=str)
        handle.write("\n")

    return output_path
