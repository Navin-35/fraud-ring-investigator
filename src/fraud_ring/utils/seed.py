"""Deterministic random seed utilities."""

from __future__ import annotations

import importlib
import os
import random


def set_seed(seed: int = 42) -> int:
    """Seed Python's RNG (and optional scientific libraries if installed).

    Args:
        seed: Non-negative integer seed value.

    Returns:
        The seed value applied.
    """
    if seed < 0:
        raise ValueError(f"Seed must be non-negative, got {seed}")

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    # Seed optional libraries only when already installed so Stage 0 stays lightweight.
    for module_name, attr_path in (
        ("numpy.random", "seed"),
        ("torch", "manual_seed"),
    ):
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        seed_fn = getattr(module, attr_path, None)
        if callable(seed_fn):
            seed_fn(seed)

    return seed
