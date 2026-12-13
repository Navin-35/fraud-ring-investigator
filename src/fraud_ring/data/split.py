"""Strict chronological 70/15/15 split and hashed manifest generation."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fraud_ring.config import load_config
from fraud_ring.data.ingest import ingest_raw_data
from fraud_ring.utils.logging import get_logger
from fraud_ring.utils.seed import set_seed

logger = get_logger(__name__)


def _sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest for a file on disk."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _adjust_boundary_for_ties(
    timestamps: np.ndarray,
    target_idx: int,
    min_idx: int,
    max_idx: int,
) -> int:
    """Move a split boundary so identical TransactionDT values never span two splits."""
    n_rows = len(timestamps)
    if target_idx <= min_idx or target_idx >= max_idx:
        raise ValueError(
            f"Target split index {target_idx} leaves empty partition in [{min_idx}, {max_idx}]."
        )

    if timestamps[target_idx - 1] != timestamps[target_idx]:
        return target_idx

    tie_value = timestamps[target_idx]

    right = target_idx
    while right < n_rows and timestamps[right] == tie_value:
        right += 1

    left = target_idx
    while left > 0 and timestamps[left - 1] == tie_value:
        left -= 1

    candidates = [idx for idx in (left, right) if min_idx < idx < max_idx]
    if not candidates:
        raise ValueError(
            "Unable to place split boundary without splitting identical TransactionDT rows "
            "or leaving an empty split."
        )
    return min(candidates, key=lambda idx: abs(idx - target_idx))


def temporal_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a chronologically ordered DataFrame into train, val, and test DataFrames.

    Rows sharing an identical ``TransactionDT`` are kept in the same split so
    ``max(train.TransactionDT) < min(val.TransactionDT)`` and
    ``max(val.TransactionDT) < min(test.TransactionDT)``.
    """
    if len(df) < 3:
        raise ValueError(f"Need at least 3 rows for train/val/test split, got {len(df)}.")

    ordered = df.sort_values(
        by=["TransactionDT", "TransactionID"],
        ascending=[True, True],
        kind="mergesort",
    ).reset_index(drop=True)

    timestamps = ordered["TransactionDT"].to_numpy()
    n_rows = len(ordered)

    raw_train_end = int(round(n_rows * train_ratio))
    raw_val_end = int(round(n_rows * (train_ratio + val_ratio)))

    train_end = _adjust_boundary_for_ties(
        timestamps,
        target_idx=raw_train_end,
        min_idx=0,
        max_idx=n_rows - 1,
    )
    val_end = _adjust_boundary_for_ties(
        timestamps,
        target_idx=max(raw_val_end, train_end + 1),
        min_idx=train_end,
        max_idx=n_rows,
    )

    train_df = ordered.iloc[:train_end].copy()
    val_df = ordered.iloc[train_end:val_end].copy()
    test_df = ordered.iloc[val_end:].copy()

    if not (
        train_df["TransactionDT"].max() < val_df["TransactionDT"].min()
        and val_df["TransactionDT"].max() < test_df["TransactionDT"].min()
    ):
        raise RuntimeError("Temporal split violated strict timestamp ordering across splits.")

    return train_df, val_df, test_df


def _split_stats(split_df: pd.DataFrame, file_path: Path, total_rows: int) -> dict[str, Any]:
    """Build summary statistics and file hash for one split."""
    return {
        "rows": int(len(split_df)),
        "fraction": round(float(len(split_df) / total_rows), 6),
        "fraud_count": int(split_df["isFraud"].sum()),
        "fraud_rate": round(float(split_df["isFraud"].mean()), 6),
        "min_transaction_dt": int(split_df["TransactionDT"].min()),
        "max_transaction_dt": int(split_df["TransactionDT"].max()),
        "identity_coverage": round(float(split_df["has_identity"].mean()), 6),
        "file": str(file_path).replace("\\", "/"),
        "sha256": _sha256_file(file_path),
    }


def save_splits_and_manifest(
    df: pd.DataFrame,
    processed_dir: Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
    memory_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Split ``df``, write Parquet outputs, and save ``split_manifest.json``."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    train_df, val_df, test_df = temporal_split(df, train_ratio=train_ratio, val_ratio=val_ratio)

    split_frames = {
        "train": train_df,
        "val": val_df,
        "test": test_df,
    }
    split_manifest_entries: dict[str, Any] = {}
    total_rows = len(df)

    for split_name, split_df in split_frames.items():
        parquet_path = processed_dir / f"{split_name}.parquet"
        split_df.to_parquet(parquet_path, engine="pyarrow", index=False)
        split_manifest_entries[split_name] = _split_stats(split_df, parquet_path, total_rows)

    min_dt = int(df["TransactionDT"].min())
    max_dt = int(df["TransactionDT"].max())
    manifest: dict[str, Any] = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "seed": seed,
        "total_rows": int(total_rows),
        "num_columns": int(df.shape[1]),
        "overall_fraud_count": int(df["isFraud"].sum()),
        "overall_fraud_rate": round(float(df["isFraud"].mean()), 6),
        "overall_identity_coverage": round(float(df["has_identity"].mean()), 6),
        "min_transaction_dt": min_dt,
        "max_transaction_dt": max_dt,
        "time_span_days": round(float((max_dt - min_dt) / 86400.0), 2),
        "memory_report": memory_report or {},
        "splits": split_manifest_entries,
    }

    manifest_path = processed_dir / "split_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")

    logger.info("Saved splits and manifest to %s", processed_dir)
    return manifest


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for ingesting raw CSVs and saving chronological Parquet splits."""
    parser = argparse.ArgumentParser(description="Ingest and split IEEE-CIS data chronologically.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    args = parser.parse_args(argv)

    cfg = load_config(config_path=args.config)
    set_seed(cfg.seed)

    merged_df, mem_report = ingest_raw_data(cfg.paths.raw_data)
    save_splits_and_manifest(
        merged_df,
        processed_dir=cfg.paths.processed_data,
        train_ratio=cfg.split.train_ratio,
        val_ratio=cfg.split.val_ratio,
        seed=cfg.seed,
        memory_report=mem_report,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
