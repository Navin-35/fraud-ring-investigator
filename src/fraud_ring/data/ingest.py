"""Ingestion and temporal ordering for IEEE-CIS transaction and identity tables."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fraud_ring.features.memory_optimizer import optimize_memory
from fraud_ring.utils.logging import get_logger

logger = get_logger(__name__)

_REQUIRED_TX_COLS = ("TransactionID", "TransactionDT", "isFraud")
_REQUIRED_ID_COLS = ("TransactionID",)


def _read_csv_in_chunks(path: Path, chunksize: int) -> tuple[pd.DataFrame, float]:
    """Read a CSV in chunks, downcasting floats early to limit peak RAM."""
    chunks: list[pd.DataFrame] = []
    raw_mb = 0.0

    for chunk in pd.read_csv(path, chunksize=chunksize, low_memory=False):
        raw_mb += float(chunk.memory_usage(deep=True).sum() / (1024**2))
        float_cols = chunk.select_dtypes(include=["float64"]).columns
        for col in float_cols:
            chunk[col] = chunk[col].astype(np.float32)
        chunks.append(chunk)

    if not chunks:
        empty_df = pd.read_csv(path, nrows=0)
        return empty_df, 0.0

    combined = pd.concat(chunks, ignore_index=True)
    return combined, raw_mb


def _validate_inputs(transaction_df: pd.DataFrame, identity_df: pd.DataFrame) -> None:
    """Validate required columns and TransactionID uniqueness in both tables."""
    missing_tx = [col for col in _REQUIRED_TX_COLS if col not in transaction_df.columns]
    if missing_tx:
        raise ValueError(f"transaction_df missing required columns: {missing_tx}")

    missing_id = [col for col in _REQUIRED_ID_COLS if col not in identity_df.columns]
    if missing_id:
        raise ValueError(f"identity_df missing required columns: {missing_id}")

    if transaction_df["TransactionID"].isna().any():
        raise ValueError("transaction_df contains null TransactionID values.")
    if not transaction_df["TransactionID"].is_unique:
        raise ValueError("transaction_df TransactionID must be unique.")

    if identity_df["TransactionID"].isna().any():
        raise ValueError("identity_df contains null TransactionID values.")
    if not identity_df["TransactionID"].is_unique:
        raise ValueError("identity_df TransactionID must be unique.")


def ingest_frames(
    transaction_df: pd.DataFrame,
    identity_df: pd.DataFrame,
    raw_before_mb: float | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """LEFT JOIN transaction and identity DataFrames, sort chronologically, and optimize memory.

    Args:
        transaction_df: Raw transaction table with labels.
        identity_df: Raw identity table (sparse subset of transactions).
        raw_before_mb: Optional pre-chunk-downcast memory footprint in MB.

    Returns:
        Tuple of ``(ingested_df, memory_report)``.
    """
    _validate_inputs(transaction_df, identity_df)

    measured_before_mb = raw_before_mb
    if measured_before_mb is None:
        measured_before_mb = float(
            (
                transaction_df.memory_usage(deep=True).sum()
                + identity_df.memory_usage(deep=True).sum()
            )
            / (1024**2)
        )

    merged = pd.merge(
        transaction_df,
        identity_df,
        on="TransactionID",
        how="left",
        suffixes=("", "_identity"),
    )
    if len(merged) != len(transaction_df):
        raise RuntimeError(
            f"LEFT join changed row count from {len(transaction_df)} to {len(merged)}."
        )

    merged = merged.sort_values(
        by=["TransactionDT", "TransactionID"],
        ascending=[True, True],
        kind="mergesort",
    ).reset_index(drop=True)

    id_set = set(identity_df["TransactionID"].tolist())
    extra_cols = pd.DataFrame(
        {
            "has_identity": merged["TransactionID"].isin(id_set).to_numpy(dtype=np.int8),
            "event_idx": np.arange(len(merged), dtype=np.int32),
        },
        index=merged.index,
    )
    merged = pd.concat([merged, extra_cols], axis=1)

    optimized_df, opt_report = optimize_memory(merged)
    after_mb = opt_report["after_mb"]
    before_mb = round(max(measured_before_mb, opt_report["before_mb"]), 4)
    reduction_pct = round(((before_mb - after_mb) / before_mb * 100.0), 2) if before_mb > 0 else 0.0

    report: dict[str, float] = {
        "before_mb": before_mb,
        "after_mb": after_mb,
        "reduction_pct": reduction_pct,
    }
    return optimized_df, report


def ingest_raw_data(
    raw_dir: Path,
    chunksize: int = 100_000,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load raw IEEE-CIS CSV files from disk, join, sort, and downcast memory."""
    tx_path = raw_dir / "train_transaction.csv"
    id_path = raw_dir / "train_identity.csv"

    if not tx_path.is_file():
        raise FileNotFoundError(f"Missing raw file: {tx_path}")
    if not id_path.is_file():
        raise FileNotFoundError(f"Missing raw file: {id_path}")

    logger.info("Reading %s (chunksize=%d)...", tx_path, chunksize)
    tx_df, tx_before_mb = _read_csv_in_chunks(tx_path, chunksize=chunksize)

    logger.info("Reading %s (chunksize=%d)...", id_path, chunksize)
    id_df, id_before_mb = _read_csv_in_chunks(id_path, chunksize=chunksize)

    merged_df, mem_report = ingest_frames(
        tx_df,
        id_df,
        raw_before_mb=tx_before_mb + id_before_mb,
    )
    logger.info(
        "Ingested %d rows (%d cols). Memory: %.2f MB -> %.2f MB (%.2f%% reduction).",
        len(merged_df),
        merged_df.shape[1],
        mem_report["before_mb"],
        mem_report["after_mb"],
        mem_report["reduction_pct"],
    )
    return merged_df, mem_report
