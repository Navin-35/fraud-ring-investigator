"""Stage 1 tests for download validation, memory optimizer, ingest, split, and EDA."""

from __future__ import annotations

import hashlib
import importlib
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from fraud_ring.config import load_config
from fraud_ring.data.ingest import ingest_frames, ingest_raw_data
from fraud_ring.data.split import save_splits_and_manifest
from fraud_ring.features.memory_optimizer import optimize_memory
from tests.fixtures.synthetic_ieee_cis import make_synthetic_ieee_cis


def test_memory_optimizer_reduces_footprint() -> None:
    """Memory optimizer downcasts float64/int64 and low-cardinality string columns."""
    tx_df, _ = make_synthetic_ieee_cis(n_rows=2_000, seed=42)
    optimized, report = optimize_memory(tx_df)

    assert report["before_mb"] > 0
    assert report["after_mb"] < report["before_mb"]
    assert report["reduction_pct"] > 0
    assert optimized["TransactionAmt"].dtype.name == "float32"
    assert optimized["isFraud"].dtype.name == "int8"
    assert optimized["ProductCD"].dtype.name == "category"


def test_ingest_left_join_ordering_and_uniqueness() -> None:
    """LEFT join preserves all transactions, adds has_identity, and orders events."""
    tx_df, id_df = make_synthetic_ieee_cis(n_rows=2_000, identity_rate=0.25, seed=7)
    ingested, mem_report = ingest_frames(tx_df, id_df)

    assert len(ingested) == len(tx_df)
    assert ingested["TransactionID"].is_unique
    assert set(ingested["has_identity"].unique()).issubset({0, 1})
    assert int(ingested["has_identity"].sum()) == len(id_df)
    assert list(ingested["event_idx"]) == list(range(len(tx_df)))
    assert ingested["TransactionDT"].is_monotonic_increasing
    assert mem_report["reduction_pct"] > 0


def test_ingest_rejects_duplicate_transaction_ids() -> None:
    """Duplicate TransactionID values in transaction or identity raise ValueError."""
    tx_df, id_df = make_synthetic_ieee_cis(n_rows=100, seed=11)
    dup_tx = pd.concat([tx_df, tx_df.iloc[[0]]], ignore_index=True)

    with pytest.raises(ValueError, match="unique"):
        ingest_frames(dup_tx, id_df)


def test_chronological_split_and_manifest_integrity(tmp_path: Path) -> None:
    """Splits are strictly chronological, disjoint, tie-safe, and match manifest hashes."""
    tx_df, id_df = make_synthetic_ieee_cis(n_rows=2_000, identity_rate=0.25, seed=42)

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    tx_df.to_csv(raw_dir / "train_transaction.csv", index=False)
    id_df.to_csv(raw_dir / "train_identity.csv", index=False)

    ingested, mem_report = ingest_raw_data(raw_dir, chunksize=500)
    processed_dir = tmp_path / "processed"
    manifest = save_splits_and_manifest(
        ingested,
        processed_dir=processed_dir,
        train_ratio=0.70,
        val_ratio=0.15,
        seed=42,
        memory_report=mem_report,
    )

    train_df = pd.read_parquet(processed_dir / "train.parquet")
    val_df = pd.read_parquet(processed_dir / "val.parquet")
    test_df = pd.read_parquet(processed_dir / "test.parquet")

    # Strict temporal ordering with zero tied timestamps spanning two splits
    assert train_df["TransactionDT"].max() < val_df["TransactionDT"].min()
    assert val_df["TransactionDT"].max() < test_df["TransactionDT"].min()

    # Zero TransactionID overlap and complete coverage
    train_ids = set(train_df["TransactionID"])
    val_ids = set(val_df["TransactionID"])
    test_ids = set(test_df["TransactionID"])
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)
    assert len(train_ids) + len(val_ids) + len(test_ids) == len(tx_df)

    # Manifest numbers and SHA-256 digests match written Parquet files
    assert manifest["total_rows"] == len(tx_df)
    for split_name, split_df in (("train", train_df), ("val", val_df), ("test", test_df)):
        entry = manifest["splits"][split_name]
        pq_path = processed_dir / f"{split_name}.parquet"
        expected_sha = hashlib.sha256(pq_path.read_bytes()).hexdigest()

        assert entry["rows"] == len(split_df)
        assert entry["fraud_count"] == int(split_df["isFraud"].sum())
        assert entry["fraud_rate"] == pytest.approx(float(split_df["isFraud"].mean()), abs=1e-6)
        assert entry["min_transaction_dt"] == int(split_df["TransactionDT"].min())
        assert entry["max_transaction_dt"] == int(split_df["TransactionDT"].max())
        assert entry["sha256"] == expected_sha


def test_eda_report_writes_json_and_figures(tmp_path: Path) -> None:
    """EDA script generates results/eda.json and all 5 figures on synthetic splits."""
    scripts_dir = Path("scripts").resolve()
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    eda_mod = importlib.import_module("eda_report")

    tx_df, id_df = make_synthetic_ieee_cis(n_rows=2_000, identity_rate=0.25, seed=99)
    ingested, mem_report = ingest_frames(tx_df, id_df)

    processed_dir = tmp_path / "processed"
    figures_dir = tmp_path / "figures"
    results_dir = tmp_path / "results"
    save_splits_and_manifest(ingested, processed_dir=processed_dir, memory_report=mem_report)

    cfg = load_config(Path("configs/default.yaml"), env_file=None)
    out_json = eda_mod.generate_eda_report(
        processed_dir=processed_dir,
        figures_dir=figures_dir,
        results_dir=results_dir,
        cfg=cfg,
    )

    assert out_json.is_file()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["stage"] == 1
    assert payload["name"] == "eda"
    assert payload["metrics"]["before_mb"] > payload["metrics"]["after_mb"]
    assert payload["metrics"]["reduction_pct"] > 0

    expected_figs = (
        "01_weekly_fraud_rate.png",
        "02_amount_by_class.png",
        "03_missing_values_overview.png",
        "04_identity_coverage_over_time.png",
        "05_entity_cardinality.png",
    )
    for fig_name in expected_figs:
        assert (figures_dir / fig_name).is_file()


def test_download_data_fails_cleanly_without_credentials(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Download helper raises clear error without leaking secrets when credentials are absent."""
    scripts_dir = Path("scripts").resolve()
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    dl_mod = importlib.import_module("download_data")

    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path / "no_home"))

    cfg = load_config(Path("configs/default.yaml"), env_file=None)
    cfg.paths.raw_data = tmp_path / "raw"

    with pytest.raises(RuntimeError, match="Kaggle credentials not found"):
        dl_mod.download_ieee_cis(cfg)

    # When both CSVs already exist, no credentials or network calls are needed.
    (cfg.paths.raw_data / "train_transaction.csv").write_text(
        "TransactionID\n1\n", encoding="utf-8"
    )
    (cfg.paths.raw_data / "train_identity.csv").write_text("TransactionID\n1\n", encoding="utf-8")
    ready_paths = dl_mod.download_ieee_cis(cfg)
    assert len(ready_paths) == 2
