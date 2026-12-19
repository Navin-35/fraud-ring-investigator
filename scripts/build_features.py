"""Build causal feature Parquet files, manifest, pipeline artifact, and timing JSON."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

from fraud_ring.config import AppConfig, load_config
from fraud_ring.features.feature_pipeline import (
    EXCLUDED_COLUMNS,
    FeaturePipeline,
    compute_causal_velocity_features,
)
from fraud_ring.utils.logging import get_logger
from fraud_ring.utils.results import save_result
from fraud_ring.utils.seed import set_seed

logger = get_logger(__name__)


def build_features_pipeline(
    processed_dir: Path,
    models_dir: Path,
    results_dir: Path,
    cfg: AppConfig,
) -> dict[str, Any]:
    """Compute causal velocity features across splits, fit on train only, and save outputs."""
    t_start = time.perf_counter()

    train_path = processed_dir / "train.parquet"
    val_path = processed_dir / "val.parquet"
    test_path = processed_dir / "test.parquet"
    for path in (train_path, val_path, test_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing processed split file: {path}")

    logger.info("Loading train/val/test splits from %s...", processed_dir)
    train_df = pd.read_parquet(train_path)
    val_df = pd.read_parquet(val_path)
    test_df = pd.read_parquet(test_path)

    n_train = len(train_df)
    n_val = len(val_df)
    n_test = len(test_df)

    logger.info(
        "Computing causal velocity features across full timeline (%d rows)...",
        n_train + n_val + n_test,
    )
    full_timeline = pd.concat([train_df, val_df, test_df], ignore_index=True)
    vel_full = compute_causal_velocity_features(full_timeline)
    del full_timeline
    gc.collect()

    train_vel = vel_full.iloc[:n_train].reset_index(drop=True)
    val_vel = vel_full.iloc[n_train : n_train + n_val].reset_index(drop=True)
    test_vel = vel_full.iloc[n_train + n_val :].reset_index(drop=True)
    del vel_full
    gc.collect()

    train_with_vel = pd.concat([train_df.reset_index(drop=True), train_vel], axis=1)
    del train_df, train_vel
    val_with_vel = pd.concat([val_df.reset_index(drop=True), val_vel], axis=1)
    del val_df, val_vel
    test_with_vel = pd.concat([test_df.reset_index(drop=True), test_vel], axis=1)
    del test_df, test_vel
    gc.collect()

    logger.info("Fitting FeaturePipeline on TRAIN split only (%d rows)...", n_train)
    pipeline = FeaturePipeline().fit(train_with_vel)

    overlap = set(pipeline.feature_columns_) & set(EXCLUDED_COLUMNS)
    if overlap:
        raise RuntimeError(f"Excluded columns leaked into feature_columns_: {sorted(overlap)}")

    logger.info("Transforming train, val, and test splits...")
    feat_train = pipeline.transform(train_with_vel)
    del train_with_vel
    feat_val = pipeline.transform(val_with_vel)
    del val_with_vel
    feat_test = pipeline.transform(test_with_vel)
    del test_with_vel
    gc.collect()

    processed_dir.mkdir(parents=True, exist_ok=True)
    feat_train.to_parquet(processed_dir / "features_train.parquet", engine="pyarrow", index=False)
    feat_val.to_parquet(processed_dir / "features_val.parquet", engine="pyarrow", index=False)
    feat_test.to_parquet(processed_dir / "features_test.parquet", engine="pyarrow", index=False)

    manifest = pipeline.build_manifest(feat_train)
    manifest["rows"] = {"train": n_train, "val": n_val, "test": n_test}
    manifest_path = processed_dir / "feature_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")

    pipeline_path = pipeline.save(models_dir / "feature_pipeline.joblib")
    elapsed_sec = round(time.perf_counter() - t_start, 3)

    total_rows = n_train + n_val + n_test
    metrics: dict[str, Any] = {
        "elapsed_seconds": elapsed_sec,
        "rows_per_second": round(total_rows / max(elapsed_sec, 1e-6), 2),
        "rows_total": total_rows,
        "rows_train": n_train,
        "rows_val": n_val,
        "rows_test": n_test,
        "num_feature_columns": len(pipeline.feature_columns_),
        "group_counts": manifest["group_counts"],
    }
    timing_path = save_result(
        name="features_timing",
        stage=2,
        metrics=metrics,
        config=cfg.to_safe_dict(),
        seed=cfg.seed,
        results_dir=results_dir,
    )

    logger.info(
        "Built %d features for %d rows in %.3fs. Saved pipeline=%s, timing=%s",
        len(pipeline.feature_columns_),
        total_rows,
        elapsed_sec,
        pipeline_path,
        timing_path,
    )
    return metrics


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for building Stage 2 feature Parquets and manifest."""
    parser = argparse.ArgumentParser(description="Build Stage 2 causal feature files.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    args = parser.parse_args(argv)

    cfg = load_config(config_path=args.config)
    set_seed(cfg.seed)
    build_features_pipeline(
        processed_dir=cfg.paths.processed_data,
        models_dir=cfg.paths.models,
        results_dir=cfg.paths.results,
        cfg=cfg,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
