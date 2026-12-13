"""Generate Stage 1 exploratory data analysis metrics and figures."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fraud_ring.config import AppConfig, load_config
from fraud_ring.utils.logging import get_logger
from fraud_ring.utils.results import save_result

logger = get_logger(__name__)

_ENTITY_COLS = ("card1", "addr1", "P_emaildomain", "DeviceInfo")


def _load_splits(processed_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load train/val/test Parquet splits and split_manifest.json."""
    manifest_path = processed_dir / "split_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing split manifest: {manifest_path}")

    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest: dict[str, Any] = json.load(handle)

    frames: list[pd.DataFrame] = []
    for split_name in ("train", "val", "test"):
        pq_path = processed_dir / f"{split_name}.parquet"
        if not pq_path.is_file():
            raise FileNotFoundError(f"Missing split file: {pq_path}")
        part = pd.read_parquet(pq_path)
        part["_split"] = split_name
        frames.append(part)

    combined = pd.concat(frames, ignore_index=True)
    return combined, manifest


def _plot_weekly_fraud_rate(
    df: pd.DataFrame,
    manifest: dict[str, Any],
    output_path: Path,
) -> None:
    """Plot weekly fraud rate and volume across the chronological timeline."""
    min_dt = int(df["TransactionDT"].min())
    weeks = ((df["TransactionDT"].astype(np.int64) - min_dt) // (7 * 86400)).astype(int)
    weekly = (
        df.assign(_week=weeks)
        .groupby("_week", observed=True)
        .agg(fraud_rate=("isFraud", "mean"), tx_count=("isFraud", "size"))
        .reset_index()
    )

    fig, ax1 = plt.subplots(figsize=(9, 4.5))
    ax1.plot(
        weekly["_week"],
        weekly["fraud_rate"] * 100.0,
        marker="o",
        color="#c0392b",
        linewidth=2,
        label="Fraud rate (%)",
    )
    ax1.set_xlabel("Week since start of dataset")
    ax1.set_ylabel("Fraud rate (%)", color="#c0392b")
    ax1.tick_params(axis="y", labelcolor="#c0392b")

    ax2 = ax1.twinx()
    ax2.bar(
        weekly["_week"],
        weekly["tx_count"],
        alpha=0.22,
        color="#2c3e50",
        label="Transactions",
    )
    ax2.set_ylabel("Transactions per week", color="#2c3e50")

    splits = manifest.get("splits", {})
    for boundary_name in ("train", "val"):
        max_split_dt = splits.get(boundary_name, {}).get("max_transaction_dt")
        if max_split_dt is not None:
            boundary_week = (int(max_split_dt) - min_dt) / (7.0 * 86400.0)
            ax1.axvline(boundary_week, linestyle="--", color="#555555", linewidth=1.2)

    ax1.set_title("Weekly Fraud Rate and Transaction Volume Over Time")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_amount_distribution(df: pd.DataFrame, output_path: Path) -> None:
    """Plot log1p(TransactionAmt) distribution split by fraud label."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    legit_amt = np.log1p(df.loc[df["isFraud"] == 0, "TransactionAmt"].clip(lower=0))
    fraud_amt = np.log1p(df.loc[df["isFraud"] == 1, "TransactionAmt"].clip(lower=0))

    ax.hist(legit_amt, bins=50, density=True, alpha=0.55, color="#2980b9", label="Non-fraud (0)")
    ax.hist(fraud_amt, bins=50, density=True, alpha=0.55, color="#e74c3c", label="Fraud (1)")
    ax.set_xlabel("log1p(TransactionAmt)")
    ax.set_ylabel("Density")
    ax.set_title("Transaction Amount Distribution by Class")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_missing_overview(df: pd.DataFrame, output_path: Path) -> dict[str, float]:
    """Plot missing-value overview across columns and return summary metrics."""
    missing_pct = (df.drop(columns=["_split"], errors="ignore").isna().mean() * 100.0).sort_values(
        ascending=False
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].hist(missing_pct.values, bins=20, color="#34495e", edgecolor="white")
    axes[0].set_xlabel("Missing values (%)")
    axes[0].set_ylabel("Number of columns")
    axes[0].set_title("Distribution of Column Missingness")

    top_n = missing_pct.head(15).iloc[::-1]
    axes[1].barh(top_n.index.astype(str), top_n.values, color="#7f8c8d")
    axes[1].set_xlabel("Missing values (%)")
    axes[1].set_title("Top 15 Highest-Missingness Columns")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    return {
        "overall_missing_pct": round(float(missing_pct.mean()), 2),
        "cols_gt_50pct_missing": int((missing_pct > 50.0).sum()),
        "cols_gt_90pct_missing": int((missing_pct > 90.0).sum()),
    }


def _plot_identity_coverage(
    df: pd.DataFrame,
    manifest: dict[str, Any],
    output_path: Path,
) -> None:
    """Plot weekly share of transactions that have an identity table match."""
    min_dt = int(df["TransactionDT"].min())
    weeks = ((df["TransactionDT"].astype(np.int64) - min_dt) // (7 * 86400)).astype(int)
    weekly = (
        df.assign(_week=weeks).groupby("_week", observed=True)["has_identity"].mean().reset_index()
    )

    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.plot(
        weekly["_week"],
        weekly["has_identity"] * 100.0,
        marker="o",
        color="#16a085",
        linewidth=2,
    )

    splits = manifest.get("splits", {})
    for boundary_name in ("train", "val"):
        max_split_dt = splits.get(boundary_name, {}).get("max_transaction_dt")
        if max_split_dt is not None:
            boundary_week = (int(max_split_dt) - min_dt) / (7.0 * 86400.0)
            ax.axvline(boundary_week, linestyle="--", color="#555555", linewidth=1.2)

    ax.set_xlabel("Week since start of dataset")
    ax.set_ylabel("Identity coverage (%)")
    ax.set_title("Identity Table Coverage Over Time")
    ax.set_ylim(0, 100)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_entity_cardinality(df: pd.DataFrame, output_path: Path) -> dict[str, int]:
    """Plot unique non-null counts for key entity identifier columns."""
    cardinality: dict[str, int] = {}
    for col in _ENTITY_COLS:
        cardinality[col] = int(df[col].nunique(dropna=True)) if col in df.columns else 0

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    names = list(cardinality.keys())
    counts = list(cardinality.values())
    bars = ax.bar(names, counts, color=["#2980b9", "#8e44ad", "#d35400", "#27ae60"])
    for bar, count in zip(bars, counts, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"{count:,}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_ylabel("Distinct non-null values")
    ax.set_title("Cardinality of Key Entity Columns")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    return cardinality


def generate_eda_report(
    processed_dir: Path,
    figures_dir: Path,
    results_dir: Path,
    cfg: AppConfig,
) -> Path:
    """Create Stage 1 EDA figures and write results/eda.json."""
    df, manifest = _load_splits(processed_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    _plot_weekly_fraud_rate(df, manifest, figures_dir / "01_weekly_fraud_rate.png")
    _plot_amount_distribution(df, figures_dir / "02_amount_by_class.png")
    missing_summary = _plot_missing_overview(df, figures_dir / "03_missing_values_overview.png")
    _plot_identity_coverage(df, manifest, figures_dir / "04_identity_coverage_over_time.png")
    cardinality = _plot_entity_cardinality(df, figures_dir / "05_entity_cardinality.png")

    mem_report = manifest.get("memory_report", {})
    splits_summary = {
        name: {
            "rows": info.get("rows"),
            "fraud_rate": info.get("fraud_rate"),
            "identity_coverage": info.get("identity_coverage"),
            "min_transaction_dt": info.get("min_transaction_dt"),
            "max_transaction_dt": info.get("max_transaction_dt"),
        }
        for name, info in manifest.get("splits", {}).items()
    }

    metrics: dict[str, Any] = {
        "before_mb": mem_report.get("before_mb"),
        "after_mb": mem_report.get("after_mb"),
        "reduction_pct": mem_report.get("reduction_pct"),
        "total_rows": manifest.get("total_rows"),
        "num_columns": manifest.get("num_columns"),
        "overall_fraud_rate": manifest.get("overall_fraud_rate"),
        "overall_identity_coverage": manifest.get("overall_identity_coverage"),
        "time_span_days": manifest.get("time_span_days"),
        "cardinality": cardinality,
        "missing": missing_summary,
        "splits": splits_summary,
    }

    out_path = save_result(
        name="eda",
        stage=1,
        metrics=metrics,
        config=cfg.to_safe_dict(),
        seed=cfg.seed,
        results_dir=results_dir,
    )
    logger.info("Wrote EDA metrics to %s and 5 figures to %s", out_path, figures_dir)
    return out_path


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for generating Stage 1 EDA outputs."""
    parser = argparse.ArgumentParser(
        description="Generate Stage 1 EDA figures and results/eda.json."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    args = parser.parse_args(argv)

    cfg = load_config(config_path=args.config)
    generate_eda_report(
        processed_dir=cfg.paths.processed_data,
        figures_dir=cfg.paths.figures,
        results_dir=cfg.paths.results,
        cfg=cfg,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
