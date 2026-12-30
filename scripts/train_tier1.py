"""Train, calibrate, threshold, and evaluate Tier 1 (RuleBaseline + LightGBM)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from fraud_ring.config import AppConfig, load_config
from fraud_ring.evaluation.metrics import evaluate_predictions
from fraud_ring.features.feature_pipeline import EXCLUDED_COLUMNS
from fraud_ring.models.calibration import (
    IsotonicCalibrator,
    threshold_at_fpr,
    threshold_at_traffic_fraction,
)
from fraud_ring.models.lgbm_scorer import Tier1Scorer
from fraud_ring.models.rules_baseline import RuleBaseline
from fraud_ring.utils.logging import get_logger
from fraud_ring.utils.results import save_result
from fraud_ring.utils.seed import set_seed

logger = get_logger(__name__)


def _plot_roc_curves(
    y_test: np.ndarray,
    rule_test: np.ndarray,
    lgbm_raw_test: np.ndarray,
    lgbm_cal_test: np.ndarray,
    output_path: Path,
) -> None:
    """Plot held-out test ROC curves comparing RuleBaseline and LightGBM."""
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for label, scores, style in (
        ("Rule baseline", rule_test, "--"),
        ("LightGBM (raw)", lgbm_raw_test, "-"),
        ("LightGBM (calibrated)", lgbm_cal_test, ":"),
    ):
        fpr_vals, tpr_vals, _ = roc_curve(y_test, scores)
        ax.plot(fpr_vals, tpr_vals, linestyle=style, linewidth=2, label=label)

    ax.plot([0, 1], [0, 1], linestyle=":", color="#888888", linewidth=1, label="Random")
    ax.set_xlabel("False Positive Rate (FPR)")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("Tier 1 ROC Curves (Held-Out Test Split)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_pr_curves(
    y_test: np.ndarray,
    rule_test: np.ndarray,
    lgbm_raw_test: np.ndarray,
    lgbm_cal_test: np.ndarray,
    output_path: Path,
) -> None:
    """Plot held-out test Precision-Recall curves comparing RuleBaseline and LightGBM."""
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    baseline = float(y_test.mean())
    for label, scores, style in (
        ("Rule baseline", rule_test, "--"),
        ("LightGBM (raw)", lgbm_raw_test, "-"),
        ("LightGBM (calibrated)", lgbm_cal_test, ":"),
    ):
        prec, rec, _ = precision_recall_curve(y_test, scores)
        ax.plot(rec, prec, linestyle=style, linewidth=2, label=label)

    ax.axhline(
        baseline, linestyle=":", color="#888888", linewidth=1, label=f"Prevalence ({baseline:.3f})"
    )
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Tier 1 Precision-Recall Curves (Held-Out Test Split)")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_feature_importance(importance_df: pd.DataFrame, output_path: Path) -> None:
    """Plot top-20 LightGBM features ranked by gain importance."""
    top20 = importance_df.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 6.2))
    ax.barh(top20["feature"].astype(str), top20["importance"], color="#2980b9")
    ax.set_xlabel("Gain Importance")
    ax.set_title("Top-20 LightGBM Features (Gain)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_learning_curves(evals_result: dict[str, Any], output_path: Path) -> None:
    """Plot train vs validation AUC and binary logloss over boosting rounds."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    for metric_name, ax, title in (
        ("auc", axes[0], "ROC-AUC Learning Curve"),
        ("binary_logloss", axes[1], "Binary LogLoss Learning Curve"),
    ):
        for split_name, color in (("train", "#2980b9"), ("val", "#e74c3c")):
            values = evals_result.get(split_name, {}).get(metric_name, [])
            if values:
                ax.plot(
                    range(1, len(values) + 1), values, label=split_name, color=color, linewidth=1.8
                )
        ax.set_xlabel("Boosting round")
        ax.set_ylabel(metric_name)
        ax.set_title(title)
        ax.legend()
        ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def run_tier1_pipeline(
    processed_dir: Path,
    models_dir: Path,
    results_dir: Path,
    figures_dir: Path,
    cfg: AppConfig,
    num_boost_round: int = 1_000,
    early_stopping_rounds: int = 50,
    bootstrap_resamples: int = 1_000,
) -> dict[str, Any]:
    """Train Tier 1 models, calibrate on val, freeze thresholds, evaluate on test, save outputs."""
    t_start = time.perf_counter()

    manifest_path = processed_dir / "feature_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing feature manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    feature_cols: list[str] = list(manifest["feature_columns"])

    forbidden = set(feature_cols) & set(EXCLUDED_COLUMNS)
    if forbidden:
        raise RuntimeError(f"Excluded columns found in feature_manifest: {sorted(forbidden)}")

    logger.info("Loading Stage 2 feature Parquets from %s...", processed_dir)
    train_df = pd.read_parquet(processed_dir / "features_train.parquet")
    val_df = pd.read_parquet(processed_dir / "features_val.parquet")
    test_df = pd.read_parquet(processed_dir / "features_test.parquet")

    y_train = train_df["isFraud"].to_numpy(dtype=np.int64)
    y_val = val_df["isFraud"].to_numpy(dtype=np.int64)
    y_test = test_df["isFraud"].to_numpy(dtype=np.int64)

    X_train = train_df[feature_cols]
    X_val = val_df[feature_cols]
    X_test = test_df[feature_cols]

    # 1. Rule baseline evaluation
    rules = RuleBaseline()
    rule_val, rule_val_hits = rules.score_with_hits(val_df)
    rule_test, rule_test_hits = rules.score_with_hits(test_df)
    rule_tau_fpr1 = threshold_at_fpr(y_val, rule_val, fpr=cfg.cascade.target_fpr)

    rule_val_metrics = evaluate_predictions(
        y_val,
        rule_val,
        threshold=rule_tau_fpr1,
        target_fpr=cfg.cascade.target_fpr,
        compute_ci=False,
    )
    rule_test_metrics = evaluate_predictions(
        y_test,
        rule_test,
        threshold=rule_tau_fpr1,
        target_fpr=cfg.cascade.target_fpr,
        compute_ci=True,
        n_resamples=bootstrap_resamples,
        seed=cfg.seed,
    )

    # 2. LightGBM training (train + val early stopping only; NEVER touch test)
    logger.info(
        "Training Tier 1 LightGBM on %d train rows (%d features)...",
        len(X_train),
        len(feature_cols),
    )
    scorer = Tier1Scorer(seed=cfg.seed)
    scorer.fit(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        num_boost_round=num_boost_round,
        early_stopping_rounds=early_stopping_rounds,
    )
    scorer.save(
        model_path=models_dir / "lgbm.txt",
        params_path=results_dir / "lgbm_params.json",
    )

    p_val_raw = scorer.predict_proba(X_val)
    p_test_raw = scorer.predict_proba(X_test)

    # 3. Isotonic calibration fitted ONLY on validation predictions
    calibrator = IsotonicCalibrator().fit(p_val_raw, y_val)
    calibrator.save(models_dir / "calibrator.joblib")

    p_val_cal = calibrator.transform(p_val_raw)
    p_test_cal = calibrator.transform(p_test_raw)

    # 4. Thresholds chosen on validation ONLY, then frozen for test
    tau_fpr1_raw = threshold_at_fpr(y_val, p_val_raw, fpr=cfg.cascade.target_fpr)
    tau_fpr1_cal = threshold_at_fpr(y_val, p_val_cal, fpr=cfg.cascade.target_fpr)
    tau_gate = threshold_at_traffic_fraction(p_val_cal, fraction=cfg.cascade.tier2_fraction)

    # Gate coverage statistics on val and test
    val_gate_mask = p_val_cal >= tau_gate
    test_gate_mask = p_test_cal >= tau_gate
    val_gate_share = float(val_gate_mask.mean())
    test_gate_share = float(test_gate_mask.mean())
    val_gate_fraud_recall = float((val_gate_mask & (y_val == 1)).sum() / max(1, int(y_val.sum())))
    test_gate_fraud_recall = float(
        (test_gate_mask & (y_test == 1)).sum() / max(1, int(y_test.sum()))
    )

    lgbm_raw_val = evaluate_predictions(
        y_val,
        p_val_raw,
        threshold=tau_fpr1_raw,
        target_fpr=cfg.cascade.target_fpr,
        compute_ci=False,
    )
    lgbm_raw_test = evaluate_predictions(
        y_test,
        p_test_raw,
        threshold=tau_fpr1_raw,
        target_fpr=cfg.cascade.target_fpr,
        compute_ci=True,
        n_resamples=bootstrap_resamples,
        seed=cfg.seed + 10,
    )

    lgbm_cal_val = evaluate_predictions(
        y_val,
        p_val_cal,
        threshold=tau_fpr1_cal,
        target_fpr=cfg.cascade.target_fpr,
        compute_ci=False,
    )
    lgbm_cal_test = evaluate_predictions(
        y_test,
        p_test_cal,
        threshold=tau_fpr1_cal,
        target_fpr=cfg.cascade.target_fpr,
        compute_ci=True,
        n_resamples=bootstrap_resamples,
        seed=cfg.seed + 20,
    )

    test_auc = lgbm_raw_test["roc_auc"]
    if test_auc > 0.97:
        logger.warning(
            "LEAKAGE CHECK WARNING: LightGBM test ROC-AUC=%.4f exceeds 0.97. "
            "Investigate immediately!",
            test_auc,
        )

    elapsed_sec = round(time.perf_counter() - t_start, 3)

    # Save thresholds JSON
    thresholds_metrics: dict[str, Any] = {
        "target_fpr": cfg.cascade.target_fpr,
        "target_tier2_fraction": cfg.cascade.tier2_fraction,
        "tau_fpr1": round(tau_fpr1_cal, 6),
        "tau_fpr1_raw": round(tau_fpr1_raw, 6),
        "tau_gate": round(tau_gate, 6),
        "val_fpr_at_tau_fpr1": lgbm_cal_val["actual_fpr"],
        "test_fpr_at_tau_fpr1": lgbm_cal_test["actual_fpr"],
        "val_gate_traffic_share": round(val_gate_share, 6),
        "val_gate_fraud_recall": round(val_gate_fraud_recall, 6),
        "test_gate_traffic_share": round(test_gate_share, 6),
        "test_gate_fraud_recall": round(test_gate_fraud_recall, 6),
    }
    save_result(
        name="tier_thresholds",
        stage=3,
        metrics=thresholds_metrics,
        config=cfg.to_safe_dict(),
        seed=cfg.seed,
        results_dir=results_dir,
    )

    # Save Tier 1 metrics JSON
    importance_df = scorer.feature_importance(importance_type="gain")
    tier1_metrics: dict[str, Any] = {
        "elapsed_seconds": elapsed_sec,
        "best_iteration": scorer.best_iteration_,
        "scale_pos_weight": round(scorer.scale_pos_weight_, 6),
        "rule_baseline": {
            "val": rule_val_metrics,
            "test": rule_test_metrics,
            "val_rule_hits": rule_val_hits,
            "test_rule_hits": rule_test_hits,
        },
        "lgbm_raw": {
            "val": lgbm_raw_val,
            "test": lgbm_raw_test,
        },
        "lgbm_calibrated": {
            "val": lgbm_cal_val,
            "test": lgbm_cal_test,
        },
        "top_10_features": [
            {"feature": str(row.feature), "gain": round(float(row.importance), 2)}
            for row in importance_df.head(10).itertuples(index=False)
        ],
    }
    save_result(
        name="tier1_metrics",
        stage=3,
        metrics=tier1_metrics,
        config=cfg.to_safe_dict(),
        seed=cfg.seed,
        results_dir=results_dir,
    )

    # Save plots
    figures_dir.mkdir(parents=True, exist_ok=True)
    _plot_roc_curves(
        y_test, rule_test, p_test_raw, p_test_cal, figures_dir / "06_tier1_roc_curve.png"
    )
    _plot_pr_curves(
        y_test, rule_test, p_test_raw, p_test_cal, figures_dir / "07_tier1_pr_curve.png"
    )
    _plot_feature_importance(importance_df, figures_dir / "08_tier1_feature_importance.png")
    _plot_learning_curves(scorer.evals_result_, figures_dir / "09_tier1_learning_curve.png")

    logger.info(
        "Stage 3 complete in %.2fs | Test ROC-AUC raw=%.4f cal=%.4f | Rule=%.4f | "
        "Test FPR@tau_fpr1=%.4f | Gate pass=%.4f (fraud recall=%.4f)",
        elapsed_sec,
        lgbm_raw_test["roc_auc"],
        lgbm_cal_test["roc_auc"],
        rule_test_metrics["roc_auc"],
        lgbm_cal_test["actual_fpr"],
        test_gate_share,
        test_gate_fraud_recall,
    )
    return tier1_metrics


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for Stage 3 Tier 1 training and evaluation."""
    parser = argparse.ArgumentParser(description="Train and evaluate Stage 3 Tier 1 models.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    args = parser.parse_args(argv)

    cfg = load_config(config_path=args.config)
    set_seed(cfg.seed)
    run_tier1_pipeline(
        processed_dir=cfg.paths.processed_data,
        models_dir=cfg.paths.models,
        results_dir=cfg.paths.results,
        figures_dir=cfg.paths.figures,
        cfg=cfg,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
