"""Stage 3 tests for metrics, rule baseline, calibration, thresholds, and split isolation."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from fraud_ring.config import load_config
from fraud_ring.data.ingest import ingest_frames
from fraud_ring.data.split import save_splits_and_manifest
from fraud_ring.evaluation.metrics import (
    bootstrap_ci,
    confusion_matrix_dict,
    precision_at_threshold,
    recall_at_fpr,
    roc_auc,
)
from fraud_ring.models.calibration import (
    IsotonicCalibrator,
    threshold_at_fpr,
    threshold_at_traffic_fraction,
)
from fraud_ring.models.lgbm_scorer import Tier1Scorer
from fraud_ring.models.rules_baseline import RuleBaseline
from tests.fixtures.synthetic_ieee_cis import make_synthetic_ieee_cis


def test_threshold_at_fpr_and_recall_on_toy_data() -> None:
    """threshold_at_fpr and recall_at_fpr match hand-computed toy answers."""
    # 10 negatives, 4 positives -> at fpr=0.20, max_fp = floor(0.20 * 10) = 2
    y_true = np.array([1, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    y_score = np.array(
        [0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.50, 0.40, 0.30, 0.20, 0.15, 0.10, 0.05]
    )

    # Lowest threshold with <= 2 false positives (0.85 and 0.75) is 0.75 -> catches 3/4 positives
    tau = threshold_at_fpr(y_true, y_score, fpr=0.20)
    assert tau == pytest.approx(0.75)
    assert recall_at_fpr(y_true, y_score, fpr=0.20) == pytest.approx(0.75)
    assert precision_at_threshold(y_true, y_score, tau) == pytest.approx(3 / 5)

    cm = confusion_matrix_dict(y_true, y_score, tau)
    assert cm["tp"] == 3
    assert cm["fp"] == 2
    assert cm["fpr"] == pytest.approx(0.20)


def test_threshold_at_traffic_fraction() -> None:
    """Traffic gate selects threshold letting roughly target fraction pass."""
    scores = np.linspace(0.0, 1.0, 101)
    tau_gate = threshold_at_traffic_fraction(scores, fraction=0.05)
    assert tau_gate == pytest.approx(0.95)
    assert float((scores >= tau_gate).mean()) == pytest.approx(6 / 101, abs=0.02)


def test_isotonic_calibrator_is_monotone_and_bounded(tmp_path: Path) -> None:
    """Isotonic calibration output is non-decreasing in score and bounded in [0, 1]."""
    rng = np.random.default_rng(7)
    p_val = rng.uniform(0.0, 1.0, size=200)
    y_val = (rng.random(200) < p_val).astype(np.int64)

    cal = IsotonicCalibrator().fit(p_val, y_val)
    grid = np.linspace(0.0, 1.0, 100)
    calibrated = cal.transform(grid)

    assert np.all(np.diff(calibrated) >= -1e-12)
    assert np.all((calibrated >= 0.0) & (calibrated <= 1.0))

    saved_path = cal.save(tmp_path / "calibrator.joblib")
    loaded = IsotonicCalibrator.load(saved_path)
    np.testing.assert_allclose(loaded.transform(grid), calibrated)


def test_rule_baseline_scores_in_unit_interval() -> None:
    """RuleBaseline outputs scores in [0, 1] and tracks per-rule hit counts."""
    df = pd.DataFrame(
        {
            "TransactionAmt": [600.0, 20.0],
            "card_tx_count_7d": [0.0, 10.0],
            "card_tx_count_1h": [6.0, 0.0],
            "device_distinct_cards_24h": [4.0, 0.0],
            "card_distinct_devices_24h": [3.0, 0.0],
            "card_secs_since_prev_tx": [100.0, 10_000.0],
            "card_amt_zscore": [4.0, 0.2],
            "amount_cents": [1, 0],
            "has_identity": [0, 1],
            "email_match": [0, 1],
            "P_emaildomain": ["a.com", "b.com"],
            "R_emaildomain": ["c.com", "b.com"],
        }
    )
    scores, hits = RuleBaseline().score_with_hits(df)
    assert scores[0] == pytest.approx(1.0)
    assert scores[1] == pytest.approx(0.0)
    assert sum(hits.values()) == len(hits)


def test_bootstrap_ci_deterministic_and_brackets_estimate() -> None:
    """Bootstrap 95% CI is reproducible and brackets the point estimate."""
    y_true = np.array([0] * 40 + [1] * 10)
    y_score = np.concatenate([np.linspace(0.0, 0.6, 40), np.linspace(0.4, 1.0, 10)])

    ci_a = bootstrap_ci(y_true, y_score, roc_auc, n_resamples=200, seed=42)
    ci_b = bootstrap_ci(y_true, y_score, roc_auc, n_resamples=200, seed=42)

    assert ci_a == ci_b
    assert ci_a["ci_low"] <= ci_a["estimate"] <= ci_a["ci_high"]


def test_train_tier1_isolation_and_outputs(tmp_path: Path) -> None:
    """Fit and calibration receive only train/val splits, never test, and write all artifacts."""
    scripts_dir = Path("scripts").resolve()
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    build_mod = importlib.import_module("build_features")
    train_mod = importlib.import_module("train_tier1")

    tx_df, id_df = make_synthetic_ieee_cis(n_rows=800, identity_rate=0.35, fraud_rate=0.10, seed=5)
    ingested, mem_report = ingest_frames(tx_df, id_df)

    processed_dir = tmp_path / "processed"
    models_dir = tmp_path / "models"
    results_dir = tmp_path / "results"
    figures_dir = tmp_path / "figures"

    save_splits_and_manifest(ingested, processed_dir=processed_dir, memory_report=mem_report)
    cfg = load_config(Path("configs/default.yaml"), env_file=None)
    build_mod.build_features_pipeline(processed_dir, models_dir, results_dir, cfg)

    n_train = len(pd.read_parquet(processed_dir / "features_train.parquet"))
    n_val = len(pd.read_parquet(processed_dir / "features_val.parquet"))
    fit_sizes: list[tuple[int, int]] = []
    cal_sizes: list[int] = []

    orig_fit = Tier1Scorer.fit
    orig_cal_fit = IsotonicCalibrator.fit

    def spy_fit(self: Tier1Scorer, X_train, y_train, X_val, y_val, **kwargs):  # type: ignore[no-untyped-def]
        fit_sizes.append((len(X_train), len(X_val)))
        return orig_fit(self, X_train, y_train, X_val, y_val, **kwargs)

    def spy_cal_fit(self: IsotonicCalibrator, p_val, y_val):  # type: ignore[no-untyped-def]
        cal_sizes.append(len(p_val))
        return orig_cal_fit(self, p_val, y_val)

    with (
        patch.object(Tier1Scorer, "fit", spy_fit),
        patch.object(IsotonicCalibrator, "fit", spy_cal_fit),
    ):
        train_mod.run_tier1_pipeline(
            processed_dir=processed_dir,
            models_dir=models_dir,
            results_dir=results_dir,
            figures_dir=figures_dir,
            cfg=cfg,
            num_boost_round=30,
            early_stopping_rounds=10,
            bootstrap_resamples=50,
        )

    assert fit_sizes == [(n_train, n_val)]
    assert cal_sizes == [n_val]

    assert (models_dir / "lgbm.txt").is_file()
    assert (models_dir / "calibrator.joblib").is_file()
    assert (results_dir / "lgbm_params.json").is_file()
    assert (results_dir / "tier_thresholds.json").is_file()
    assert (results_dir / "tier1_metrics.json").is_file()

    metrics_payload = json.loads((results_dir / "tier1_metrics.json").read_text(encoding="utf-8"))
    assert metrics_payload["stage"] == 3
    assert "roc_auc_ci95" in metrics_payload["metrics"]["lgbm_calibrated"]["test"]

    for fig_name in (
        "06_tier1_roc_curve.png",
        "07_tier1_pr_curve.png",
        "08_tier1_feature_importance.png",
        "09_tier1_learning_curve.png",
    ):
        assert (figures_dir / fig_name).is_file()
