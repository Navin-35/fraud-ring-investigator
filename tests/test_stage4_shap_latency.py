"""Stage 4 unit tests: TreeSHAP additivity, plain-English mapping, gating, and float32 parity."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from fraud_ring.models.calibration import IsotonicCalibrator
from fraud_ring.models.lgbm_scorer import (
    Tier1Scorer,
    load_feature_names,
    resolve_plain_name,
)


def _make_synthetic_dataset(
    n_rows: int = 300, seed: int = 7
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "log1p_amt": rng.normal(4.0, 1.2, size=n_rows).astype(np.float32),
            "C13": rng.poisson(3.0, size=n_rows).astype(np.float32),
            "V258": rng.normal(0.0, 1.0, size=n_rows).astype(np.float32),
            "card1_freq": rng.uniform(0.001, 0.1, size=n_rows).astype(np.float32),
            "card_tx_count_1h": rng.poisson(1.5, size=n_rows).astype(np.float32),
            "DeviceInfo_freq": rng.uniform(0.001, 0.05, size=n_rows).astype(np.float32),
        }
    )
    logits = 0.9 * X["log1p_amt"] - 3.6 + 1.1 * X["V258"] + 0.5 * X["C13"]
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.uniform(0.0, 1.0, size=n_rows) < probs).astype(np.int32)
    split = int(n_rows * 0.7)
    return (
        X.iloc[:split].reset_index(drop=True),
        y[:split],
        X.iloc[split:].reset_index(drop=True),
        y[split:],
    )


def _fit_synthetic_scorer() -> tuple[Tier1Scorer, pd.DataFrame]:
    X_tr, y_tr, X_va, y_va = _make_synthetic_dataset()
    scorer = Tier1Scorer(
        seed=42,
        params={"num_leaves": 7, "min_child_samples": 10, "learning_rate": 0.1},
    )
    scorer.fit(X_tr, y_tr, X_va, y_va, num_boost_round=25, early_stopping_rounds=10)
    raw_val = scorer.predict_proba(X_va)
    cal = IsotonicCalibrator().fit(raw_val, y_va)
    scorer.set_calibrator(cal)
    exact, templates = load_feature_names()
    scorer.feature_names_ = exact
    scorer.prefix_templates_ = templates
    return scorer, X_va


def test_shap_contributions_plus_bias_equal_raw_output() -> None:
    scorer, X_va = _fit_synthetic_scorer()
    assert scorer.booster_ is not None

    X_np = X_va.to_numpy(dtype=np.float32)
    num_iter = scorer.best_iteration_

    contribs = scorer.booster_.predict(
        X_np,
        pred_contrib=True,
        num_iteration=num_iter,
        num_threads=1,
    )
    raw_margin = scorer.booster_.predict(
        X_np,
        raw_score=True,
        num_iteration=num_iter,
        num_threads=1,
    )
    raw_prob = scorer.booster_.predict(
        X_np,
        num_iteration=num_iter,
        num_threads=1,
    )

    reconstructed_margin = contribs.sum(axis=1)
    assert np.allclose(reconstructed_margin, raw_margin, atol=1e-5)

    reconstructed_prob = 1.0 / (1.0 + np.exp(-reconstructed_margin))
    assert np.allclose(reconstructed_prob, raw_prob, atol=1e-5)


def test_score_row_matches_calibrated_batch() -> None:
    scorer, X_va = _fit_synthetic_scorer()
    assert scorer.calibrator_ is not None

    batch_raw = scorer.predict_proba(X_va)
    batch_cal = scorer.calibrator_.transform(batch_raw)
    X_np = X_va.to_numpy(dtype=np.float32)

    for i in range(15):
        single = scorer.score_row(X_np[i], calibrated=True, num_threads=1)
        assert isinstance(single, float)
        assert 0.0 <= single <= 1.0
        assert single == pytest.approx(float(batch_cal[i]), abs=1e-6)


def test_explain_row_schema_and_plain_names() -> None:
    scorer, X_va = _fit_synthetic_scorer()
    row = X_va.iloc[0].to_numpy(dtype=np.float32)
    reasons = scorer.explain_row(row, top_k=5, num_threads=1)

    assert len(reasons) == 5
    required_keys = {"feature", "shap_value", "feature_value", "direction", "plain_name"}
    abs_shaps: list[float] = []
    for item in reasons:
        assert set(item.keys()) == required_keys
        assert item["direction"] in {"increases_risk", "decreases_risk"}
        assert isinstance(item["plain_name"], str) and len(item["plain_name"]) > 0
        expected_dir = "increases_risk" if item["shap_value"] >= 0.0 else "decreases_risk"
        assert item["direction"] == expected_dir
        abs_shaps.append(abs(item["shap_value"]))

    assert abs_shaps == sorted(abs_shaps, reverse=True)


def test_feature_names_yaml_resolution() -> None:
    exact, templates = load_feature_names()
    assert resolve_plain_name("C13", exact, templates) == "Vesta engineered feature C13"
    assert resolve_plain_name("V258", exact, templates) == "Vesta engineered feature V258"
    assert resolve_plain_name("D1", exact, templates) == "Vesta engineered time-delta feature D1"
    assert resolve_plain_name("M4", exact, templates) == "Vesta match flag M4"
    assert resolve_plain_name("id_31", exact, templates) == "Identity signal id_31"
    assert resolve_plain_name("log1p_amt", exact, templates) == "Log-transformed transaction amount"
    assert resolve_plain_name("unknown_custom_col", exact, templates) == "unknown_custom_col"


def test_explain_runs_only_above_tau_gate() -> None:
    scorer, X_va = _fit_synthetic_scorer()
    X_np = X_va.to_numpy(dtype=np.float32)
    scores = [scorer.score_row(X_np[i], calibrated=True, num_threads=1) for i in range(len(X_np))]
    low_idx = int(np.argmin(scores))
    high_idx = int(np.argmax(scores))

    tau_gate = float((scores[low_idx] + scores[high_idx]) / 2.0)
    assert scores[low_idx] <= tau_gate < scores[high_idx]

    with patch.object(scorer, "explain_row", wraps=scorer.explain_row) as spy:
        low_score, low_reasons = scorer.score_and_explain_row(
            X_np[low_idx], tau_gate=tau_gate, num_threads=1
        )
        assert low_score == pytest.approx(scores[low_idx], abs=1e-6)
        assert low_reasons is None
        assert spy.call_count == 0

        high_score, high_reasons = scorer.score_and_explain_row(
            X_np[high_idx], tau_gate=tau_gate, num_threads=1
        )
        assert high_score == pytest.approx(scores[high_idx], abs=1e-6)
        assert high_reasons is not None
        assert len(high_reasons) == 5
        assert spy.call_count == 1
