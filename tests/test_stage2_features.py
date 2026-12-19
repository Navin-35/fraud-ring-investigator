"""Stage 2 tests for causal feature engineering and leakage prevention."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fraud_ring.config import load_config
from fraud_ring.data.ingest import ingest_frames
from fraud_ring.data.split import save_splits_and_manifest
from fraud_ring.features.feature_pipeline import (
    EXCLUDED_COLUMNS,
    VELOCITY_COLUMNS,
    FeaturePipeline,
    build_entity_key_strings,
    compute_causal_velocity_features,
)
from tests.fixtures.synthetic_ieee_cis import make_synthetic_ieee_cis


def _make_dense_timeline(n_rows: int = 600, seed: int = 123) -> pd.DataFrame:
    """Create a realistic IEEE-CIS-shaped DataFrame with repeating cards/devices and ties."""
    rng = np.random.default_rng(seed)
    tx_df, id_df = make_synthetic_ieee_cis(n_rows=n_rows, identity_rate=0.45, seed=seed)

    # Concentrate card1, addr1, and DeviceInfo so windows and fan-outs are densely populated.
    tx_df["card1"] = rng.choice([1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008], size=n_rows)
    tx_df["addr1"] = rng.choice([110.0, 220.0, np.nan], size=n_rows)
    tx_df["P_emaildomain"] = rng.choice(["gmail.com", "yahoo.com", None], size=n_rows)
    tx_df["TransactionDT"] = np.sort(
        rng.integers(86_400, 86_400 + 12 * 86_400, size=n_rows, dtype=np.int64)
    )
    # Force deliberate duplicate timestamps on several rows.
    for idx in range(5, n_rows, 15):
        tx_df.loc[idx, "TransactionDT"] = tx_df.loc[idx - 1, "TransactionDT"]

    id_df["DeviceType"] = rng.choice(["desktop", "mobile"], size=len(id_df))
    id_df["DeviceInfo"] = rng.choice(["Win10", "iOS", "Pixel", "Mac"], size=len(id_df))
    id_df["id_30"] = rng.choice(["Windows", "iOS 17", None], size=len(id_df))
    id_df["id_31"] = rng.choice(["chrome", "safari", None], size=len(id_df))

    ingested, _ = ingest_frames(tx_df, id_df)
    return ingested


def test_brute_force_oracle_velocity_features() -> None:
    """Compare pipeline velocity features against a slow loop over strictly earlier rows."""
    df = _make_dense_timeline(n_rows=600, seed=123)
    vel_df = compute_causal_velocity_features(df)

    keys = build_entity_key_strings(df)
    dts_list = df["TransactionDT"].tolist()
    amts_list = df["TransactionAmt"].tolist()
    card_list = [str(v) for v in keys["card_key"]]
    dev_list: list[str | None] = [None if pd.isna(v) else str(v) for v in keys["device_key"]]

    rng = np.random.default_rng(2026)
    sampled_indices = rng.choice(len(df), size=200, replace=False)

    windows = (("1h", 3_600), ("24h", 86_400), ("7d", 604_800))

    for row_idx in sampled_indices:
        t_curr = int(dts_list[row_idx])
        amt_curr = float(amts_list[row_idx])
        card_k = card_list[row_idx]
        dev_k = dev_list[row_idx]

        # Slow obvious loop: strictly smaller TransactionDT only (no same-second leakage)
        past_card_rows: list[tuple[int, float, str | None]] = []
        past_dev_rows: list[tuple[int, float, str]] = []

        for j in range(len(df)):
            t_other = int(dts_list[j])
            if t_other >= t_curr:
                continue
            amt_other = float(amts_list[j])
            if card_list[j] == card_k:
                past_card_rows.append((t_other, amt_other, dev_list[j]))
            if dev_k is not None and dev_list[j] == dev_k:
                past_dev_rows.append((t_other, amt_other, card_list[j]))

        # Check card windows
        for w_name, w_sec in windows:
            win_amts = [a for t, a, _ in past_card_rows if t >= t_curr - w_sec]
            exp_cnt = float(len(win_amts))
            exp_sum = float(sum(win_amts)) if win_amts else 0.0
            exp_mean = float(np.mean(win_amts)) if win_amts else 0.0
            exp_std = float(np.std(win_amts, ddof=0)) if len(win_amts) >= 2 else 0.0

            assert vel_df.iloc[row_idx][f"card_tx_count_{w_name}"] == pytest.approx(exp_cnt)
            assert vel_df.iloc[row_idx][f"card_amt_sum_{w_name}"] == pytest.approx(
                exp_sum, rel=1e-4, abs=1e-3
            )
            assert vel_df.iloc[row_idx][f"card_amt_mean_{w_name}"] == pytest.approx(
                exp_mean, rel=1e-4, abs=1e-3
            )
            assert vel_df.iloc[row_idx][f"card_amt_std_{w_name}"] == pytest.approx(
                exp_std, rel=1e-4, abs=1e-3
            )

        # Card extras
        exp_secs = float(t_curr - max(t for t, _, _ in past_card_rows)) if past_card_rows else -1.0
        assert vel_df.iloc[row_idx]["card_secs_since_prev_tx"] == pytest.approx(exp_secs)

        exp_dist_dev_24h = float(
            len({d for t, _, d in past_card_rows if t >= t_curr - 86_400 and d is not None})
        )
        exp_dist_dev_7d = float(
            len({d for t, _, d in past_card_rows if t >= t_curr - 604_800 and d is not None})
        )
        assert vel_df.iloc[row_idx]["card_distinct_devices_24h"] == pytest.approx(exp_dist_dev_24h)
        assert vel_df.iloc[row_idx]["card_distinct_devices_7d"] == pytest.approx(exp_dist_dev_7d)

        all_card_amts = [a for _, a, _ in past_card_rows]
        if len(all_card_amts) >= 2:
            past_mean = float(np.mean(all_card_amts))
            past_std = float(np.std(all_card_amts, ddof=0))
            exp_z = (amt_curr - past_mean) / past_std if past_std > 1e-8 else 0.0
        else:
            exp_z = 0.0
        assert vel_df.iloc[row_idx]["card_amt_zscore"] == pytest.approx(exp_z, rel=1e-4, abs=1e-3)

        # Check device windows
        for w_name, w_sec in windows:
            win_amts = [a for t, a, _ in past_dev_rows if t >= t_curr - w_sec]
            exp_cnt = float(len(win_amts))
            exp_sum = float(sum(win_amts)) if win_amts else 0.0
            exp_mean = float(np.mean(win_amts)) if win_amts else 0.0
            exp_std = float(np.std(win_amts, ddof=0)) if len(win_amts) >= 2 else 0.0

            assert vel_df.iloc[row_idx][f"device_tx_count_{w_name}"] == pytest.approx(exp_cnt)
            assert vel_df.iloc[row_idx][f"device_amt_sum_{w_name}"] == pytest.approx(
                exp_sum, rel=1e-4, abs=1e-3
            )
            assert vel_df.iloc[row_idx][f"device_amt_mean_{w_name}"] == pytest.approx(
                exp_mean, rel=1e-4, abs=1e-3
            )
            assert vel_df.iloc[row_idx][f"device_amt_std_{w_name}"] == pytest.approx(
                exp_std, rel=1e-4, abs=1e-3
            )

        exp_dist_card_24h = float(len({c for t, _, c in past_dev_rows if t >= t_curr - 86_400}))
        exp_dist_card_7d = float(len({c for t, _, c in past_dev_rows if t >= t_curr - 604_800}))
        assert vel_df.iloc[row_idx]["device_distinct_cards_24h"] == pytest.approx(exp_dist_card_24h)
        assert vel_df.iloc[row_idx]["device_distinct_cards_7d"] == pytest.approx(exp_dist_card_7d)


def test_shuffle_input_order_invariance() -> None:
    """Shuffling input row order does not change computed features per TransactionID."""
    df = _make_dense_timeline(n_rows=400, seed=77)
    shuffled_df = df.sample(frac=1.0, random_state=99).reset_index(drop=True)

    pipe_orig = FeaturePipeline().fit(df)
    out_orig = pipe_orig.transform(df).sort_values("TransactionID").reset_index(drop=True)

    # Fit on original train ordering vs shuffled ordering; compare numeric + velocity columns
    pipe_shuf = FeaturePipeline().fit(shuffled_df)
    out_shuf = pipe_shuf.transform(shuffled_df).sort_values("TransactionID").reset_index(drop=True)

    for col in pipe_orig.feature_columns_:
        if isinstance(out_orig[col].dtype, pd.CategoricalDtype):
            assert out_orig[col].astype("string").equals(out_shuf[col].astype("string"))
        else:
            np.testing.assert_allclose(
                out_orig[col].to_numpy(dtype=np.float64),
                out_shuf[col].to_numpy(dtype=np.float64),
                rtol=1e-6,
                atol=1e-6,
                equal_nan=True,
            )


def test_transform_val_uses_train_fitted_stats_only() -> None:
    """Frequency encodings, vocabularies, and categories in val come strictly from train."""
    df = _make_dense_timeline(n_rows=300, seed=55)
    train_df = df.iloc[:200].copy()
    val_df = df.iloc[200:].copy()

    # Inject a brand-new card1 and brand-new P_emaildomain only in val
    val_df["card1"] = val_df["card1"].astype(np.int32)
    val_df["P_emaildomain"] = val_df["P_emaildomain"].astype("string")
    val_df.loc[val_df.index[0], "card1"] = 999_999
    val_df.loc[val_df.index[0], "P_emaildomain"] = "unseen-ring-domain.test"

    pipeline = FeaturePipeline().fit(train_df)
    out_val = pipeline.transform(val_df)

    # Unseen entities in val must get frequency 0.0 and key ID -1
    assert out_val.iloc[0]["card1_freq"] == pytest.approx(0.0)
    assert out_val.iloc[0]["P_emaildomain_freq"] == pytest.approx(0.0)
    assert out_val.iloc[0]["card_key"] == -1
    assert pd.isna(out_val.iloc[0]["P_emaildomain"])

    # Known train card1 must carry train's frequency, unchanged by val repetitions
    known_card = int(train_df.iloc[0]["card1"])
    expected_freq = float((train_df["card1"] == known_card).mean())
    val_known_mask = val_df["card1"] == known_card
    if val_known_mask.any():
        observed = out_val.loc[val_known_mask.to_numpy(), "card1_freq"].iloc[0]
        assert observed == pytest.approx(expected_freq, rel=1e-5)


def test_no_feature_highly_correlated_with_target() -> None:
    """No engineered or passed-through numeric feature has |corr(x, isFraud)| > 0.95."""
    df = _make_dense_timeline(n_rows=500, seed=19)
    pipeline = FeaturePipeline().fit(df)
    transformed = pipeline.transform(df)
    target = transformed["isFraud"].astype(np.float64)

    for col in pipeline.feature_columns_:
        series = transformed[col]
        if not pd.api.types.is_numeric_dtype(series.dtype):
            continue
        vals = series.to_numpy(dtype=np.float64)
        valid = ~np.isnan(vals)
        if valid.sum() < 10 or np.std(vals[valid]) == 0.0 or np.std(target[valid]) == 0.0:
            continue
        corr = float(np.corrcoef(vals[valid], target[valid])[0, 1])
        assert abs(corr) <= 0.95, f"Feature {col} has suspiciously high correlation {corr}"


def test_excluded_columns_never_in_feature_list() -> None:
    """Forbidden ID, label, raw time, and synthetic columns are never listed as features."""
    df = _make_dense_timeline(n_rows=250, seed=31)
    df["is_synthetic"] = 0
    df["ring_id"] = -1

    pipeline = FeaturePipeline().fit(df)
    transformed = pipeline.transform(df)
    manifest = pipeline.build_manifest(transformed)

    for forbidden in EXCLUDED_COLUMNS:
        assert forbidden not in pipeline.feature_columns_
        assert forbidden not in manifest["feature_columns"]
        assert forbidden in manifest["excluded_columns"]

    assert set(VELOCITY_COLUMNS).issubset(set(pipeline.feature_columns_))


def test_pipeline_save_load_and_build_script(tmp_path: Path) -> None:
    """Joblib roundtrip and build_features_pipeline write outputs, manifest, and timing JSON."""
    scripts_dir = Path("scripts").resolve()
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    build_mod = importlib.import_module("build_features")

    tx_df, id_df = make_synthetic_ieee_cis(n_rows=600, identity_rate=0.35, seed=88)
    ingested, mem_report = ingest_frames(tx_df, id_df)

    processed_dir = tmp_path / "processed"
    models_dir = tmp_path / "models"
    results_dir = tmp_path / "results"
    save_splits_and_manifest(ingested, processed_dir=processed_dir, memory_report=mem_report)

    cfg = load_config(Path("configs/default.yaml"), env_file=None)
    summary = build_mod.build_features_pipeline(
        processed_dir=processed_dir,
        models_dir=models_dir,
        results_dir=results_dir,
        cfg=cfg,
    )

    assert summary["rows_total"] == 600
    assert (processed_dir / "features_train.parquet").is_file()
    assert (processed_dir / "features_val.parquet").is_file()
    assert (processed_dir / "features_test.parquet").is_file()
    assert (processed_dir / "feature_manifest.json").is_file()
    assert (models_dir / "feature_pipeline.joblib").is_file()
    assert (results_dir / "features_timing.json").is_file()

    # Check save/load equivalence
    loaded_pipe = FeaturePipeline.load(models_dir / "feature_pipeline.joblib")
    train_raw = pd.read_parquet(processed_dir / "train.parquet")
    out_loaded = loaded_pipe.transform(train_raw)
    assert len(out_loaded) == len(train_raw)

    timing_json = json.loads((results_dir / "features_timing.json").read_text(encoding="utf-8"))
    assert timing_json["stage"] == 2
    assert timing_json["name"] == "features_timing"
    assert timing_json["metrics"]["elapsed_seconds"] > 0
