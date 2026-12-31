"""Benchmark single-row Tier 1 LightGBM latency (score-only vs score+SHAP)."""

from __future__ import annotations

import json
import platform
import sys
import time
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from fraud_ring.config import load_config
from fraud_ring.models.lgbm_scorer import Tier1Scorer
from fraud_ring.utils.logging import get_logger
from fraud_ring.utils.results import _get_ram_gb, save_result

logger = get_logger(__name__)


def _get_cpu_brand() -> str:
    """Return a human-readable CPU model string when available."""
    if sys.platform == "win32":
        import winreg

        try:
            key_path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as key:
                brand, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if isinstance(brand, str) and brand.strip():
                    return brand.strip()
        except OSError:
            pass
    return platform.processor() or platform.machine() or "unknown"


def _dataframe_to_float32_matrix(frame: pd.DataFrame, feature_columns: list[str]) -> np.ndarray:
    """Convert a pandas feature frame to a contiguous float32 matrix matching LightGBM codes."""
    n_rows = len(frame)
    n_cols = len(feature_columns)
    matrix = np.empty((n_rows, n_cols), dtype=np.float32)
    for col_idx, col in enumerate(feature_columns):
        series = frame[col]
        if isinstance(series.dtype, pd.CategoricalDtype):
            codes = series.cat.codes.to_numpy(dtype=np.float32, copy=True)
            codes[codes < 0] = np.nan
            matrix[:, col_idx] = codes
        else:
            matrix[:, col_idx] = series.to_numpy(dtype=np.float32, na_value=np.nan)
    return np.ascontiguousarray(matrix, dtype=np.float32)


def _percentiles_ms(times_ns: np.ndarray) -> dict[str, float]:
    times_ms = times_ns.astype(np.float64) / 1_000_000.0
    return {
        "mean_ms": round(float(np.mean(times_ms)), 4),
        "min_ms": round(float(np.min(times_ms)), 4),
        "p50_ms": round(float(np.percentile(times_ms, 50)), 4),
        "p95_ms": round(float(np.percentile(times_ms, 95)), 4),
        "p99_ms": round(float(np.percentile(times_ms, 99)), 4),
        "max_ms": round(float(np.max(times_ms)), 4),
    }


def benchmark(
    n_warmup: int = 500,
    n_calls: int = 20_000,
    config_path: str = "configs/default.yaml",
) -> dict[str, Any]:
    """Run warm-up and single-threaded single-row latency benchmark on test rows."""
    cfg = load_config(config_path)
    logger.setLevel(cfg.logging.level.upper())

    processed_dir = cfg.paths.processed_data
    models_dir = cfg.paths.models
    results_dir = cfg.paths.results

    model_path = models_dir / "lgbm.txt"
    calibrator_path = models_dir / "calibrator.joblib"
    thresholds_path = results_dir / "tier_thresholds.json"
    test_path = processed_dir / "features_test.parquet"
    manifest_path = processed_dir / "feature_manifest.json"

    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    feature_columns: list[str] = list(manifest["feature_columns"])

    scorer = Tier1Scorer.load(
        model_path=model_path,
        feature_columns=feature_columns,
        calibrator_path=calibrator_path,
        thresholds_path=thresholds_path,
    )
    assert scorer.booster_ is not None
    assert scorer.tau_gate_ is not None

    logger.info("Loading test parquet %s ...", test_path)
    X_test = pd.read_parquet(test_path, columns=feature_columns)
    X_mat = _dataframe_to_float32_matrix(X_test, feature_columns)

    # Sanity parity check on first 200 rows before timing (no pandas inside timed loop)
    check_n = min(200, len(X_test))
    batch_raw = scorer.predict_proba(X_test.iloc[:check_n])
    assert scorer.calibrator_ is not None
    batch_cal = scorer.calibrator_.transform(batch_raw)
    single_cal = np.array(
        [scorer.score_row(X_mat[i : i + 1], calibrated=True, num_threads=1) for i in range(check_n)]
    )
    max_abs_diff = float(np.max(np.abs(single_cal - batch_cal)))
    logger.info("Single-row float32 vs pandas batch max_abs_diff=%.2e", max_abs_diff)

    n_rows = X_mat.shape[0]
    row_indices = np.arange(n_calls, dtype=np.int64) % n_rows
    rows_2d = [X_mat[i : i + 1] for i in range(n_rows)]

    # Warm-up (avoid measuring cold start)
    logger.info("Warming up (%d score-only + %d score+SHAP calls) ...", n_warmup, n_warmup)
    for idx in range(n_warmup):
        r = rows_2d[idx % n_rows]
        scorer.score_row(r, calibrated=True, num_threads=1)
        scorer.explain_row(r, top_k=5, num_threads=1)

    # (a) Score-only timing (single thread, calibrated, float32 numpy)
    logger.info("Timing %d single-row score-only calls (num_threads=1) ...", n_calls)
    score_times_ns = np.empty(n_calls, dtype=np.int64)
    for k in range(n_calls):
        r = rows_2d[row_indices[k]]
        t0 = time.perf_counter_ns()
        scorer.score_row(r, calibrated=True, num_threads=1)
        score_times_ns[k] = time.perf_counter_ns() - t0

    # (b) Score + SHAP timing (single thread, calibrated + top-5 TreeSHAP)
    logger.info("Timing %d single-row score+SHAP calls (num_threads=1) ...", n_calls)
    shap_times_ns = np.empty(n_calls, dtype=np.int64)
    for k in range(n_calls):
        r = rows_2d[row_indices[k]]
        t0 = time.perf_counter_ns()
        scorer.score_row(r, calibrated=True, num_threads=1)
        scorer.explain_row(r, top_k=5, num_threads=1)
        shap_times_ns[k] = time.perf_counter_ns() - t0

    score_stats = _percentiles_ms(score_times_ns)
    shap_stats = _percentiles_ms(shap_times_ns)

    # Find a flagged test transaction (score > tau_gate) to display readable top-5 reasons
    sample_flagged: dict[str, Any] | None = None
    for i in range(n_rows):
        sc, reasons = scorer.score_and_explain_row(rows_2d[i], top_k=5, num_threads=1)
        if reasons is not None:
            sample_flagged = {
                "test_row_index": int(i),
                "calibrated_score": round(sc, 6),
                "tau_gate": round(scorer.tau_gate_, 6),
                "top_5_reasons": reasons,
            }
            break

    environment = {
        "cpu_model": _get_cpu_brand(),
        "ram_gb": _get_ram_gb(),
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "python_version": platform.python_version(),
        "lightgbm_version": lgb.__version__,
        "numpy_version": np.__version__,
        "num_threads": 1,
        "num_trees": int(scorer.best_iteration_),
        "num_features": len(feature_columns),
    }

    metrics: dict[str, Any] = {
        "n_warmup": n_warmup,
        "n_calls": n_calls,
        "target_score_only_p95_ms": 10.0,
        "meets_p95_target": bool(score_stats["p95_ms"] < 10.0),
        "single_row_vs_batch_max_abs_diff": max_abs_diff,
        "score_only": score_stats,
        "score_and_shap": shap_stats,
        "environment": environment,
        "sample_flagged_explanation": sample_flagged,
    }

    out_path = save_result(
        name="tier1_latency",
        stage=4,
        metrics=metrics,
        config=cfg.model_dump(mode="json"),
        seed=cfg.seed,
        results_dir=results_dir,
    )
    logger.info("Saved latency benchmark to %s", out_path)
    logger.info(
        "Score-only: P50=%.4f ms, P95=%.4f ms, P99=%.4f ms (target P95 < 10 ms: %s)",
        score_stats["p50_ms"],
        score_stats["p95_ms"],
        score_stats["p99_ms"],
        metrics["meets_p95_target"],
    )
    logger.info(
        "Score+SHAP: P50=%.4f ms, P95=%.4f ms, P99=%.4f ms",
        shap_stats["p50_ms"],
        shap_stats["p95_ms"],
        shap_stats["p99_ms"],
    )
    if sample_flagged is not None:
        logger.info(
            "Sample flagged test row #%d (score=%.4f > tau_gate=%.4f):",
            sample_flagged["test_row_index"],
            sample_flagged["calibrated_score"],
            sample_flagged["tau_gate"],
        )
        for rank, reason in enumerate(sample_flagged["top_5_reasons"], start=1):
            logger.info(
                "  %d. %s (%s=%s): shap=%+.4f [%s]",
                rank,
                reason["plain_name"],
                reason["feature"],
                reason["feature_value"],
                reason["shap_value"],
                reason["direction"],
            )
    return metrics


if __name__ == "__main__":
    benchmark()
