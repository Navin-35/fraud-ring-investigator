"""Classification, operating-point, and bootstrap confidence-interval metrics."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def _validate_binary_inputs(
    y_true: np.ndarray,
    y_score: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert inputs to 1-D arrays and validate matching lengths and binary labels."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_score, dtype=np.float64)
    if y.ndim != 1 or p.ndim != 1 or len(y) != len(p):
        raise ValueError("y_true and y_score must be 1-D arrays of equal length.")
    if len(y) == 0:
        raise ValueError("y_true and y_score must not be empty.")
    unique_labels = set(np.unique(y).tolist())
    if not unique_labels.issubset({0, 1}):
        raise ValueError(f"y_true must contain only binary labels 0/1, got {sorted(unique_labels)}")
    return y, p


def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute ROC-AUC score."""
    y, p = _validate_binary_inputs(y_true, y_score)
    if len(np.unique(y)) < 2:
        raise ValueError("ROC-AUC requires both positive and negative labels.")
    return float(roc_auc_score(y, p))


def pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute PR-AUC (average precision score)."""
    y, p = _validate_binary_inputs(y_true, y_score)
    if int(y.sum()) == 0:
        return 0.0
    return float(average_precision_score(y, p))


def find_threshold_at_fpr(y_true: np.ndarray, y_score: np.ndarray, fpr: float = 0.01) -> float:
    """Return the lowest score threshold ``t`` where ``FPR(score >= t) <= fpr``."""
    if not (0.0 <= fpr <= 1.0):
        raise ValueError(f"fpr must be in [0, 1], got {fpr}")
    y, p = _validate_binary_inputs(y_true, y_score)

    n_neg = int((y == 0).sum())
    if n_neg == 0:
        return float(p.min())
    max_fp = int(math.floor(fpr * n_neg))

    order = np.argsort(-p, kind="mergesort")
    sorted_p = p[order]
    sorted_y = y[order]
    cum_fp = np.cumsum(sorted_y == 0)

    # Find group end indices for each unique score (descending) so ties are treated atomically.
    is_group_end = np.empty(len(sorted_p), dtype=bool)
    is_group_end[:-1] = sorted_p[:-1] != sorted_p[1:]
    is_group_end[-1] = True

    group_scores = sorted_p[is_group_end]
    group_fp = cum_fp[is_group_end]

    valid = np.flatnonzero(group_fp <= max_fp)
    if len(valid) == 0:
        return float(group_scores[0] + 1e-6)
    return float(group_scores[valid[-1]])


def recall_at_fpr(y_true: np.ndarray, y_score: np.ndarray, fpr: float = 0.01) -> float:
    """Compute recall achieved at the threshold satisfying ``FPR <= fpr``."""
    y, p = _validate_binary_inputs(y_true, y_score)
    n_pos = int((y == 1).sum())
    if n_pos == 0:
        return 0.0
    threshold = find_threshold_at_fpr(y, p, fpr=fpr)
    tp = int(((p >= threshold) & (y == 1)).sum())
    return float(tp / n_pos)


def precision_at_threshold(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> float:
    """Compute precision for predictions ``score >= threshold``."""
    y, p = _validate_binary_inputs(y_true, y_score)
    preds = p >= threshold
    predicted_pos = int(preds.sum())
    if predicted_pos == 0:
        return 0.0
    tp = int((preds & (y == 1)).sum())
    return float(tp / predicted_pos)


def alert_rate(y_score: np.ndarray, threshold: float) -> float:
    """Return fraction of scores flagged with ``score >= threshold``."""
    p = np.asarray(y_score, dtype=np.float64)
    if len(p) == 0:
        return 0.0
    return float((p >= threshold).mean())


def confusion_matrix_dict(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
) -> dict[str, int | float]:
    """Return confusion-matrix counts and derived operating-point rates."""
    y, p = _validate_binary_inputs(y_true, y_score)
    preds = p >= threshold

    tp = int((preds & (y == 1)).sum())
    fp = int((preds & (y == 0)).sum())
    tn = int((~preds & (y == 0)).sum())
    fn = int((~preds & (y == 1)).sum())

    n_neg = fp + tn
    n_pos = tp + fn
    flagged = tp + fp

    actual_fpr = float(fp / n_neg) if n_neg > 0 else 0.0
    recall = float(tp / n_pos) if n_pos > 0 else 0.0
    precision = float(tp / flagged) if flagged > 0 else 0.0
    flagged_rate = float(flagged / len(y))

    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "fpr": round(actual_fpr, 6),
        "recall": round(recall, 6),
        "tpr": round(recall, 6),
        "precision": round(precision, 6),
        "alert_rate": round(flagged_rate, 6),
    }


def bootstrap_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_resamples: int = 1_000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Compute a percentile bootstrap confidence interval for a binary metric."""
    y, p = _validate_binary_inputs(y_true, y_score)
    point_estimate = float(metric_fn(y, p))
    n = len(y)
    rng = np.random.default_rng(seed)

    samples: list[float] = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        y_b = y[idx]
        if len(np.unique(y_b)) < 2:
            continue
        samples.append(float(metric_fn(y_b, p[idx])))

    if not samples:
        return {
            "estimate": round(point_estimate, 6),
            "ci_low": round(point_estimate, 6),
            "ci_high": round(point_estimate, 6),
        }

    alpha = (1.0 - ci) / 2.0
    low, high = np.quantile(samples, [alpha, 1.0 - alpha])
    return {
        "estimate": round(point_estimate, 6),
        "ci_low": round(float(low), 6),
        "ci_high": round(float(high), 6),
    }


def evaluate_predictions(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
    target_fpr: float = 0.01,
    compute_ci: bool = False,
    n_resamples: int = 1_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate predictions with ranking metrics, operating point, and optional CIs."""
    y, p = _validate_binary_inputs(y_true, y_score)
    cm = confusion_matrix_dict(y, p, threshold=threshold)
    result: dict[str, Any] = {
        "roc_auc": round(roc_auc(y, p), 6),
        "pr_auc": round(pr_auc(y, p), 6),
        "recall_at_fpr_target": round(recall_at_fpr(y, p, fpr=target_fpr), 6),
        "threshold": round(float(threshold), 6),
        "confusion_matrix": cm,
        "precision_at_threshold": cm["precision"],
        "alert_rate": cm["alert_rate"],
        "actual_fpr": cm["fpr"],
        "actual_recall": cm["recall"],
    }

    if compute_ci:
        result["roc_auc_ci95"] = bootstrap_ci(
            y,
            p,
            roc_auc,
            n_resamples=n_resamples,
            seed=seed,
        )
        result["recall_at_fpr1_ci95"] = bootstrap_ci(
            y,
            p,
            lambda yt, ps: recall_at_fpr(yt, ps, fpr=target_fpr),
            n_resamples=n_resamples,
            seed=seed + 1,
        )

    return result
