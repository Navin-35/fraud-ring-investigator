"""Probability calibration and validation-only threshold selection."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.isotonic import IsotonicRegression

from fraud_ring.evaluation.metrics import find_threshold_at_fpr


class IsotonicCalibrator:
    """Isotonic regression calibrator fitted strictly on validation predictions."""

    def __init__(self) -> None:
        self._model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        self.is_fitted_: bool = False

    def fit(self, p_val: np.ndarray, y_val: np.ndarray) -> IsotonicCalibrator:
        """Fit monotonic probability mapping using validation predictions and labels."""
        p = np.asarray(p_val, dtype=np.float64)
        y = np.asarray(y_val, dtype=np.float64)
        if len(p) != len(y) or len(p) == 0:
            raise ValueError("p_val and y_val must be non-empty 1-D arrays of equal length.")
        self._model.fit(p, y)
        self.is_fitted_ = True
        return self

    def transform(self, p_scores: np.ndarray) -> np.ndarray:
        """Map raw scores to calibrated probabilities in [0, 1]."""
        if not self.is_fitted_:
            raise RuntimeError("IsotonicCalibrator must be fitted before calling transform().")
        p = np.asarray(p_scores, dtype=np.float64)
        calibrated = np.asarray(self._model.predict(p), dtype=np.float64)
        return np.clip(calibrated, 0.0, 1.0)

    def save(self, path: Path | str) -> Path:
        """Persist calibrator to disk with joblib."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, target)
        return target

    @classmethod
    def load(cls, path: Path | str) -> IsotonicCalibrator:
        """Load a saved IsotonicCalibrator from disk."""
        loaded = joblib.load(Path(path))
        if not isinstance(loaded, cls):
            raise TypeError(f"Expected IsotonicCalibrator, got {type(loaded).__name__}")
        return loaded


def threshold_at_fpr(y_val: np.ndarray, p_val: np.ndarray, fpr: float = 0.01) -> float:
    """Choose the frozen decision threshold on validation data so ``FPR <= fpr``."""
    return find_threshold_at_fpr(y_val, p_val, fpr=fpr)


def threshold_at_traffic_fraction(p_val: np.ndarray, fraction: float = 0.05) -> float:
    """Choose a routing threshold on validation data so ~``fraction`` passes ``score >= tau``."""
    if not (0.0 < fraction <= 1.0):
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    p = np.asarray(p_val, dtype=np.float64)
    if len(p) == 0:
        raise ValueError("p_val must not be empty.")
    return float(np.quantile(p, 1.0 - fraction))
