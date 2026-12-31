"""Tier 1 LightGBM fraud scorer with training, calibration, TreeSHAP, and fast row scoring."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

from fraud_ring.models.calibration import IsotonicCalibrator

DEFAULT_FEATURE_NAMES_PATH = Path("configs/feature_names.yaml")

_DEFAULT_PREFIX_TEMPLATES: dict[str, str] = {
    "C": "Vesta engineered feature {feature}",
    "V": "Vesta engineered feature {feature}",
    "D": "Vesta engineered time-delta feature {feature}",
    "M": "Vesta match flag {feature}",
    "id_": "Identity signal {feature}",
}

_ANON_PREFIX_RE = re.compile(r"^(id_|[CVDM])\d+$")


def load_feature_names(
    path: Path | str = DEFAULT_FEATURE_NAMES_PATH,
) -> tuple[dict[str, str], dict[str, str]]:
    """Load exact feature descriptions and anonymous prefix templates from YAML."""
    yaml_path = Path(path)
    if not yaml_path.exists():
        return {}, dict(_DEFAULT_PREFIX_TEMPLATES)

    with yaml_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}

    exact = {str(k): str(v) for k, v in (raw.get("features") or {}).items()}
    templates = dict(_DEFAULT_PREFIX_TEMPLATES)
    for k, v in (raw.get("prefix_templates") or {}).items():
        templates[str(k)] = str(v)
    return exact, templates


def resolve_plain_name(
    feature: str,
    feature_names: Mapping[str, str] | None = None,
    prefix_templates: Mapping[str, str] | None = None,
) -> str:
    """Return a plain-English label for a model feature name."""
    if feature_names and feature in feature_names:
        return feature_names[feature]

    templates = prefix_templates or _DEFAULT_PREFIX_TEMPLATES
    match = _ANON_PREFIX_RE.match(feature)
    if match:
        prefix = match.group(1)
        template = templates.get(prefix)
        if template:
            return template.format(feature=feature)

    return feature


class Tier1Scorer:
    """LightGBM binary classifier wrapper for fast Tier 1 scoring and TreeSHAP explanations."""

    def __init__(
        self,
        seed: int = 42,
        params: dict[str, Any] | None = None,
        calibrator: IsotonicCalibrator | None = None,
        tau_gate: float | None = None,
        feature_names: Mapping[str, str] | None = None,
        prefix_templates: Mapping[str, str] | None = None,
    ) -> None:
        self.seed = seed
        self.base_params: dict[str, Any] = {
            "objective": "binary",
            "metric": ["auc", "binary_logloss"],
            "boosting_type": "gbdt",
            "learning_rate": 0.05,
            "num_leaves": 64,
            "min_child_samples": 50,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "n_jobs": -1,
            "seed": seed,
            "feature_fraction_seed": seed,
            "bagging_seed": seed,
            "verbose": -1,
        }
        if params:
            self.base_params.update(params)

        self.booster_: lgb.Booster | None = None
        self.feature_columns_: list[str] = []
        self.categorical_columns_: list[str] = []
        self.scale_pos_weight_: float = 1.0
        self.best_iteration_: int = 0
        self.evals_result_: dict[str, Any] = {}
        self.used_params_: dict[str, Any] = {}

        self.calibrator_: IsotonicCalibrator | None = None
        self._iso_x: np.ndarray | None = None
        self._iso_y: np.ndarray | None = None
        self.tau_gate_: float | None = tau_gate
        self.feature_names_: dict[str, str] = dict(feature_names) if feature_names else {}
        self.prefix_templates_: dict[str, str] = (
            dict(prefix_templates) if prefix_templates else dict(_DEFAULT_PREFIX_TEMPLATES)
        )
        if calibrator is not None:
            self.set_calibrator(calibrator)

    def set_calibrator(self, calibrator: IsotonicCalibrator) -> None:
        """Attach a fitted calibrator and cache its knot arrays for fast single-row lookup."""
        if not calibrator.is_fitted_:
            raise ValueError("Calibrator must be fitted before attaching to Tier1Scorer.")
        self.calibrator_ = calibrator
        iso_model = calibrator._model
        self._iso_x = np.asarray(iso_model.X_thresholds_, dtype=np.float64)
        self._iso_y = np.asarray(iso_model.y_thresholds_, dtype=np.float64)

    def _to_row_array(self, features: np.ndarray | pd.Series | Mapping[str, Any]) -> np.ndarray:
        """Convert a single row into a contiguous float32 numpy array of shape (1, n_features)."""
        n_features = len(self.feature_columns_)
        if isinstance(features, np.ndarray):
            arr = features
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            elif arr.ndim != 2 or arr.shape[0] != 1:
                raise ValueError(
                    f"Expected 1-D row or (1, {n_features}) array, got shape {arr.shape}."
                )
            if n_features > 0 and arr.shape[1] != n_features:
                raise ValueError(
                    f"Expected {n_features} features, got {arr.shape[1]}."
                )
            if arr.dtype != np.float32 or not arr.flags.c_contiguous:
                arr = np.ascontiguousarray(arr, dtype=np.float32)
            return arr

        if isinstance(features, pd.Series):
            values = [features.get(col, np.nan) for col in self.feature_columns_]
            return np.asarray([values], dtype=np.float32)

        if isinstance(features, Mapping):
            values = [features.get(col, np.nan) for col in self.feature_columns_]
            return np.asarray([values], dtype=np.float32)

        raise TypeError(
            f"Unsupported row type {type(features).__name__}; expected ndarray, Series, or Mapping."
        )

    def _calibrate_scalar(self, raw_prob: float) -> float:
        """Fast scalar isotonic calibration using cached knots (exact parity with sklearn)."""
        if self._iso_x is None or self._iso_y is None:
            return raw_prob
        calibrated = float(np.interp(raw_prob, self._iso_x, self._iso_y))
        if calibrated < 0.0:
            return 0.0
        if calibrated > 1.0:
            return 1.0
        return calibrated

    def score_row(
        self,
        features: np.ndarray | pd.Series | Mapping[str, Any],
        *,
        calibrated: bool = True,
        num_threads: int = 1,
    ) -> float:
        """Score a single transaction row and return its (optionally calibrated) fraud probability.

        Pass a 1-D or ``(1, n_features)`` ``np.float32`` numpy array for minimum latency
        (no pandas overhead inside the timed path).
        """
        if self.booster_ is None:
            raise RuntimeError("Tier1Scorer must be fitted or loaded before calling score_row.")
        row_2d = self._to_row_array(features)
        num_iter = self.best_iteration_ if self.best_iteration_ > 0 else None
        raw_prob = float(
            self.booster_.predict(row_2d, num_iteration=num_iter, num_threads=num_threads)[0]
        )
        if calibrated:
            return self._calibrate_scalar(raw_prob)
        return raw_prob

    def explain_row(
        self,
        features: np.ndarray | pd.Series | Mapping[str, Any],
        top_k: int = 5,
        *,
        num_threads: int = 1,
    ) -> list[dict[str, Any]]:
        """Return top-k TreeSHAP feature contributions for a single transaction row.

        Uses LightGBM native ``predict(pred_contrib=True)`` on a single row.
        Each item contains ``feature``, ``shap_value``, ``feature_value``,
        ``direction``, and ``plain_name``.
        """
        if self.booster_ is None:
            raise RuntimeError("Tier1Scorer must be fitted or loaded before calling explain_row.")
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}.")

        row_2d = self._to_row_array(features)
        num_iter = self.best_iteration_ if self.best_iteration_ > 0 else None
        contrib_row = self.booster_.predict(
            row_2d,
            pred_contrib=True,
            num_iteration=num_iter,
            num_threads=num_threads,
        )[0]
        shap_values = contrib_row[:-1]
        k = min(top_k, len(shap_values))
        abs_vals = np.abs(shap_values)
        top_indices = np.argpartition(-abs_vals, k - 1)[:k]
        top_indices = top_indices[np.argsort(-abs_vals[top_indices])]

        row_vals = row_2d[0]
        reasons: list[dict[str, Any]] = []
        for idx_np in top_indices:
            idx = int(idx_np)
            feat = self.feature_columns_[idx]
            shap_val = float(shap_values[idx])
            raw_fval = float(row_vals[idx])
            reasons.append(
                {
                    "feature": feat,
                    "shap_value": shap_val,
                    "feature_value": None if np.isnan(raw_fval) else raw_fval,
                    "direction": "increases_risk" if shap_val >= 0.0 else "decreases_risk",
                    "plain_name": resolve_plain_name(
                        feat, self.feature_names_, self.prefix_templates_
                    ),
                }
            )
        return reasons

    def score_and_explain_row(
        self,
        features: np.ndarray | pd.Series | Mapping[str, Any],
        tau_gate: float | None = None,
        top_k: int = 5,
        *,
        num_threads: int = 1,
    ) -> tuple[float, list[dict[str, Any]] | None]:
        """Score a row and compute TreeSHAP explanations ONLY if ``score > tau_gate``."""
        gate = self.tau_gate_ if tau_gate is None else tau_gate
        if gate is None:
            raise ValueError("tau_gate must be provided or configured on Tier1Scorer.")

        row_2d = self._to_row_array(features)
        score = self.score_row(row_2d, calibrated=True, num_threads=num_threads)
        if score > gate:
            return score, self.explain_row(row_2d, top_k=top_k, num_threads=num_threads)
        return score, None

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame,
        y_val: np.ndarray,
        num_boost_round: int = 1_000,
        early_stopping_rounds: int = 50,
    ) -> Tier1Scorer:
        """Train LightGBM on train split with early stopping on validation split only."""
        y_tr = np.asarray(y_train, dtype=np.int32)
        y_va = np.asarray(y_val, dtype=np.int32)

        n_pos = int((y_tr == 1).sum())
        n_neg = int((y_tr == 0).sum())
        if n_pos == 0 or n_neg == 0:
            raise ValueError("Training labels must contain both positive and negative examples.")

        self.scale_pos_weight_ = float(n_neg / n_pos)
        self.feature_columns_ = list(X_train.columns)
        self.categorical_columns_ = [
            col
            for col in self.feature_columns_
            if isinstance(X_train[col].dtype, pd.CategoricalDtype)
        ]

        train_params = dict(self.base_params)
        train_params["scale_pos_weight"] = self.scale_pos_weight_
        self.used_params_ = train_params

        dtrain = lgb.Dataset(
            X_train[self.feature_columns_],
            label=y_tr,
            categorical_feature=self.categorical_columns_ or "auto",
            free_raw_data=False,
        )
        dval = lgb.Dataset(
            X_val[self.feature_columns_],
            label=y_va,
            categorical_feature=self.categorical_columns_ or "auto",
            reference=dtrain,
            free_raw_data=False,
        )

        evals_result: dict[str, Any] = {}
        callbacks: list[Any] = [
            lgb.early_stopping(
                stopping_rounds=early_stopping_rounds,
                first_metric_only=True,
                verbose=False,
            ),
            lgb.record_evaluation(evals_result),
        ]

        self.booster_ = lgb.train(
            params=train_params,
            train_set=dtrain,
            num_boost_round=num_boost_round,
            valid_sets=[dtrain, dval],
            valid_names=["train", "val"],
            callbacks=callbacks,
        )
        self.best_iteration_ = int(self.booster_.best_iteration or num_boost_round)
        self.evals_result_ = evals_result
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return predicted fraud probabilities using the best early-stopped iteration."""
        if self.booster_ is None:
            raise RuntimeError("Tier1Scorer must be fitted or loaded before calling predict_proba.")
        preds = self.booster_.predict(
            X[self.feature_columns_],
            num_iteration=self.best_iteration_ if self.best_iteration_ > 0 else None,
        )
        return np.asarray(preds, dtype=np.float64)

    def feature_importance(self, importance_type: str = "gain") -> pd.DataFrame:
        """Return a descending DataFrame of feature importances."""
        if self.booster_ is None:
            raise RuntimeError("Tier1Scorer must be fitted or loaded before reading importances.")
        scores = self.booster_.feature_importance(importance_type=importance_type)
        frame = pd.DataFrame(
            {
                "feature": self.feature_columns_,
                "importance": scores.astype(np.float64),
            }
        )
        return frame.sort_values("importance", ascending=False).reset_index(drop=True)

    def save(
        self,
        model_path: Path | str,
        params_path: Path | str | None = None,
    ) -> Path:
        """Save LightGBM booster text file and optional JSON training parameters."""
        if self.booster_ is None:
            raise RuntimeError("Tier1Scorer has no trained model to save.")
        target = Path(model_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        self.booster_.save_model(str(target), num_iteration=self.best_iteration_ or None)

        if params_path is not None:
            p_target = Path(params_path)
            p_target.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "seed": self.seed,
                "scale_pos_weight": round(self.scale_pos_weight_, 6),
                "best_iteration": self.best_iteration_,
                "num_features": len(self.feature_columns_),
                "num_categorical_features": len(self.categorical_columns_),
                "params": self.used_params_,
            }
            with p_target.open("w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2)
                handle.write("\n")

        return target

    @classmethod
    def load(
        cls,
        model_path: Path | str,
        feature_columns: list[str] | None = None,
        calibrator_path: Path | str | None = None,
        thresholds_path: Path | str | None = None,
        feature_names_path: Path | str | None = None,
        tau_gate: float | None = None,
    ) -> Tier1Scorer:
        """Load a saved LightGBM text model and optional calibrator, threshold, and name map."""
        booster = lgb.Booster(model_file=str(Path(model_path)))
        instance = cls(tau_gate=tau_gate)
        instance.booster_ = booster
        instance.feature_columns_ = (
            list(feature_columns) if feature_columns is not None else list(booster.feature_name())
        )
        instance.best_iteration_ = int(booster.current_iteration())

        if calibrator_path is not None:
            calibrator = IsotonicCalibrator.load(calibrator_path)
            instance.set_calibrator(calibrator)

        if thresholds_path is not None and instance.tau_gate_ is None:
            t_path = Path(thresholds_path)
            if t_path.exists():
                with t_path.open("r", encoding="utf-8") as handle:
                    payload = json.load(handle)
                metrics = payload.get("metrics", payload)
                if "tau_gate" in metrics:
                    instance.tau_gate_ = float(metrics["tau_gate"])

        names_target = (
            Path(feature_names_path)
            if feature_names_path is not None
            else DEFAULT_FEATURE_NAMES_PATH
        )
        exact, templates = load_feature_names(names_target)
        instance.feature_names_ = exact
        instance.prefix_templates_ = templates

        return instance
