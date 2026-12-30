"""Tier 1 LightGBM fraud scorer with train-computed class weighting and early stopping."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd


class Tier1Scorer:
    """LightGBM binary classifier wrapper for fast Tier 1 transaction scoring."""

    def __init__(
        self,
        seed: int = 42,
        params: dict[str, Any] | None = None,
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
    ) -> Tier1Scorer:
        """Load a saved LightGBM text model from disk."""
        booster = lgb.Booster(model_file=str(Path(model_path)))
        instance = cls()
        instance.booster_ = booster
        instance.feature_columns_ = (
            list(feature_columns) if feature_columns is not None else list(booster.feature_name())
        )
        instance.best_iteration_ = int(booster.current_iteration())
        return instance
