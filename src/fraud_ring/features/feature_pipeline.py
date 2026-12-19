"""Causal feature engineering pipeline for IEEE-CIS fraud detection."""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

EXCLUDED_COLUMNS: tuple[str, ...] = (
    "TransactionID",
    "isFraud",
    "TransactionDT",
    "event_idx",
    "is_synthetic",
    "ring_id",
)

WINDOWS_SECONDS: tuple[tuple[str, int], ...] = (
    ("1h", 3_600),
    ("24h", 86_400),
    ("7d", 604_800),
)

_CATEGORICAL_COLUMNS: tuple[str, ...] = (
    "ProductCD",
    "card4",
    "card6",
    "P_emaildomain",
    "R_emaildomain",
    "DeviceType",
    "DeviceInfo",
    "M1",
    "M2",
    "M3",
    "M4",
    "M5",
    "M6",
    "M7",
    "M8",
    "M9",
    "id_12",
    "id_15",
    "id_16",
    "id_23",
    "id_27",
    "id_28",
    "id_29",
    "id_30",
    "id_31",
    "id_33",
    "id_34",
    "id_35",
    "id_36",
    "id_37",
    "id_38",
)

_FREQ_BASE_COLUMNS: tuple[str, ...] = (
    "card1",
    "addr1",
    "P_emaildomain",
    "R_emaildomain",
    "DeviceInfo",
)

_KEY_COLUMNS: tuple[str, ...] = ("card_key", "device_key", "email_key", "addr_key")

CARD_VELOCITY_COLUMNS: tuple[str, ...] = (
    "card_tx_count_1h",
    "card_amt_sum_1h",
    "card_amt_mean_1h",
    "card_amt_std_1h",
    "card_tx_count_24h",
    "card_amt_sum_24h",
    "card_amt_mean_24h",
    "card_amt_std_24h",
    "card_tx_count_7d",
    "card_amt_sum_7d",
    "card_amt_mean_7d",
    "card_amt_std_7d",
    "card_secs_since_prev_tx",
    "card_distinct_devices_24h",
    "card_distinct_devices_7d",
    "card_amt_zscore",
)

DEVICE_VELOCITY_COLUMNS: tuple[str, ...] = (
    "device_tx_count_1h",
    "device_amt_sum_1h",
    "device_amt_mean_1h",
    "device_amt_std_1h",
    "device_tx_count_24h",
    "device_amt_sum_24h",
    "device_amt_mean_24h",
    "device_amt_std_24h",
    "device_tx_count_7d",
    "device_amt_sum_7d",
    "device_amt_mean_7d",
    "device_amt_std_7d",
    "device_distinct_cards_24h",
    "device_distinct_cards_7d",
)

VELOCITY_COLUMNS: tuple[str, ...] = CARD_VELOCITY_COLUMNS + DEVICE_VELOCITY_COLUMNS

_MISSING_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("missing_count_C", re.compile(r"^C\d+$")),
    ("missing_count_D", re.compile(r"^D\d+$")),
    ("missing_count_V", re.compile(r"^V\d+$")),
    ("missing_count_id", re.compile(r"^id_\d+$")),
)


def _series_to_token(series: pd.Series) -> pd.Series:
    """Convert a column to normalized string tokens with missing values marked '__NA__'."""
    return series.astype("string").fillna("__NA__")


def build_entity_key_strings(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Construct deterministic composite entity key strings for each row."""
    n_rows = len(df)
    na_series = pd.Series(["__NA__"] * n_rows, index=df.index, dtype="string")

    def _col(name: str) -> pd.Series:
        return _series_to_token(df[name]) if name in df.columns else na_series

    card_key_str = _col("card1") + "|" + _col("addr1") + "|" + _col("P_emaildomain")
    email_key_str = _col("P_emaildomain") + "|" + _col("R_emaildomain")

    if "addr1" in df.columns:
        addr_raw = df["addr1"].astype("string")
        addr_key_str = addr_raw.where(addr_raw.notna(), pd.NA)
    else:
        addr_key_str = pd.Series([pd.NA] * n_rows, index=df.index, dtype="string")

    raw_device = (
        _col("DeviceType") + "|" + _col("DeviceInfo") + "|" + _col("id_30") + "|" + _col("id_31")
    )
    if "has_identity" in df.columns:
        has_id_mask = df["has_identity"].fillna(0).astype(int) == 1
    else:
        device_cols = [c for c in ("DeviceType", "DeviceInfo", "id_30", "id_31") if c in df.columns]
        has_id_mask = (
            df[device_cols].notna().any(axis=1) if device_cols else pd.Series(False, index=df.index)
        )
    device_key_str = raw_device.where(has_id_mask, pd.NA)

    return {
        "card_key": card_key_str,
        "device_key": device_key_str,
        "email_key": email_key_str,
        "addr_key": addr_key_str,
    }


def _compute_entity_velocity_arrays(
    entity_codes: np.ndarray,
    partner_codes: np.ndarray,
    dts: np.ndarray,
    amts: np.ndarray,
    tx_ids: np.ndarray,
    prefix: str,
    include_card_extras: bool,
) -> dict[str, np.ndarray]:
    """Compute strictly backward-looking window aggregates for one entity type."""
    n_rows = len(dts)
    out: dict[str, np.ndarray] = {}
    for w_name, _ in WINDOWS_SECONDS:
        out[f"{prefix}_tx_count_{w_name}"] = np.zeros(n_rows, dtype=np.float32)
        out[f"{prefix}_amt_sum_{w_name}"] = np.zeros(n_rows, dtype=np.float32)
        out[f"{prefix}_amt_mean_{w_name}"] = np.zeros(n_rows, dtype=np.float32)
        out[f"{prefix}_amt_std_{w_name}"] = np.zeros(n_rows, dtype=np.float32)

    partner_suffix = "devices" if prefix == "card" else "cards"
    out[f"{prefix}_distinct_{partner_suffix}_24h"] = np.zeros(n_rows, dtype=np.float32)
    out[f"{prefix}_distinct_{partner_suffix}_7d"] = np.zeros(n_rows, dtype=np.float32)

    if include_card_extras:
        out["card_secs_since_prev_tx"] = np.full(n_rows, -1.0, dtype=np.float32)
        out["card_amt_zscore"] = np.zeros(n_rows, dtype=np.float32)

    valid_idx = np.flatnonzero(entity_codes >= 0)
    if len(valid_idx) == 0:
        return out

    order = valid_idx[np.lexsort((tx_ids[valid_idx], dts[valid_idx], entity_codes[valid_idx]))]
    s_codes = entity_codes[order].tolist()
    s_partners = partner_codes[order].tolist()
    s_dts = dts[order].tolist()
    s_amts = amts[order].tolist()
    s_orig = order.tolist()

    out_cnt_1h = out[f"{prefix}_tx_count_1h"]
    out_sum_1h = out[f"{prefix}_amt_sum_1h"]
    out_mean_1h = out[f"{prefix}_amt_mean_1h"]
    out_std_1h = out[f"{prefix}_amt_std_1h"]

    out_cnt_24h = out[f"{prefix}_tx_count_24h"]
    out_sum_24h = out[f"{prefix}_amt_sum_24h"]
    out_mean_24h = out[f"{prefix}_amt_mean_24h"]
    out_std_24h = out[f"{prefix}_amt_std_24h"]

    out_cnt_7d = out[f"{prefix}_tx_count_7d"]
    out_sum_7d = out[f"{prefix}_amt_sum_7d"]
    out_mean_7d = out[f"{prefix}_amt_mean_7d"]
    out_std_7d = out[f"{prefix}_amt_std_7d"]

    out_dist_24h = out[f"{prefix}_distinct_{partner_suffix}_24h"]
    out_dist_7d = out[f"{prefix}_distinct_{partner_suffix}_7d"]

    out_secs = out.get("card_secs_since_prev_tx")
    out_z = out.get("card_amt_zscore")

    total_valid = len(s_codes)
    g_start = 0

    while g_start < total_valid:
        curr_code = s_codes[g_start]
        g_end = g_start + 1
        while g_end < total_valid and s_codes[g_end] == curr_code:
            g_end += 1

        left_1h = g_start
        cnt_1h = 0
        sum_1h = 0.0
        sumsq_1h = 0.0

        left_24h = g_start
        cnt_24h = 0
        sum_24h = 0.0
        sumsq_24h = 0.0
        partners_24h: Counter[int] = Counter()

        left_7d = g_start
        cnt_7d = 0
        sum_7d = 0.0
        sumsq_7d = 0.0
        partners_7d: Counter[int] = Counter()

        all_cnt = 0
        all_sum = 0.0
        all_sumsq = 0.0
        last_dt = 0

        idx = g_start
        while idx < g_end:
            t_curr = s_dts[idx]
            b_end = idx + 1
            while b_end < g_end and s_dts[b_end] == t_curr:
                b_end += 1

            # Evict rows older than each window before scoring the current timestamp block.
            cutoff_1h = t_curr - 3_600
            while left_1h < idx and s_dts[left_1h] < cutoff_1h:
                old_amt = s_amts[left_1h]
                cnt_1h -= 1
                sum_1h -= old_amt
                sumsq_1h -= old_amt * old_amt
                left_1h += 1

            cutoff_24h = t_curr - 86_400
            while left_24h < idx and s_dts[left_24h] < cutoff_24h:
                old_amt = s_amts[left_24h]
                cnt_24h -= 1
                sum_24h -= old_amt
                sumsq_24h -= old_amt * old_amt
                old_p = s_partners[left_24h]
                if old_p >= 0:
                    if partners_24h[old_p] <= 1:
                        del partners_24h[old_p]
                    else:
                        partners_24h[old_p] -= 1
                left_24h += 1

            cutoff_7d = t_curr - 604_800
            while left_7d < idx and s_dts[left_7d] < cutoff_7d:
                old_amt = s_amts[left_7d]
                cnt_7d -= 1
                sum_7d -= old_amt
                sumsq_7d -= old_amt * old_amt
                old_p = s_partners[left_7d]
                if old_p >= 0:
                    if partners_7d[old_p] <= 1:
                        del partners_7d[old_p]
                    else:
                        partners_7d[old_p] -= 1
                left_7d += 1

            mean_1h = (sum_1h / cnt_1h) if cnt_1h > 0 else 0.0
            std_1h = (
                math.sqrt(max(0.0, (sumsq_1h / cnt_1h) - mean_1h * mean_1h)) if cnt_1h >= 2 else 0.0
            )
            mean_24h = (sum_24h / cnt_24h) if cnt_24h > 0 else 0.0
            std_24h = (
                math.sqrt(max(0.0, (sumsq_24h / cnt_24h) - mean_24h * mean_24h))
                if cnt_24h >= 2
                else 0.0
            )
            mean_7d = (sum_7d / cnt_7d) if cnt_7d > 0 else 0.0
            std_7d = (
                math.sqrt(max(0.0, (sumsq_7d / cnt_7d) - mean_7d * mean_7d)) if cnt_7d >= 2 else 0.0
            )

            dist_24h = float(len(partners_24h))
            dist_7d = float(len(partners_7d))

            if include_card_extras:
                secs_since = float(t_curr - last_dt) if all_cnt > 0 else -1.0
                past_mean = (all_sum / all_cnt) if all_cnt > 0 else 0.0
                past_std = (
                    math.sqrt(max(0.0, (all_sumsq / all_cnt) - past_mean * past_mean))
                    if all_cnt >= 2
                    else 0.0
                )

            for pos in range(idx, b_end):
                orig_row = s_orig[pos]
                out_cnt_1h[orig_row] = float(cnt_1h)
                out_sum_1h[orig_row] = float(sum_1h) if cnt_1h > 0 else 0.0
                out_mean_1h[orig_row] = float(mean_1h)
                out_std_1h[orig_row] = float(std_1h)

                out_cnt_24h[orig_row] = float(cnt_24h)
                out_sum_24h[orig_row] = float(sum_24h) if cnt_24h > 0 else 0.0
                out_mean_24h[orig_row] = float(mean_24h)
                out_std_24h[orig_row] = float(std_24h)

                out_cnt_7d[orig_row] = float(cnt_7d)
                out_sum_7d[orig_row] = float(sum_7d) if cnt_7d > 0 else 0.0
                out_mean_7d[orig_row] = float(mean_7d)
                out_std_7d[orig_row] = float(std_7d)

                out_dist_24h[orig_row] = dist_24h
                out_dist_7d[orig_row] = dist_7d

                if include_card_extras and out_secs is not None and out_z is not None:
                    out_secs[orig_row] = secs_since
                    if all_cnt >= 2 and past_std > 1e-8:
                        out_z[orig_row] = float((s_amts[pos] - past_mean) / past_std)
                    else:
                        out_z[orig_row] = 0.0

            # Insert the current timestamp block only after all rows at t_curr are scored.
            for pos in range(idx, b_end):
                amt = s_amts[pos]
                p_code = s_partners[pos]

                cnt_1h += 1
                sum_1h += amt
                sumsq_1h += amt * amt

                cnt_24h += 1
                sum_24h += amt
                sumsq_24h += amt * amt
                if p_code >= 0:
                    partners_24h[p_code] += 1

                cnt_7d += 1
                sum_7d += amt
                sumsq_7d += amt * amt
                if p_code >= 0:
                    partners_7d[p_code] += 1

                all_cnt += 1
                all_sum += amt
                all_sumsq += amt * amt

            last_dt = t_curr
            idx = b_end

        g_start = g_end

    return out


def compute_causal_velocity_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly past-looking card and device velocity features on a timeline.

    Rows sharing an identical ``TransactionDT`` are excluded from each other's
    history so no same-second or future information ever leaks.
    """
    keys = build_entity_key_strings(df)
    card_codes, _ = pd.factorize(keys["card_key"], use_na_sentinel=True)
    device_codes, _ = pd.factorize(keys["device_key"], use_na_sentinel=True)

    dts = df["TransactionDT"].to_numpy(dtype=np.int64)
    tx_ids = df["TransactionID"].to_numpy(dtype=np.int64)
    raw_amts = pd.to_numeric(df["TransactionAmt"], errors="coerce").fillna(0.0)
    amts = raw_amts.to_numpy(dtype=np.float64)

    card_feats = _compute_entity_velocity_arrays(
        entity_codes=card_codes,
        partner_codes=device_codes,
        dts=dts,
        amts=amts,
        tx_ids=tx_ids,
        prefix="card",
        include_card_extras=True,
    )
    device_feats = _compute_entity_velocity_arrays(
        entity_codes=device_codes,
        partner_codes=card_codes,
        dts=dts,
        amts=amts,
        tx_ids=tx_ids,
        prefix="device",
        include_card_extras=False,
    )

    combined = {**card_feats, **device_feats}
    return pd.DataFrame(combined, index=df.index)


class FeaturePipeline:
    """Leakage-safe feature engineering pipeline with train-only fitted statistics."""

    def __init__(self) -> None:
        self.key_vocabs_: dict[str, dict[str, int]] = {}
        self.freq_maps_: dict[str, dict[str, float]] = {}
        self.categorical_levels_: dict[str, list[str]] = {}
        self.numeric_columns_: list[str] = []
        self.feature_groups_: dict[str, list[str]] = {}
        self.feature_columns_: list[str] = []
        self.is_fitted_: bool = False

    @staticmethod
    def _build_basic_features(df: pd.DataFrame) -> pd.DataFrame:
        """Build deterministic per-row basic features (Group A)."""
        amt = pd.to_numeric(df["TransactionAmt"], errors="coerce").fillna(0.0).clip(lower=0.0)
        amt_np = amt.to_numpy(dtype=np.float64)
        dts = df["TransactionDT"].to_numpy(dtype=np.int64)

        hours = (dts % 86_400) / 3_600.0
        hour_angle = 2.0 * np.pi * (hours / 24.0)

        days = (dts // 86_400) % 7
        dow_angle = 2.0 * np.pi * (days / 7.0)

        if "P_emaildomain" in df.columns and "R_emaildomain" in df.columns:
            p_mail = df["P_emaildomain"].astype("string")
            r_mail = df["R_emaildomain"].astype("string")
            email_match = (p_mail.notna() & r_mail.notna() & (p_mail == r_mail)).to_numpy(
                dtype=np.int8
            )
        else:
            email_match = np.zeros(len(df), dtype=np.int8)

        has_identity = (
            df["has_identity"].fillna(0).to_numpy(dtype=np.int8)
            if "has_identity" in df.columns
            else np.zeros(len(df), dtype=np.int8)
        )

        basic_data: dict[str, Any] = {
            "log1p_amt": np.log1p(amt_np).astype(np.float32),
            "amount_cents": ((amt_np - np.floor(amt_np)) > 1e-4).astype(np.int8),
            "tx_hour_sin": np.sin(hour_angle).astype(np.float32),
            "tx_hour_cos": np.cos(hour_angle).astype(np.float32),
            "tx_dow_sin": np.sin(dow_angle).astype(np.float32),
            "tx_dow_cos": np.cos(dow_angle).astype(np.float32),
            "email_match": email_match,
            "has_identity": has_identity,
        }

        for feat_name, pattern in _MISSING_PATTERNS:
            cols = [c for c in df.columns if pattern.match(c)]
            if cols:
                basic_data[feat_name] = df[cols].isna().sum(axis=1).to_numpy(dtype=np.int16)
            else:
                basic_data[feat_name] = np.zeros(len(df), dtype=np.int16)

        return pd.DataFrame(basic_data, index=df.index)

    def fit(self, train_df: pd.DataFrame) -> FeaturePipeline:
        """Fit entity vocabularies, frequency maps, and categorical levels on TRAIN only."""
        key_strings = build_entity_key_strings(train_df)

        self.key_vocabs_ = {}
        for key_name in _KEY_COLUMNS:
            non_null_vals = sorted(key_strings[key_name].dropna().unique().tolist())
            self.key_vocabs_[key_name] = {val: idx for idx, val in enumerate(non_null_vals)}

        self.freq_maps_ = {}
        n_train = max(1, len(train_df))
        for col in _FREQ_BASE_COLUMNS:
            if col in train_df.columns:
                tokens = train_df[col].astype("string").dropna()
                counts = tokens.value_counts(dropna=True)
                self.freq_maps_[col] = {str(k): float(v / n_train) for k, v in counts.items()}
            else:
                self.freq_maps_[col] = {}

        for key_name in _KEY_COLUMNS:
            tokens = key_strings[key_name].dropna()
            counts = tokens.value_counts(dropna=True)
            self.freq_maps_[key_name] = {str(k): float(v / n_train) for k, v in counts.items()}

        self.categorical_levels_ = {}
        present_cats: list[str] = []
        for col in _CATEGORICAL_COLUMNS:
            if col in train_df.columns:
                levels = sorted(train_df[col].astype("string").dropna().unique().tolist())
                self.categorical_levels_[col] = levels
                present_cats.append(col)

        excluded_set = set(EXCLUDED_COLUMNS) | set(VELOCITY_COLUMNS) | set(present_cats)
        excluded_set.add("has_identity")

        numeric_cols: list[str] = []
        for col in train_df.columns:
            if col in excluded_set:
                continue
            dtype = train_df[col].dtype
            if pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype):
                numeric_cols.append(col)

        self.numeric_columns_ = numeric_cols

        basic_cols = list(self._build_basic_features(train_df.iloc[:1]).columns)
        key_cols = list(_KEY_COLUMNS)
        vel_card_cols = list(CARD_VELOCITY_COLUMNS)
        vel_device_cols = list(DEVICE_VELOCITY_COLUMNS)
        freq_cols = [f"{col}_freq" for col in (*_FREQ_BASE_COLUMNS, *_KEY_COLUMNS)]

        self.feature_groups_ = {
            "basic": basic_cols,
            "entity_keys": key_cols,
            "velocity_card": vel_card_cols,
            "velocity_device": vel_device_cols,
            "frequency": freq_cols,
            "categorical": present_cats,
            "raw_numeric": list(self.numeric_columns_),
        }

        ordered_features: list[str] = []
        for group_cols in self.feature_groups_.values():
            for col in group_cols:
                if col not in ordered_features:
                    ordered_features.append(col)

        self.feature_columns_ = [c for c in ordered_features if c not in EXCLUDED_COLUMNS]
        self.is_fitted_ = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform a split DataFrame using train-fitted statistics and causal velocities."""
        if not self.is_fitted_:
            raise RuntimeError("FeaturePipeline must be fitted before calling transform().")

        basic_df = self._build_basic_features(df)
        key_strings = build_entity_key_strings(df)

        encoded_keys: dict[str, np.ndarray] = {}
        for key_name in _KEY_COLUMNS:
            vocab = self.key_vocabs_[key_name]
            mapped = key_strings[key_name].map(vocab).fillna(-1).to_numpy(dtype=np.int32)
            encoded_keys[key_name] = mapped
        keys_df = pd.DataFrame(encoded_keys, index=df.index)

        if all(col in df.columns for col in VELOCITY_COLUMNS):
            vel_df = df[list(VELOCITY_COLUMNS)].astype(np.float32)
        else:
            vel_df = compute_causal_velocity_features(df)

        freq_data: dict[str, np.ndarray] = {}
        for col in _FREQ_BASE_COLUMNS:
            freq_map = self.freq_maps_[col]
            if col in df.columns:
                vals = df[col].astype("string").map(freq_map).fillna(0.0).to_numpy(dtype=np.float32)
            else:
                vals = np.zeros(len(df), dtype=np.float32)
            freq_data[f"{col}_freq"] = vals

        for key_name in _KEY_COLUMNS:
            freq_map = self.freq_maps_[key_name]
            vals = key_strings[key_name].map(freq_map).fillna(0.0).to_numpy(dtype=np.float32)
            freq_data[f"{key_name}_freq"] = vals
        freq_df = pd.DataFrame(freq_data, index=df.index)

        cat_data: dict[str, pd.Categorical] = {}
        for col, levels in self.categorical_levels_.items():
            if col in df.columns:
                raw_cat = df[col].astype("string")
                filtered = raw_cat.where(raw_cat.isin(levels), pd.NA)
            else:
                filtered = pd.Series([pd.NA] * len(df), index=df.index, dtype="string")
            cat_data[col] = pd.Categorical(filtered, categories=levels)
        cat_df = pd.DataFrame(cat_data, index=df.index)

        num_data: dict[str, np.ndarray] = {}
        for col in self.numeric_columns_:
            if col in df.columns:
                num_data[col] = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float32)
            else:
                num_data[col] = np.full(len(df), np.nan, dtype=np.float32)
        num_df = pd.DataFrame(num_data, index=df.index)

        meta_cols = [c for c in EXCLUDED_COLUMNS if c in df.columns]
        meta_df = df[meta_cols].copy()

        # Drop raw_numeric duplicate of has_identity if any, keeping basic_df's single copy
        parts = [meta_df, basic_df, keys_df, vel_df, freq_df, cat_df, num_df]
        result = pd.concat(parts, axis=1)
        return result

    def build_manifest(self, sample_df: pd.DataFrame) -> dict[str, Any]:
        """Build feature_manifest.json metadata describing columns, dtypes, and groups."""
        if not self.is_fitted_:
            raise RuntimeError("FeaturePipeline must be fitted before building a manifest.")

        col_to_group: dict[str, str] = {}
        for group_name, cols in self.feature_groups_.items():
            for col in cols:
                if col not in col_to_group:
                    col_to_group[col] = group_name

        columns_meta: dict[str, dict[str, str]] = {}
        for col in self.feature_columns_:
            dtype_str = str(sample_df[col].dtype) if col in sample_df.columns else "unknown"
            columns_meta[col] = {
                "dtype": dtype_str,
                "group": col_to_group.get(col, "unknown"),
            }

        return {
            "total_feature_columns": len(self.feature_columns_),
            "excluded_columns": list(EXCLUDED_COLUMNS),
            "group_counts": {group: len(cols) for group, cols in self.feature_groups_.items()},
            "groups": self.feature_groups_,
            "feature_columns": list(self.feature_columns_),
            "columns": columns_meta,
        }

    def save(self, path: Path | str) -> Path:
        """Persist fitted FeaturePipeline to disk using joblib."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, target)
        return target

    @classmethod
    def load(cls, path: Path | str) -> FeaturePipeline:
        """Load a previously saved FeaturePipeline from disk."""
        loaded = joblib.load(Path(path))
        if not isinstance(loaded, cls):
            raise TypeError(f"Expected FeaturePipeline object, got {type(loaded).__name__}")
        return loaded
