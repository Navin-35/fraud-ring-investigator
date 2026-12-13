"""Memory optimization helpers for tabular DataFrames."""

from __future__ import annotations

import numpy as np
import pandas as pd

_INT_LIMITS: tuple[tuple[int, int, str], ...] = (
    (int(np.iinfo(np.int8).min), int(np.iinfo(np.int8).max), "int8"),
    (int(np.iinfo(np.int16).min), int(np.iinfo(np.int16).max), "int16"),
    (int(np.iinfo(np.int32).min), int(np.iinfo(np.int32).max), "int32"),
)


def _smallest_int_dtype(c_min: int, c_max: int, nullable: bool) -> str:
    """Return the smallest signed integer dtype string able to represent [c_min, c_max]."""
    for low, high, dtype_name in _INT_LIMITS:
        if c_min >= low and c_max <= high:
            return dtype_name.capitalize() if nullable else dtype_name
    return "Int64" if nullable else "int64"


def _memory_mb(df: pd.DataFrame) -> float:
    """Return total DataFrame memory footprint in megabytes."""
    return float(df.memory_usage(deep=True).sum() / (1024**2))


def optimize_memory(
    df: pd.DataFrame,
    category_ratio_threshold: float = 0.5,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Downcast numeric columns and convert low-cardinality strings to category.

    Args:
        df: Input DataFrame.
        category_ratio_threshold: Maximum ``nunique / non_null_count`` ratio for
            converting string/object columns to ``category``.

    Returns:
        Tuple of ``(optimized_df, report)`` where ``report`` has ``before_mb``,
        ``after_mb``, and ``reduction_pct``.
    """
    before_mb = _memory_mb(df)
    converted_cols: dict[str, pd.Series] = {}

    for col in df.columns:
        series = df[col]
        dtype = series.dtype

        if isinstance(dtype, pd.CategoricalDtype) or pd.api.types.is_bool_dtype(dtype):
            converted_cols[col] = series
            continue

        if pd.api.types.is_integer_dtype(dtype):
            if series.dropna().empty:
                converted_cols[col] = series
                continue
            c_min = int(series.min())
            c_max = int(series.max())
            nullable = bool(series.isna().any())
            target_dtype = _smallest_int_dtype(c_min, c_max, nullable=nullable)
            converted_cols[col] = (
                series.astype(target_dtype) if str(dtype) != target_dtype else series
            )
            continue

        if pd.api.types.is_float_dtype(dtype):
            converted_cols[col] = series.astype(np.float32) if dtype != np.float32 else series
            continue

        if pd.api.types.is_string_dtype(dtype) or pd.api.types.is_object_dtype(dtype):
            non_null = int(series.notna().sum())
            if non_null == 0:
                converted_cols[col] = series.astype("category")
                continue
            nunique = int(series.nunique(dropna=True))
            converted_cols[col] = (
                series.astype("category")
                if (nunique / non_null) < category_ratio_threshold
                else series
            )
            continue

        converted_cols[col] = series

    optimized = pd.DataFrame(converted_cols, index=df.index)

    after_mb = _memory_mb(optimized)
    reduction_pct = ((before_mb - after_mb) / before_mb * 100.0) if before_mb > 0 else 0.0

    report = {
        "before_mb": round(before_mb, 4),
        "after_mb": round(after_mb, 4),
        "reduction_pct": round(reduction_pct, 2),
    }
    return optimized, report
