"""Baseline forecasters for electricity load benchmarking."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


@dataclass
class BaselinePredictions:
    last_day: np.ndarray
    last_week_same_hour: np.ndarray
    seasonal_naive: np.ndarray


def _series_with_fallback(values: np.ndarray, fallback_value: float) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    mask = ~np.isfinite(arr)
    if mask.any():
        arr[mask] = fallback_value
    return arr


def last_day_baseline(
    full_series: pd.Series,
    test_index: pd.Index,
    step_per_day: int = 48,
) -> np.ndarray:
    """Predict each step with value from one day earlier."""

    shifted = full_series.shift(step_per_day)
    preds = shifted.loc[test_index].to_numpy(dtype=float)
    fallback = float(full_series.loc[test_index].median()) if len(test_index) else 0.0
    return _series_with_fallback(preds, fallback)


def last_week_same_hour_baseline(
    full_series: pd.Series,
    test_index: pd.Index,
    step_per_day: int = 48,
) -> np.ndarray:
    """Predict each step with value from one week earlier at same half-hour."""

    shifted = full_series.shift(step_per_day * 7)
    preds = shifted.loc[test_index].to_numpy(dtype=float)
    fallback = float(full_series.loc[test_index].median()) if len(test_index) else 0.0
    return _series_with_fallback(preds, fallback)


def seasonal_naive_baseline(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str,
) -> np.ndarray:
    """Predict from train-time seasonal averages using hour + day-of-week."""

    if train_df.empty or test_df.empty:
        return np.array([], dtype=float)

    keys = ["day_of_week_num", "hour"]
    grouped = train_df.groupby(keys)[target_col].mean().to_dict()
    fallback = float(train_df[target_col].median())

    preds = []
    for _, row in test_df.iterrows():
        key = (int(row["day_of_week_num"]), int(row["hour"]))
        preds.append(float(grouped.get(key, fallback)))

    return np.asarray(preds, dtype=float)


def evaluate_baselines(
    full_df: pd.DataFrame,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str,
    step_per_day: int = 48,
) -> BaselinePredictions:
    """Compute all required baseline predictions for a fold."""
    log.debug("evaluate_baselines: full=%d train=%d test=%d target=%s", len(full_df), len(train_df), len(test_df), target_col)

    full_series = full_df[target_col]
    test_index = test_df.index

    return BaselinePredictions(
        last_day=last_day_baseline(
            full_series=full_series,
            test_index=test_index,
            step_per_day=step_per_day,
        ),
        last_week_same_hour=last_week_same_hour_baseline(
            full_series=full_series,
            test_index=test_index,
            step_per_day=step_per_day,
        ),
        seasonal_naive=seasonal_naive_baseline(
            train_df=train_df,
            test_df=test_df,
            target_col=target_col,
        ),
    )
