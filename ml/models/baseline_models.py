"""Baseline forecasters for electricity load benchmarking."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


@dataclass
class BaselinePredictions:
    """Container for the three naive baseline prediction arrays.

    Each array is aligned to the test set index and has one value per
    half-hourly time step.
    """

    last_day: np.ndarray
    last_week_same_hour: np.ndarray
    seasonal_naive: np.ndarray


def _series_with_fallback(values: np.ndarray, fallback_value: float) -> np.ndarray:
    """Replace NaN/Inf entries in *values* with *fallback_value*."""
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
    """Predict each step with the value from one day earlier.

    Args:
        full_series: Complete target series (train + test).
        test_index: Index slice to extract predictions for.
        step_per_day: Time steps per day (48 = half-hourly data).

    Returns:
        Numpy array of predictions aligned to *test_index*.
    """

    shifted = full_series.shift(step_per_day)
    preds = shifted.loc[test_index].to_numpy(dtype=float)
    fallback = float(full_series.loc[test_index].median()) if len(test_index) else 0.0
    return _series_with_fallback(preds, fallback)


def last_week_same_hour_baseline(
    full_series: pd.Series,
    test_index: pd.Index,
    step_per_day: int = 48,
) -> np.ndarray:
    """Predict each step with the value from one week earlier at the same half-hour.

    Args:
        full_series: Complete target series (train + test).
        test_index: Index slice to extract predictions for.
        step_per_day: Time steps per day (48 = half-hourly data).

    Returns:
        Numpy array of predictions aligned to *test_index*.
    """

    shifted = full_series.shift(step_per_day * 7)
    preds = shifted.loc[test_index].to_numpy(dtype=float)
    fallback = float(full_series.loc[test_index].median()) if len(test_index) else 0.0
    return _series_with_fallback(preds, fallback)


def seasonal_naive_baseline(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str,
) -> np.ndarray:
    """Predict from train-time seasonal averages grouped by (day_of_week_num, hour).

    Falls back to the training-set median when the group key is unseen.

    Args:
        train_df: Training DataFrame (must contain ``day_of_week_num``, ``hour``, and *target_col*).
        test_df: Test DataFrame with the same calendar columns.
        target_col: Name of the target column to average.

    Returns:
        Numpy array of predictions, one per test row.
    """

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
    """Compute all three naive baseline predictions for a single CV fold.

    Args:
        full_df: Full DataFrame (train + test) with *target_col*.
        train_df: Training split used by the seasonal-naive baseline.
        test_df: Test split whose index defines the prediction horizon.
        target_col: Name of the target column (e.g. ``Real_Used_Volume``).
        step_per_day: Time steps per day (48 = half-hourly data).

    Returns:
        ``BaselinePredictions`` with last-day, last-week-same-hour, and
        seasonal-naive arrays.
    """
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
