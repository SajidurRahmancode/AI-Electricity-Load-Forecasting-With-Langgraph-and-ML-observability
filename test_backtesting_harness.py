"""Tests for walk-forward backtesting and baseline gating."""

import numpy as np
import pandas as pd

from backtest_walkforward import evaluate_promotion_gate, run_walkforward_backtests
from backend.ml.baseline_models import evaluate_baselines


class _MeanRegressor:
    """Lightweight model used to keep tests independent of sklearn binaries."""

    def __init__(self):
        self._mean = 0.0

    def fit(self, _x, y):
        self._mean = float(np.mean(y)) if len(y) else 0.0
        return self

    def predict(self, x):
        return np.full(shape=len(x), fill_value=self._mean, dtype=float)


def _make_dataset(periods: int = 48 * 220) -> pd.DataFrame:
    dt = pd.date_range("2025-01-01", periods=periods, freq="30min")
    hour = dt.hour
    dow = dt.dayofweek
    month = dt.month
    is_weekend = (dow >= 5).astype(int)

    hour_sin = np.sin(2 * np.pi * hour / 24)
    hour_cos = np.cos(2 * np.pi * hour / 24)
    month_sin = np.sin(2 * np.pi * month / 12)
    month_cos = np.cos(2 * np.pi * month / 12)

    rng = np.random.default_rng(42)
    noise = rng.normal(0, 8, len(dt))

    load = (
        1100
        + 90 * hour_sin
        + 15 * hour_cos
        + 25 * is_weekend
        + 20 * month_sin
        + noise
    )

    return pd.DataFrame(
        {
            "Datetime": dt,
            "hour": hour,
            "minute": dt.minute,
            "month": month,
            "day_of_month": dt.day,
            "hour_sin": hour_sin,
            "hour_cos": hour_cos,
            "month_sin": month_sin,
            "month_cos": month_cos,
            "day_of_week_num": dow,
            "Real_Used_Volume": load,
        }
    )


def test_baseline_evaluator_returns_arrays():
    df = _make_dataset(periods=48 * 20)
    train_df = df.iloc[: 48 * 15]
    test_df = df.iloc[48 * 15 :]

    preds = evaluate_baselines(
        full_df=df,
        train_df=train_df,
        test_df=test_df,
        target_col="Real_Used_Volume",
    )

    expected_len = len(test_df)
    assert len(preds.last_day) == expected_len
    assert len(preds.last_week_same_hour) == expected_len
    assert len(preds.seasonal_naive) == expected_len


def test_walkforward_produces_monthly_and_seasonal_report():
    df = _make_dataset()
    feature_names = [
        "hour",
        "minute",
        "month",
        "day_of_month",
        "hour_sin",
        "hour_cos",
        "month_sin",
        "month_cos",
        "day_of_week_num",
    ]

    report = run_walkforward_backtests(
        df_with_time=df,
        feature_names=feature_names,
        target_col="Real_Used_Volume",
        make_pipeline=lambda: _MeanRegressor(),
        min_train_months=2,
        min_train_seasons=1,
    )

    assert "monthly" in report
    assert "seasonal" in report
    assert report["monthly"]["fold_count"] > 0
    assert report["seasonal"]["fold_count"] > 0
    assert "candidate" in report["monthly"]
    assert "baselines" in report["monthly"]


def test_promotion_gate_fails_when_candidate_worse_than_baseline():
    mocked = {
        "monthly": {
            "candidate": {"MAPE_%": 12.0},
            "baselines": {
                "last_day": {"MAPE_%": 10.0},
                "last_week_same_hour": {"MAPE_%": 11.0},
                "seasonal_naive": {"MAPE_%": 9.0},
            },
        },
        "seasonal": {
            "candidate": {"MAPE_%": 13.0},
            "baselines": {
                "last_day": {"MAPE_%": 12.0},
                "last_week_same_hour": {"MAPE_%": 12.5},
                "seasonal_naive": {"MAPE_%": 11.5},
            },
        },
    }

    gate = evaluate_promotion_gate(mocked, metric="MAPE_%")
    assert gate["passed"] is False
    assert len(gate["failed_against"]) >= 1
