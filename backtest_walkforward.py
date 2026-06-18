"""Walk-forward backtesting harness for load forecasting models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np
import pandas as pd

from backend.ml.baseline_models import evaluate_baselines


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(np.square(err))))

    ss_res = float(np.sum(np.square(err)))
    ss_tot = float(np.sum(np.square(y_true - np.mean(y_true))))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot != 0 else 0.0

    nonzero = y_true != 0
    mape = (
        np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100
        if np.any(nonzero)
        else float("inf")
    )
    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "R2": float(r2),
        "MAPE_%": float(mape),
    }


def _mean_metrics(metric_list: list[dict]) -> dict:
    if not metric_list:
        return {}
    keys = metric_list[0].keys()
    return {k: float(np.mean([m[k] for m in metric_list])) for k in keys}


def _season_for_timestamp(ts: pd.Timestamp) -> str:
    month = ts.month
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Spring"
    if month in (6, 7, 8):
        return "Summer"
    return "Autumn"


def _season_year_key(ts: pd.Timestamp) -> str:
    season = _season_for_timestamp(ts)
    year = ts.year + 1 if ts.month == 12 else ts.year
    return f"{year}-{season}"


@dataclass
class Fold:
    label: str
    train_mask: pd.Series
    test_mask: pd.Series


def _build_folds(
    df: pd.DataFrame,
    period_values: Iterable[str],
    period_col: str,
    min_train_periods: int,
) -> list[Fold]:
    periods = list(period_values)
    folds: list[Fold] = []
    for idx in range(min_train_periods, len(periods)):
        test_period = periods[idx]
        train_periods = periods[:idx]
        train_mask = df[period_col].isin(train_periods)
        test_mask = df[period_col] == test_period
        if train_mask.sum() == 0 or test_mask.sum() == 0:
            continue
        folds.append(Fold(label=test_period, train_mask=train_mask, test_mask=test_mask))
    return folds


def run_walkforward_backtests(
    df_with_time: pd.DataFrame,
    feature_names: list[str],
    target_col: str,
    make_pipeline: Callable[[], object],
    min_train_months: int = 3,
    min_train_seasons: int = 2,
) -> dict:
    """Run monthly and seasonal rolling-origin backtests."""

    if "Datetime" not in df_with_time.columns:
        raise ValueError("df_with_time must include 'Datetime' column")

    df = df_with_time.copy()
    dt = pd.to_datetime(df["Datetime"])
    df["_month_period"] = dt.dt.to_period("M").astype(str)
    df["_season_period"] = dt.apply(_season_year_key)

    monthly_periods = (
        df.groupby("_month_period", sort=False).size().index.tolist()
    )
    seasonal_periods = (
        df.groupby("_season_period", sort=False).size().index.tolist()
    )

    monthly_folds = _build_folds(
        df=df,
        period_values=monthly_periods,
        period_col="_month_period",
        min_train_periods=min_train_months,
    )
    seasonal_folds = _build_folds(
        df=df,
        period_values=seasonal_periods,
        period_col="_season_period",
        min_train_periods=min_train_seasons,
    )

    def _run_fold_set(folds: list[Fold]) -> dict:
        candidate_metrics = []
        baseline_metrics = {
            "last_day": [],
            "last_week_same_hour": [],
            "seasonal_naive": [],
        }

        for fold in folds:
            train_df = df.loc[fold.train_mask]
            test_df = df.loc[fold.test_mask]

            X_train = train_df[feature_names]
            y_train = train_df[target_col].to_numpy()
            X_test = test_df[feature_names]
            y_test = test_df[target_col].to_numpy()

            model = make_pipeline()
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            candidate_metrics.append(_compute_metrics(y_test, y_pred))

            baselines = evaluate_baselines(
                full_df=df,
                train_df=train_df,
                test_df=test_df,
                target_col=target_col,
            )

            baseline_metrics["last_day"].append(
                _compute_metrics(y_test, baselines.last_day)
            )
            baseline_metrics["last_week_same_hour"].append(
                _compute_metrics(y_test, baselines.last_week_same_hour)
            )
            baseline_metrics["seasonal_naive"].append(
                _compute_metrics(y_test, baselines.seasonal_naive)
            )

        return {
            "fold_count": len(folds),
            "candidate": _mean_metrics(candidate_metrics),
            "baselines": {
                name: _mean_metrics(metrics)
                for name, metrics in baseline_metrics.items()
            },
        }

    return {
        "monthly": _run_fold_set(monthly_folds),
        "seasonal": _run_fold_set(seasonal_folds),
    }


def evaluate_promotion_gate(
    backtest_report: dict,
    metric: str = "MAPE_%",
) -> dict:
    """Require candidate to beat all baselines in monthly and seasonal runs."""

    failed_against = []
    checks = []

    for scope in ("monthly", "seasonal"):
        scope_payload = backtest_report.get(scope, {})
        candidate = scope_payload.get("candidate", {})
        baselines = scope_payload.get("baselines", {})
        cand_value = candidate.get(metric)

        if cand_value is None:
            failed_against.append(f"{scope}:candidate-missing-{metric}")
            continue

        for baseline_name, baseline_metrics in baselines.items():
            base_value = baseline_metrics.get(metric)
            if base_value is None:
                failed_against.append(f"{scope}:{baseline_name}-missing-{metric}")
                continue

            passed = cand_value < base_value
            checks.append(
                {
                    "scope": scope,
                    "baseline": baseline_name,
                    "candidate_metric": cand_value,
                    "baseline_metric": base_value,
                    "passed": passed,
                }
            )
            if not passed:
                failed_against.append(f"{scope}:{baseline_name}")

    return {
        "passed": len(failed_against) == 0,
        "metric": metric,
        "failed_against": failed_against,
        "checks": checks,
    }
