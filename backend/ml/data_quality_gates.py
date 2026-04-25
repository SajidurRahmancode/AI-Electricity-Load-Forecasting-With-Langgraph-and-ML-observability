"""Data quality gates for load-forecast training datasets."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


@dataclass
class QualityGateResult:
    """Structured result of quality gate checks."""

    passed: bool
    failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "failures": self.failures,
            "warnings": self.warnings,
            "stats": self.stats,
        }


DEFAULT_GATE_CONFIG = {
    "expected_frequency_seconds": "auto",
    "max_gap_fraction": 0.05,
    "max_target_null_fraction": 0.02,
    "max_temp_out_of_range_fraction": 0.05,
    "max_humidity_out_of_range_fraction": 0.03,
    "max_cloud_out_of_range_fraction": 0.03,
    "max_wind_out_of_range_fraction": 0.05,
    "max_rain_out_of_range_fraction": 0.05,
    "max_spike_fraction": 0.02,
    "spike_threshold": 0.50,
}


def _resolve_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for name in candidates:
        if name in df.columns:
            return name
    return None


def evaluate_training_dataframe(
    df: pd.DataFrame,
    config: dict | None = None,
) -> QualityGateResult:
    """Evaluate whether a training dataframe is safe to train on."""
    log.debug("evaluate_training_dataframe: rows=%d cols=%d", len(df), len(df.columns))

    cfg = {**DEFAULT_GATE_CONFIG, **(config or {})}
    failures: list[str] = []
    warnings: list[str] = []
    stats: dict[str, Any] = {
        "rows": len(df),
        "columns": len(df.columns),
    }

    required_cols = ["Datetime", "Real_Used_Volume"]
    for col in required_cols:
        if col not in df.columns:
            failures.append(f"Missing required column: {col}")

    if failures:
        return QualityGateResult(passed=False, failures=failures, warnings=warnings, stats=stats)

    try:
        dt = pd.to_datetime(df["Datetime"], errors="coerce", format="mixed")
    except (TypeError, ValueError):
        dt = pd.to_datetime(
            df["Datetime"],
            errors="coerce",
            format="%Y-%m-%d %H:%M:%S",
        )
    nat_count = int(dt.isna().sum())
    stats["invalid_datetime_count"] = nat_count
    if nat_count > 0:
        failures.append(f"Invalid Datetime values found: {nat_count}")

    dup_count = int(dt.duplicated().sum())
    stats["duplicate_timestamp_count"] = dup_count
    if dup_count > 0:
        failures.append(f"Duplicate timestamps found: {dup_count}")

    ordered = dt.dropna().sort_values()
    if len(ordered) > 1:
        diffs = ordered.diff().dropna().dt.total_seconds()
        expected_freq = cfg["expected_frequency_seconds"]
        if expected_freq == "auto":
            expected_freq = float(diffs.median())
            stats["detected_frequency_seconds"] = expected_freq
        abnormal_gap_fraction = float((diffs != expected_freq).mean())
    else:
        abnormal_gap_fraction = 0.0
    stats["abnormal_gap_fraction"] = round(abnormal_gap_fraction, 6)
    if abnormal_gap_fraction > cfg["max_gap_fraction"]:
        failures.append(
            "Timestamp gaps too frequent: "
            f"{abnormal_gap_fraction:.2%} > {cfg['max_gap_fraction']:.2%}"
        )

    target = pd.to_numeric(df["Real_Used_Volume"], errors="coerce")
    target_null_fraction = float(target.isna().mean())
    stats["target_null_fraction"] = round(target_null_fraction, 6)
    if target_null_fraction > cfg["max_target_null_fraction"]:
        failures.append(
            "Target null fraction too high: "
            f"{target_null_fraction:.2%} > {cfg['max_target_null_fraction']:.2%}"
        )

    target_non_null = target.dropna()
    if not target_non_null.empty and (target_non_null < 0).any():
        failures.append("Target contains negative load values")

    if len(target_non_null) > 1:
        pct_change = target_non_null.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
        spike_fraction = float((pct_change.abs() > cfg["spike_threshold"]).mean())
    else:
        spike_fraction = 0.0
    stats["target_spike_fraction"] = round(spike_fraction, 6)
    if spike_fraction > cfg["max_spike_fraction"]:
        warnings.append(
            "High spike frequency detected in target load: "
            f"{spike_fraction:.2%} > {cfg['max_spike_fraction']:.2%}"
        )

    temp_col = _resolve_col(df, ["Forecast_Temperature(°C)", "Forecast_Temperature(Â°C)"])
    if temp_col:
        temp = pd.to_numeric(df[temp_col], errors="coerce")
        bad_temp_fraction = float(((temp < -30) | (temp > 55)).mean())
        stats["temp_out_of_range_fraction"] = round(bad_temp_fraction, 6)
        if bad_temp_fraction > cfg["max_temp_out_of_range_fraction"]:
            failures.append("Forecast temperature range violations exceed threshold")

    humidity_col = _resolve_col(df, ["Forecast_Humidity(%)"])
    if humidity_col:
        humidity = pd.to_numeric(df[humidity_col], errors="coerce")
        bad_humidity_fraction = float(((humidity < 0) | (humidity > 100)).mean())
        stats["humidity_out_of_range_fraction"] = round(bad_humidity_fraction, 6)
        if bad_humidity_fraction > cfg["max_humidity_out_of_range_fraction"]:
            failures.append("Forecast humidity range violations exceed threshold")

    cloud_col = _resolve_col(df, ["Forecast_CloudCover(0-10)"])
    if cloud_col:
        cloud = pd.to_numeric(df[cloud_col], errors="coerce")
        bad_cloud_fraction = float(((cloud < 0) | (cloud > 10)).mean())
        stats["cloud_out_of_range_fraction"] = round(bad_cloud_fraction, 6)
        if bad_cloud_fraction > cfg["max_cloud_out_of_range_fraction"]:
            failures.append("Forecast cloud-cover range violations exceed threshold")

    wind_col = _resolve_col(df, ["Forecast_WindSpeed(m/s)"])
    if wind_col:
        wind = pd.to_numeric(df[wind_col], errors="coerce")
        bad_wind_fraction = float(((wind < 0) | (wind > 60)).mean())
        stats["wind_out_of_range_fraction"] = round(bad_wind_fraction, 6)
        if bad_wind_fraction > cfg["max_wind_out_of_range_fraction"]:
            failures.append("Forecast wind-speed range violations exceed threshold")

    rain_col = _resolve_col(df, ["Forecast_Rainfall(mm)"])
    if rain_col:
        rain = pd.to_numeric(df[rain_col], errors="coerce")
        bad_rain_fraction = float(((rain < 0) | (rain > 500)).mean())
        stats["rain_out_of_range_fraction"] = round(bad_rain_fraction, 6)
        if bad_rain_fraction > cfg["max_rain_out_of_range_fraction"]:
            failures.append("Forecast rainfall range violations exceed threshold")

    passed = len(failures) == 0
    if passed:
        log.info("Quality gate PASSED: rows=%d warnings=%d", len(df), len(warnings))
    else:
        log.warning("Quality gate FAILED: %d failures: %s", len(failures), "; ".join(failures))
    return QualityGateResult(
        passed=passed,
        failures=failures,
        warnings=warnings,
        stats=stats,
    )


def assert_training_quality(df: pd.DataFrame, config: dict | None = None) -> QualityGateResult:
    """Run gates and raise ValueError when dataset quality is unacceptable."""

    result = evaluate_training_dataframe(df=df, config=config)
    if not result.passed:
        raise ValueError(
            "Training data quality gates failed: " + "; ".join(result.failures)
        )
    return result
