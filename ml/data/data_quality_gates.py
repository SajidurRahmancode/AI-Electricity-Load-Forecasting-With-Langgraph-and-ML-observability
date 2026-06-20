"""Data quality gates for load-forecast training datasets."""

import logging
import pandas as pd

log = logging.getLogger(__name__)

def assert_training_quality(df: pd.DataFrame, config: dict | None = None) -> dict:
    """Run gates and raise ValueError when dataset quality is unacceptable."""
    cfg = {
        "max_gap_fraction": 0.05,
        "max_target_null_fraction": 0.02,
        **(config or {})
    }
    
    if "Datetime" not in df.columns or "Real_Used_Volume" not in df.columns:
        raise ValueError("Missing required column: Datetime or Real_Used_Volume")

    dt = pd.to_datetime(df["Datetime"], errors="coerce")
    if dt.isna().any():
        raise ValueError(f"Invalid Datetime values found: {dt.isna().sum()}")
    
    diffs = dt.dropna().sort_values().diff().dropna().dt.total_seconds()
    if len(diffs) > 0:
        expected_freq = diffs.median()
        abnormal_gap_fraction = (diffs != expected_freq).mean()
        if abnormal_gap_fraction > cfg["max_gap_fraction"]:
            raise ValueError(f"Timestamp gaps too frequent: {abnormal_gap_fraction:.2%}")

    target = pd.to_numeric(df["Real_Used_Volume"], errors="coerce")
    if target.isna().mean() > cfg["max_target_null_fraction"]:
        raise ValueError(f"Target null fraction too high: {target.isna().mean():.2%}")
        
    if (target.dropna() < 0).any():
        raise ValueError("Target contains negative load values")

    col_ranges = {
        "Forecast_Temperature(°C)": (-30, 55),
        "Forecast_Humidity(%)": (0, 100),
        "Forecast_CloudCover(0-10)": (0, 10),
        "Forecast_WindSpeed(m/s)": (0, 60),
        "Forecast_Rainfall(mm)": (0, 500),
    }
    
    for col, (vmin, vmax) in col_ranges.items():
        if col in df.columns:
            val = pd.to_numeric(df[col], errors="coerce")
            if ((val < vmin) | (val > vmax)).mean() > 0.05:
                raise ValueError(f"Range violations exceed threshold for {col}")

    log.info(f"Quality gate PASSED: rows={len(df)}")
    return {
        "passed": True,
        "failures": [],
        "warnings": [],
        "stats": {"rows": len(df), "columns": len(df.columns)}
    }
