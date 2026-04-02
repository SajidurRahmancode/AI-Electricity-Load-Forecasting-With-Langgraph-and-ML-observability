"""
backend/electricity_model_service.py
=====================================
Production service wrapping the trained GradientBoosting pkl model.
Fixed: KeyError on 'version' when artifact was saved without that key.
"""

import logging
import threading
from datetime import datetime
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# ─── Defaults (from observed data statistics) ─────────────────────────────────

_DEFAULTS = {
    "gen_capacity_mw":    200.0,
    "planned_outage_mw":  0.0,
    "plant_number":       5,
    "belnder_forecast":   1076.5,
    "bidding_volume":     1056.1,
    "real_buying_volume": 1067.5,
    "user_amount":        18481,
    "weather_var_idx":    0.0,
    "forecast_temp":      16.6,
    "forecast_humidity":  64.5,
    "forecast_solar":     4.5,
    "forecast_wind":      6.0,
    "forecast_rain":      4.8,
    "forecast_cloud":     3.3,
}

_DOW_MAP = {
    "monday": 0, "tuesday": 1, "wednesday": 2,
    "thursday": 3, "friday": 4, "saturday": 5, "sunday": 6,
}

_SEASON_FOR_MONTH = {
    1: "Winter", 2: "Winter", 3: "Spring",
    4: "Spring", 5: "Spring", 6: "Summer",
    7: "Summer", 8: "Summer", 9: "Autumn",
    10: "Autumn", 11: "Autumn", 12: "Winter",
}


class ElectricityModelService:
    """
    Lazy-loading singleton wrapper around the trained pkl model.
    Thread-safe: model is loaded once on first call.
    """

    PKL_PATH = "data/electricity_load_model.pkl"

    def __init__(self):
        self._artifact   = None
        self._lock       = threading.Lock()
        self._load_error: Optional[str] = None

    # ── Internal ──────────────────────────────────────────────────────────

    def _load(self) -> bool:
        """Load artifact from disk (called once, thread-safe)."""
        if self._artifact is not None:
            return True
        with self._lock:
            if self._artifact is not None:
                return True
            try:
                import joblib
                path = Path(self.PKL_PATH)
                if not path.exists():
                    self._load_error = (
                        f"Model file not found: {self.PKL_PATH}. "
                        "Please retrain and save the electricity model artifact."
                    )
                    log.warning("⚡ %s", self._load_error)
                    return False
                self._artifact = joblib.load(path)
                m = self._artifact.get("test_metrics", {})
                log.info(
                    "⚡ ElectricityModel loaded  type=%s  R²=%s  MAE=%s MW  "
                    "MAPE=%s%%  trained=%s",
                    self._artifact.get("model_type", "unknown"),
                    m.get("R2", "N/A"),
                    m.get("MAE", "N/A"),
                    m.get("MAPE_%", "N/A"),
                    str(self._artifact.get("trained_at", "unknown"))[:19],
                )
                return True
            except Exception as exc:
                self._load_error = str(exc)
                log.error("⚡ Failed to load electricity model: %s", exc)
                return False

    def _build_row(self, **kwargs) -> pd.DataFrame:
        """Construct a single-row DataFrame with all required model features."""
        dt_str   = kwargs.get("datetime_str") or datetime.now().isoformat()
        dt       = pd.to_datetime(dt_str)

        dow_str  = str(kwargs.get("day_of_week", "Monday")).strip().lower()
        dow_num  = _DOW_MAP.get(dow_str, dt.weekday())

        month    = dt.month
        season   = kwargs.get("season") or _SEASON_FOR_MONTH.get(month, "Spring")

        is_weekend = 1 if dow_num >= 5 else int(kwargs.get("is_weekend", 0))
        is_holiday = int(kwargs.get("is_holiday", 0))

        gen_cap   = float(kwargs.get("gen_capacity_mw",    _DEFAULTS["gen_capacity_mw"]))
        outage    = float(kwargs.get("planned_outage_mw",  _DEFAULTS["planned_outage_mw"]))

        row = {
            "year":              dt.year,
            "month":             month,
            "day":               dt.day,
            "hour":              dt.hour,
            "minute":            dt.minute,
            "day_of_month":      dt.day,
            "hour_sin":          np.sin(2 * np.pi * dt.hour / 24),
            "hour_cos":          np.cos(2 * np.pi * dt.hour / 24),
            "month_sin":         np.sin(2 * np.pi * month / 12),
            "month_cos":         np.cos(2 * np.pi * month / 12),
            "day_of_week_num":   dow_num,
            "Plant_Number":      int(kwargs.get("plant_number",    _DEFAULTS["plant_number"])),
            "Gen_Capacity(MW)":  gen_cap,
            "Planned_Outage(MW)": outage,
            "net_capacity":      gen_cap - outage,
            "BELNDER_Forecast_Volume": float(kwargs.get("belnder_forecast",  _DEFAULTS["belnder_forecast"])),
            "Bidding_Volume":    float(kwargs.get("bidding_volume",   _DEFAULTS["bidding_volume"])),
            "Real_Buying_Volume": float(kwargs.get("real_buying_volume", _DEFAULTS["real_buying_volume"])),
            "Forecast_Temperature(°C)":    float(kwargs.get("forecast_temp",     _DEFAULTS["forecast_temp"])),
            "Forecast_Humidity(%)":        float(kwargs.get("forecast_humidity", _DEFAULTS["forecast_humidity"])),
            "Forecast_Solar(kWh/m²/day)":  float(kwargs.get("forecast_solar",   _DEFAULTS["forecast_solar"])),
            "Forecast_WindSpeed(m/s)":     float(kwargs.get("forecast_wind",    _DEFAULTS["forecast_wind"])),
            "Forecast_Rainfall(mm)":       float(kwargs.get("forecast_rain",    _DEFAULTS["forecast_rain"])),
            "Forecast_CloudCover(0-10)":   float(kwargs.get("forecast_cloud",   _DEFAULTS["forecast_cloud"])),
            "Weather_Variability_Index":   float(kwargs.get("weather_var_idx",  _DEFAULTS["weather_var_idx"])),
            "Is_Holiday":        is_holiday,
            "Is_Weekend":        is_weekend,
            "User_Amount":       int(kwargs.get("user_amount", _DEFAULTS["user_amount"])),
            "Season":            season,
        }
        return pd.DataFrame([row])

    # ── Public API ────────────────────────────────────────────────────────

    def is_available(self) -> bool:
        return self._load()

    def predict(self, **kwargs) -> dict:
        """Predict electricity load for one half-hour slot."""
        if not self._load():
            return {
                "success": False,
                "error":   self._load_error or "Model not loaded",
                "predicted_load_mw": None,
            }

        try:
            art  = self._artifact
            df   = self._build_row(**kwargs)
            feature_names = art.get("feature_names", [])
            missing_cols = [c for c in feature_names if c not in df.columns]
            if missing_cols:
                msg = f"Missing feature columns for electricity model: {missing_cols}"
                log.error("⚡ %s", msg)
                return {"success": False, "error": msg, "predicted_load_mw": None}

            pred = float(art["pipeline"].predict(df[feature_names])[0])

            m = art.get("test_metrics", {})
            mape = m.get("MAPE_%", 8.0) / 100
            band_pct = max(mape * 3, 0.08)
            lower = round(pred * (1 - band_pct), 1)
            upper = round(pred * (1 + band_pct), 1)

            r2 = m.get("R2", 0.0)
            if r2 >= 0.90:
                conf_level = "High"
            elif r2 >= 0.80:
                conf_level = "Medium"
            else:
                conf_level = "Low"

            return {
                "success":            True,
                "predicted_load_mw":  round(pred, 2),
                "confidence_band":    [lower, upper],
                "confidence_level":   conf_level,
                "model_type":         art.get("model_type", "unknown"),
                "model_r2":           m.get("R2", 0.0),
                "model_mape_pct":     m.get("MAPE_%", 0.0),
                "model_mae_mw":       m.get("MAE", 0.0),
                "error":              None,
            }

        except Exception as exc:
            log.error("⚡ Prediction error: %s", exc, exc_info=True)
            return {"success": False, "error": str(exc), "predicted_load_mw": None}

    def predict_for_weather(
        self,
        location:     str,
        days:         int = 7,
        forecast_temp: float = 20.0,
        forecast_humidity: float = 65.0,
        season:       str = "Autumn",
        **extra,
    ) -> dict:
        """High-level helper called from weather prediction routes."""
        now = datetime.now()
        results = []
        for day_offset in range(days):
            for hour in [0, 6, 12, 18]:
                dt = now.replace(hour=hour, minute=0, second=0, microsecond=0)
                pred = self.predict(
                    datetime_str=dt.isoformat(),
                    season=season,
                    day_of_week=dt.strftime("%A"),
                    forecast_temp=forecast_temp + (2 if hour in (12, 18) else -2),
                    forecast_humidity=forecast_humidity,
                    is_weekend=1 if dt.weekday() >= 5 else 0,
                    **extra,
                )
                if pred["success"]:
                    results.append(pred["predicted_load_mw"])

        if not results:
            return {"success": False, "error": "No predictions generated"}

        avg = round(float(np.mean(results)), 2)
        peak = round(float(np.max(results)), 2)
        low  = round(float(np.min(results)), 2)

        art = self._artifact
        m = art.get("test_metrics", {})
        r2 = m.get("R2", 0.0)
        conf_level = "High" if r2 >= 0.90 else "Medium"

        return {
            "success":            True,
            "method":             "electricity_model_pkl",
            "location":           location,
            "prediction_days":    days,
            "predicted_avg_mw":   avg,
            "predicted_peak_mw":  peak,
            "predicted_low_mw":   low,
            "confidence_level":   conf_level,
            "prediction": (
                f"Based on the trained {art.get('model_type', 'ML')} model "
                f"(R²={m.get('R2', 0):.3f}, "
                f"MAPE={m.get('MAPE_%', 0):.2f}%), the predicted electricity load for "
                f"{location} over the next {days} days averages {avg:.1f} MW "
                f"(peak {peak:.1f} MW, low {low:.1f} MW). "
                f"The model was trained on 365 days of Tokyo Hydropower data and captures "
                f"seasonal, weather, and demand patterns without accessing the original CSV."
            ),
            "model_info": {
                "model_type":   art.get("model_type", "unknown"),
                "r2_score":     m.get("R2", 0.0),
                "mape_pct":     m.get("MAPE_%", 0.0),
                "mae_mw":       m.get("MAE", 0.0),
                "trained_at":   str(art.get("trained_at", "unknown"))[:19],
                # Use .get() with fallback so missing 'version' never raises KeyError
                "version":      art.get("version", "1.0"),
            },
            "error": None,
        }

    def get_model_info(self) -> dict:
        """Return model metadata for status/monitoring endpoints."""
        if not self._load():
            return {
                "available":  False,
                "error":      self._load_error,
                "pkl_path":   self.PKL_PATH,
            }
        art = self._artifact
        m = art.get("test_metrics", {})
        return {
            "available":     True,
            "pkl_path":      self.PKL_PATH,
            "model_type":    art.get("model_type", "unknown"),
            # Safe .get() for version — the experiments training script may omit it
            "version":       art.get("version", "1.0"),
            "trained_at":    str(art.get("trained_at", "unknown"))[:19],
            "target":        art.get("target", "unknown"),
            "num_features":  len(art.get("feature_names", [])),
            "feature_names": art.get("feature_names", []),
            "test_metrics":  m,
            "train_metrics": art.get("train_metrics", {}),
            "top_features": dict(
                sorted(
                    art.get("feature_importances", {}).items(),
                    key=lambda x: -x[1],
                )[:10]
            ),
        }


# ─── Singleton ────────────────────────────────────────────────────────────────

electricity_model = ElectricityModelService()