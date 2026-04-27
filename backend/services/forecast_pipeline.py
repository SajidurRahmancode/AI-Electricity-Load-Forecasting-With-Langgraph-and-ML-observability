"""
backend/forecast_pipeline.py
============================
Staged forecast pipeline extracted from ElectricityModelService.predict_for_weather().

Each stage is an independently testable method, making the multi-day
forecast loop easier to reason about and extend.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any, List, Optional, TYPE_CHECKING

import numpy as np

from backend.ml.electricity_feature_rows import interpolate_hourly_temp as _interpolate_hourly_temp

if TYPE_CHECKING:
    from backend.services.electricity_model_service import ElectricityModelService

log = logging.getLogger(__name__)

from backend.ml.electricity_feature_rows import DEFAULTS as _ALL_DEFAULTS

# Fallback values injected when a slot prediction fails
_DEFAULTS = {
    "belnder_forecast": _ALL_DEFAULTS["belnder_forecast"],
}

# Degraded reasons that indicate model failure (not just data-quality notes)
_HARD_DEGRADED = {
    "model_artifact_unavailable",
    "missing_required_features",
    "runtime_prediction_exception",
}


class ForecastPipeline:
    """Multi-day electricity load forecast with clear stage separation.

    Stages (executed by ``run()``):
    1. ``_resolve_jma_weather``   — extract per-day JMA features from extras
    2. ``_run_prediction_loop``   — day × hour loop calling service.predict()
    3. ``_aggregate``             — avg / peak / low from hourly results
    4. ``_extract_model_metrics`` — R², MAPE, MAE, confidence level
    5. ``_classify_degradation``  — hard vs soft degraded reasons
    6. ``_build_response``        — final response dict
    """

    def __init__(
        self,
        service: ElectricityModelService,
        location: str,
        days: int = 7,
        forecast_temp: float = 20.0,
        forecast_humidity: float = 65.0,
        season: Optional[str] = None,
        **extra: Any,
    ) -> None:
        """Initialize pipeline inputs; accumulators are populated by stage methods."""
        self._service = service
        self._location = location
        self._days = days
        self._forecast_temp = forecast_temp
        self._forecast_humidity = forecast_humidity
        self._season = season
        self._extra = extra

        # Accumulators (populated by stages)
        self._results: List[float] = []
        self._slot_details: List[dict] = []
        self._hourly_series: List[dict] = []
        self._predicted_buffer: List[float] = []

        # JMA daily features (set by _resolve_jma_weather)
        self._jma_daily_features: list = []

        # Aggregation results (set by _aggregate)
        self._avg: float = 0.0
        self._peak: float = 0.0
        self._low: float = 0.0

        # Model metrics (set by _extract_model_metrics)
        self._r2: Optional[float] = None
        self._mape_pct: Optional[float] = None
        self._mae_mw: Optional[float] = None
        self._metrics_available: bool = False
        self._conf_level: str = "Low"

        # Degradation classification (set by _classify_degradation)
        self._degraded_mode: bool = False
        self._degraded_reasons: List[str] = []
        self._data_quality_notes: List[str] = []

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def run(self) -> dict:
        """Execute all pipeline stages and return the response dict."""
        log.info("Pipeline run: location=%s days=%d", self._location, self._days)
        self._resolve_jma_weather()
        self._run_prediction_loop()

        if not self._results:
            log.warning("Pipeline produced no results for %s", self._location)
            return self._build_empty_response()

        self._aggregate()
        self._extract_model_metrics()
        self._classify_degradation()
        log.info("Pipeline complete: avg=%.1f peak=%.1f low=%.1f slots=%d degraded=%s",
                 self._avg, self._peak, self._low, len(self._results), self._degraded_mode)
        return self._build_response()

    # ------------------------------------------------------------------
    # Stage 1: JMA weather resolution
    # ------------------------------------------------------------------

    def _resolve_jma_weather(self) -> None:
        """Pop JMA daily feature list from extras and init bootstrap buffer."""
        self._jma_daily_features = self._extra.pop("jma_daily_features", None) or []
        self._predicted_buffer = []
        log.debug("Stage 1: JMA daily features resolved, %d days available", len(self._jma_daily_features))

    # ------------------------------------------------------------------
    # Stage 1b: Per-day weather resolution
    # ------------------------------------------------------------------

    def _resolve_day_weather(
        self, day_offset: int, day_jma: Optional[dict]
    ) -> dict:
        """Resolve effective weather parameters for a single forecast day.

        Returns a dict with keys: temp, humidity, cloud, solar, rain, temp_min, temp_max.
        """
        ft = self._forecast_temp
        fh = self._forecast_humidity

        day_temp = day_jma.get("forecast_temp", ft) if day_jma else ft
        day_humidity = day_jma.get("forecast_humidity", fh) if day_jma else fh
        day_cloud = (
            day_jma.get("forecast_cloud", self._extra.get("forecast_cloud"))
            if day_jma
            else self._extra.get("forecast_cloud")
        )
        day_solar = (
            day_jma.get("forecast_solar", self._extra.get("forecast_solar"))
            if day_jma
            else self._extra.get("forecast_solar")
        )
        day_rain = (
            day_jma.get("forecast_rain", self._extra.get("forecast_rain"))
            if day_jma
            else self._extra.get("forecast_rain")
        )

        temp_min = day_jma.get("_temp_min", day_temp - 4.0) if day_jma else day_temp - 4.0
        temp_max = day_jma.get("_temp_max", day_temp + 4.0) if day_jma else day_temp + 4.0

        return {
            "temp": day_temp,
            "humidity": day_humidity,
            "cloud": day_cloud,
            "solar": day_solar,
            "rain": day_rain,
            "temp_min": temp_min,
            "temp_max": temp_max,
        }

    # ------------------------------------------------------------------
    # Stage 1c: Per-slot kwargs builder
    # ------------------------------------------------------------------

    def _build_slot_kwargs(self, day_weather: dict) -> dict:
        """Build keyword arguments for a single prediction slot.

        Layers JMA daily weather over caller extras and injects bootstrap
        lag values from the predicted buffer.
        """
        slot_extra = dict(self._extra)

        if day_weather["cloud"] is not None:
            slot_extra["forecast_cloud"] = day_weather["cloud"]
        if day_weather["solar"] is not None:
            slot_extra["forecast_solar"] = day_weather["solar"]
        if day_weather["rain"] is not None:
            slot_extra["forecast_rain"] = day_weather["rain"]

        # Self-bootstrap: inject previous predictions as surrogate lags
        n = len(self._predicted_buffer)
        if n >= 1:
            slot_extra.setdefault("real_used_volume_lag_1h", self._predicted_buffer[-1])
        if n >= 2:
            slot_extra.setdefault("real_used_volume_lag_2h", self._predicted_buffer[-2])
        if n >= 4:
            slot_extra.setdefault("real_used_volume_lag_4h", self._predicted_buffer[-4])
        if n >= 12:
            slot_extra.setdefault("real_used_volume_lag_12h", self._predicted_buffer[-12])
        if n >= 24:
            slot_extra.setdefault("real_used_volume_lag_24h", self._predicted_buffer[-24])
        if n >= 48:
            slot_extra.setdefault("real_used_volume_lag_48h", self._predicted_buffer[-48])
        if n >= 168:
            slot_extra.setdefault("real_used_volume_lag_7d", self._predicted_buffer[-168])

        return slot_extra

    # ------------------------------------------------------------------
    # Stage 2: Prediction loop
    # ------------------------------------------------------------------

    def _run_prediction_loop(self) -> None:
        """Run the day × hour prediction loop, populating accumulators."""
        log.debug("Stage 2: prediction loop start (%d days × 24 hours)", self._days)
        now = datetime.now()

        for day_offset in range(self._days):
            day_dt = now + timedelta(days=day_offset)

            day_jma = (
                self._jma_daily_features[day_offset]
                if day_offset < len(self._jma_daily_features)
                and self._jma_daily_features[day_offset]
                else None
            )

            day_weather = self._resolve_day_weather(day_offset, day_jma)
            log.debug("  Day %d/%d: temp=%.1f humidity=%.1f jma=%s",
                       day_offset + 1, self._days, day_weather["temp"], day_weather["humidity"], bool(day_jma))

            for hour in range(24):
                dt = day_dt.replace(hour=hour, minute=0, second=0, microsecond=0)

                hourly_temp = _interpolate_hourly_temp(
                    hour, day_weather["temp_min"], day_weather["temp_max"]
                )

                slot_extra = self._build_slot_kwargs(day_weather)

                slot_horizon_hours = day_offset * 24 + hour + 1

                pred = self._service.predict(
                    location=self._location,
                    datetime_str=dt.isoformat(),
                    season=self._season,
                    day_of_week=dt.strftime("%A"),
                    forecast_temp=hourly_temp,
                    forecast_humidity=day_weather["humidity"],
                    is_weekend=1 if dt.weekday() >= 5 else 0,
                    horizon_hours=slot_horizon_hours,
                    **slot_extra,
                )

                if pred["success"]:
                    load_mw = pred["predicted_load_mw"]
                    self._results.append(load_mw)
                    self._slot_details.append(pred)
                    self._hourly_series.append({
                        "datetime": dt.isoformat(),
                        "load_mw": round(load_mw, 2),
                    })
                    self._predicted_buffer.append(load_mw)
                else:
                    self._predicted_buffer.append(
                        float(self._extra.get(
                            "belnder_forecast",
                            _DEFAULTS["belnder_forecast"],
                        ))
                    )

    # ------------------------------------------------------------------
    # Stage 3: Aggregation
    # ------------------------------------------------------------------

    def _aggregate(self) -> None:
        """Compute summary statistics from hourly prediction results."""
        self._avg = round(float(np.mean(self._results)), 2)
        self._peak = round(float(np.max(self._results)), 2)
        self._low = round(float(np.min(self._results)), 2)
        log.debug("Stage 3: aggregation avg=%.1f peak=%.1f low=%.1f n=%d", self._avg, self._peak, self._low, len(self._results))

    # ------------------------------------------------------------------
    # Stage 4: Model metrics extraction
    # ------------------------------------------------------------------

    def _extract_model_metrics(self) -> None:
        """Read test metrics from the model artifact and set confidence level."""
        log.debug("Stage 4: extracting model metrics")
        art = self._service._loader.artifact
        m = art.get("test_metrics", {}) if art else {}

        self._r2 = m.get("R2") if isinstance(m, dict) else None
        self._mape_pct = m.get("MAPE_%") if isinstance(m, dict) else None
        self._mae_mw = m.get("MAE") if isinstance(m, dict) else None

        self._metrics_available = all(
            isinstance(metric, (int, float))
            for metric in (self._r2, self._mape_pct, self._mae_mw)
        )

        if isinstance(self._r2, (int, float)) and self._r2 >= 0.90:
            self._conf_level = "High"
        elif isinstance(self._r2, (int, float)) and self._r2 >= 0.80:
            self._conf_level = "Medium"
        else:
            self._conf_level = "Low"

    # ------------------------------------------------------------------
    # Stage 5: Degradation classification
    # ------------------------------------------------------------------

    def _classify_degradation(self) -> None:
        """Split slot degraded reasons into hard (model broken) vs soft (informational)."""
        log.debug("Stage 5: classifying degradation")
        all_degraded_reasons = sorted(
            {
                reason
                for item in self._slot_details
                for reason in (item.get("degraded_reasons") or [])
            }
        )

        hard_reasons = [r for r in all_degraded_reasons if r in _HARD_DEGRADED]
        soft_reasons = [r for r in all_degraded_reasons if r not in _HARD_DEGRADED]

        self._degraded_mode = len(hard_reasons) > 0
        self._degraded_reasons = hard_reasons if self._degraded_mode else []
        self._data_quality_notes = soft_reasons
        if self._degraded_mode:
            log.warning("Pipeline degraded: hard_reasons=%s", hard_reasons)
        elif soft_reasons:
            log.debug("Pipeline quality notes: %s", soft_reasons)

    # ------------------------------------------------------------------
    # Stage 6: Response builders
    # ------------------------------------------------------------------

    def _build_empty_response(self) -> dict:
        """Return failure response when no prediction slots succeeded."""
        log.error("Pipeline empty response — no slots succeeded for %s", self._location)
        return {
            "success": False,
            "error": "No predictions generated",
            "degraded_mode": True,
            "degraded_reasons": ["no_prediction_slots_succeeded"],
        }

    def _build_response(self) -> dict:
        """Assemble the final success response dict."""
        art = self._service._loader.artifact

        exemplar = self._slot_details[0] if self._slot_details else {}
        model_type = (
            art.get("model_type", "unknown")
            if art
            else exemplar.get("model_type", "heuristic_fallback")
        )

        if self._degraded_mode and not art:
            self._conf_level = "Low"

        if self._metrics_available and not self._degraded_mode:
            prediction_text = (
                f"Based on the trained {(art or {}).get('model_type', 'ML')} model "
                f"(R\u00b2={float(self._r2):.3f}, "
                f"MAPE={float(self._mape_pct):.2f}%), the predicted electricity load for "
                f"{self._location} over the next {self._days} days averages {self._avg:.1f} MW "
                f"(peak {self._peak:.1f} MW, low {self._low:.1f} MW). "
                f"The model was trained on 365 days of Tokyo Hydropower data and captures "
                f"seasonal, weather, and demand patterns without accessing the original CSV."
            )
        else:
            prediction_text = (
                f"Electricity load forecast generated for {self._location} over the next "
                f"{self._days} days "
                f"(average {self._avg:.1f} MW, peak {self._peak:.1f} MW, low {self._low:.1f} MW). "
                f"Model quality metrics are unavailable for this response because fallback/degraded "
                f"execution path was used."
            )

        return {
            "success":            True,
            "method":             "electricity_model_pkl",
            "location":           self._location,
            "prediction_days":    self._days,
            "predicted_avg_mw":   self._avg,
            "predicted_peak_mw":  self._peak,
            "predicted_low_mw":   self._low,
            "confidence_level":   self._conf_level,
            "prediction":         prediction_text,
            "degraded_mode":      self._degraded_mode,
            "degraded_reasons":   self._degraded_reasons,
            "data_quality_notes": self._data_quality_notes,
            "model_info": {
                "model_type":   model_type,
                "r2_score":     float(self._r2) if isinstance(self._r2, (int, float)) else None,
                "mape_pct":     float(self._mape_pct) if isinstance(self._mape_pct, (int, float)) else None,
                "mae_mw":       float(self._mae_mw) if isinstance(self._mae_mw, (int, float)) else None,
                "model_metrics_available": self._metrics_available and not self._degraded_mode,
                "metrics_status": (
                    "available"
                    if (self._metrics_available and not self._degraded_mode)
                    else "unavailable"
                ),
                "trained_at":   str((art or {}).get("trained_at", "unknown"))[:19],
                "version":      (art or {}).get("version", "1.0"),
            },
            "hourly_series": self._hourly_series,
            "error": None,
        }
