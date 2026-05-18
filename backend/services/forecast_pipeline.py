# We break our multi-day electricity load forecasting process into clear, staged steps here,
# making the orchestration loop easy to test, monitor, and extend.

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any, List, Optional, TYPE_CHECKING

import numpy as np

from backend.services.model_metrics import (
    confidence_level_for_r2,
    extract_model_metrics,
    DegradationReason,
)

if TYPE_CHECKING:
    from backend.services.electricity_model_service import ElectricityModelService

log = logging.getLogger(__name__)


def _interpolate_hourly_temp(hour: int, temp_min: float, temp_max: float) -> float:
    phase = 2 * np.pi * ((hour - 5) % 24) / 24.0
    mid = (temp_min + temp_max) / 2.0
    amp = (temp_max - temp_min) / 2.0
    return float(mid - amp * np.cos(phase))

# Degraded reasons that indicate model failure (not just data-quality notes)
_HARD_DEGRADED = {
    DegradationReason.ARTIFACT_UNAVAILABLE.value,
    DegradationReason.MISSING_FEATURES.value,
    DegradationReason.RUNTIME_EXCEPTION.value,
}


class ForecastPipeline:
    # Manages the execution lifecycle of a multi-day electricity load forecast across distinct stages.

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
        # Sets up baseline inputs and prepares empty accumulators for our pipeline stages.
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

        # Daily weather features (set by _resolve_daily_weather)
        self._daily_features: list = []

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

    # Public entry point

    def run(self) -> dict:
        # Runs through all forecast stages sequentially and returns the final prediction dictionary.
        log.info("Pipeline run: location=%s days=%d", self._location, self._days)
        self._resolve_daily_weather()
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

    # Stage 1: Daily weather resolution

    def _resolve_daily_weather(self) -> None:
        # Pulls out daily weather feature lists from extra keyword arguments.
        self._daily_features = self._extra.pop("daily_features", None) or []
        log.debug("Stage 1: Daily weather features resolved, %d days available", len(self._daily_features))

    # Stage 1b: Per-day weather resolution

    def _resolve_day_weather(
        self, _day_offset: int, day_weather_dict: Optional[dict]
    ) -> dict:
        # Determines the exact weather conditions for a single forecast day, handling fallbacks cleanly.
        ft = self._forecast_temp
        fh = self._forecast_humidity

        source = day_weather_dict or {}
        day_temp = source.get("forecast_temp", ft)
        day_humidity = source.get("forecast_humidity", fh)

        day_cloud = source.get("forecast_cloud", self._extra.get("forecast_cloud"))
        day_solar = source.get("forecast_solar", self._extra.get("forecast_solar"))
        day_rain = source.get("forecast_rain", self._extra.get("forecast_rain"))

        temp_min = source.get("_temp_min", day_temp - 4.0)
        temp_max = source.get("_temp_max", day_temp + 4.0)

        return {
            "temp": day_temp,
            "humidity": day_humidity,
            "cloud": day_cloud,
            "solar": day_solar,
            "rain": day_rain,
            "temp_min": temp_min,
            "temp_max": temp_max,
        }

    # Stage 1c: Per-slot kwargs builder

    def _build_slot_kwargs(self, day_weather: dict) -> dict:
        # Assembles the necessary keyword arguments to predict a single half-hour slot.
        return {
            **self._extra,
            **{f"forecast_{k}": day_weather[k] for k in ('cloud', 'solar', 'rain') if day_weather[k] is not None}
        }

    # Stage 2: Prediction loop

    def _run_prediction_loop(self) -> None:
        # Loops through every hour of the forecast horizon, generating predictions and recording hourly series.
        log.debug("Stage 2: prediction loop start (%d days × 24 hours)", self._days)
        now = datetime.now()

        for day_offset in range(self._days):
            day_dt = now + timedelta(days=day_offset)

            day_features = (
                self._daily_features[day_offset]
                if day_offset < len(self._daily_features)
                and self._daily_features[day_offset]
                else None
            )

            day_weather = self._resolve_day_weather(day_offset, day_features)
            log.debug("  Day %d/%d: temp=%.1f humidity=%.1f weather=%s",
                       day_offset + 1, self._days, day_weather["temp"], day_weather["humidity"], bool(day_features))

            for hour in range(24):
                dt = day_dt.replace(hour=hour, minute=0, second=0, microsecond=0)

                hourly_temp = _interpolate_hourly_temp(
                    hour, day_weather["temp_min"], day_weather["temp_max"]
                )

                slot_extra = self._build_slot_kwargs(day_weather)

                pred = self._service.predict(
                    location=self._location,
                    datetime_str=dt.isoformat(),
                    season=self._season,
                    day_of_week=dt.strftime("%A"),
                    forecast_temp=hourly_temp,
                    forecast_humidity=day_weather["humidity"],
                    is_weekend=1 if dt.weekday() >= 5 else 0,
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

    # Stage 3: Aggregation

    def _aggregate(self) -> None:
        # Calculates average, peak, and minimum load statistics across all predicted hourly slots.
        self._avg = round(float(np.mean(self._results)), 2)
        self._peak = round(float(np.max(self._results)), 2)
        self._low = round(float(np.min(self._results)), 2)
        log.debug("Stage 3: aggregation avg=%.1f peak=%.1f low=%.1f n=%d", self._avg, self._peak, self._low, len(self._results))

    # Stage 4: Model metrics extraction

    def _extract_model_metrics(self) -> None:
        # Pulls evaluation metrics from our loaded model artifact to determine the overall confidence score.
        log.debug("Stage 4: extracting model metrics")
        art = self._service._loader.artifact
        m = art.get("test_metrics", {}) if art else {}

        self._r2, self._mape_pct, self._mae_mw = extract_model_metrics(m)
        self._metrics_available = all(v is not None for v in (self._r2, self._mape_pct, self._mae_mw))
        self._conf_level = confidence_level_for_r2(self._r2)

    # Stage 5: Degradation classification

    def _classify_degradation(self) -> None:
        # Categorizes any prediction fallback warnings into hard degradation failures versus soft informational notes.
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

    # Stage 6: Response builders

    def _build_empty_response(self) -> dict:
        # Generates a standardized error response if none of our hourly prediction slots succeeded.
        log.error("Pipeline empty response — no slots succeeded for %s", self._location)
        return {
            "success": False,
            "error": "No predictions generated",
            "degraded_mode": True,
            "degraded_reasons": ["no_prediction_slots_succeeded"],
        }

    def _build_response(self) -> dict:
        # Packages the aggregated forecast results, quality notes, and model metadata into a final success payload.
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
                f"The model was trained on real TEPCO demand data and captures "
                f"seasonal, weather, and demand patterns."
            )
        else:
            prediction_text = (
                f"Electricity load forecast generated for {self._location} over the next "
                f"{self._days} days "
                f"(average {self._avg:.1f} MW, peak {self._peak:.1f} MW, low {self._low:.1f} MW). "
                f"Model quality metrics are unavailable for this response because degraded "
                f"model conditions were detected."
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
