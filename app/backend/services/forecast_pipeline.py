# We break our multi-day electricity load forecasting process into clear, staged steps here,
# making the orchestration loop easy to test, monitor, and extend.

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, List, Optional, TYPE_CHECKING

import numpy as np

from app.backend.services.model_metrics import (
    confidence_level_for_r2,
    extract_model_metrics,
)

if TYPE_CHECKING:
    from app.backend.services.electricity_model_service import ElectricityModelService

log = logging.getLogger(__name__)


# PipelineState groups all stage outputs in one typed object.
# This separates "inputs given to __init__" from "outputs produced by each stage",
# so you can tell at a glance what each stage produces.
@dataclass
class PipelineState:
    # Stage 1 / 2 outputs
    daily_features: list = field(default_factory=list)
    results: List[float] = field(default_factory=list)
    slot_details: List[dict] = field(default_factory=list)
    hourly_series: List[dict] = field(default_factory=list)
    skipped_slots: int = 0

    # Stage 3 outputs — aggregation
    avg: float = 0.0
    peak: float = 0.0
    low: float = 0.0

    # Stage 4 outputs — model metrics
    r2: Optional[float] = None
    mape_pct: Optional[float] = None
    mae_mw: Optional[float] = None
    metrics_available: bool = False
    conf_level: str = "Low"


@dataclass
class DayWeather:
    temp: float
    humidity: float
    cloud: Optional[float]
    solar: Optional[float]
    rain: Optional[float]
    weather_code: Optional[int]
    precipitation_prob: Optional[float]


class ForecastPipeline:
    # Manages the execution lifecycle of a multi-day electricity load forecast across distinct stages.

    # Above this fraction of failed hourly slots the aggregate is not
    # representative and the forecast fails rather than reporting success.
    MAX_SKIPPED_SLOT_RATIO = 0.25

    def __init__(
        self,
        service: "ElectricityModelService",
        location: str,
        days: int = 7,
        forecast_temp: float = 20.0,
        forecast_humidity: float = 65.0,
        season: Optional[str] = None,
        **extra: Any,
    ) -> None:
        # Input params live directly on self; all stage outputs live in self._state.
        self._service = service
        self._location = location
        self._days = days
        self._forecast_temp = forecast_temp
        self._forecast_humidity = forecast_humidity
        self._season = season
        self._extra = extra

        # One place for all accumulated stage results
        self._state = PipelineState()

    #  Public entry point 

    def run(self) -> dict:
        # Runs through all forecast stages sequentially and returns the final prediction dictionary.
        log.info("Pipeline run: location=%s days=%d", self._location, self._days)
        self._resolve_daily_weather()
        self._run_prediction_loop()

        if not self._state.results:
            # Report the skip count here: this check precedes _aggregate(), so
            # its own empty-results guard never fires for a total failure.
            raise RuntimeError(
                f"Pipeline produced no prediction slots for {self._location} "
                f"({self._state.skipped_slots} slot(s) skipped)"
            )

        self._aggregate()
        self._extract_model_metrics()
        log.info(
            "Pipeline complete: avg=%.1f peak=%.1f low=%.1f slots=%d",
            self._state.avg, self._state.peak, self._state.low,
            len(self._state.results),
        )
        return self._build_response()

    #  Stage 1: Daily weather resolution 

    def _resolve_daily_weather(self) -> None:
        # Pulls out daily weather feature lists from extra keyword arguments.
        self._state.daily_features = self._extra.pop("daily_features", None) or []
        log.debug(
            "Stage 1: Daily weather features resolved, %d days available",
            len(self._state.daily_features),
        )

    #  Stage 1b: Per-day weather resolution 

    def _resolve_weather_value(self, key: str, day_source: dict, default: Any = None) -> Any:
        # Single helper for the weather priority chain — day dict first, extra kwargs second.
        if key in day_source:
            return day_source[key]
        return self._extra.get(key, default)

    def _resolve_day_weather(self, day_weather_dict: Optional[dict]) -> DayWeather:
        # Determines the exact weather conditions for a single forecast day.
        source = day_weather_dict or {}
        day_temp     = self._resolve_weather_value("forecast_temp",     source, self._forecast_temp)
        day_humidity = self._resolve_weather_value("forecast_humidity", source, self._forecast_humidity)
        day_cloud    = self._resolve_weather_value("forecast_cloud",    source)
        day_solar    = self._resolve_weather_value("forecast_solar",    source)
        day_rain     = self._resolve_weather_value("forecast_rain",     source)
        day_code     = self._resolve_weather_value("weather_code",         source)
        day_precip   = self._resolve_weather_value("precipitation_prob",   source)
        return DayWeather(
            temp=float(day_temp),
            humidity=float(day_humidity),
            cloud=float(day_cloud) if day_cloud is not None else None,
            solar=float(day_solar) if day_solar is not None else None,
            rain=float(day_rain) if day_rain is not None else None,
            weather_code=int(day_code) if day_code is not None else None,
            precipitation_prob=float(day_precip) if day_precip is not None else None,
        )

    #  Stage 1c: Per-slot kwargs builder 

    def _build_slot_kwargs(self, day_weather: DayWeather) -> dict:
        # Assembles the necessary keyword arguments to predict a single half-hour slot.
        slot_kwargs = dict(self._extra)
        if day_weather.cloud is not None:
            slot_kwargs["forecast_cloud"] = day_weather.cloud
        if day_weather.solar is not None:
            slot_kwargs["forecast_solar"] = day_weather.solar
        if day_weather.rain is not None:
            slot_kwargs["forecast_rain"] = day_weather.rain
        if day_weather.weather_code is not None:
            slot_kwargs["weather_code"] = day_weather.weather_code
        if day_weather.precipitation_prob is not None:
            slot_kwargs["precipitation_prob"] = day_weather.precipitation_prob
        return slot_kwargs

    #  Stage 2: Prediction loop 

    def _run_prediction_loop(self) -> None:
        # Loops through every hour of the forecast horizon, generating predictions and recording hourly series.
        log.debug("Stage 2: prediction loop start (%d days × 24 hours)", self._days)
        now = datetime.now()

        for day_offset in range(self._days):
            day_dt = now + timedelta(days=day_offset)

            day_features = (
                self._state.daily_features[day_offset]
                if day_offset < len(self._state.daily_features)
                and self._state.daily_features[day_offset]
                else None
            )

            day_weather = self._resolve_day_weather(day_features)
            log.debug(
                "  Day %d/%d: temp=%.1f humidity=%.1f weather=%s",
                day_offset + 1, self._days,
                day_weather.temp, day_weather.humidity, bool(day_features),
            )
            self._predict_hourly_slots(day_dt, day_weather)

    def _predict_hourly_slots(self, day_dt: datetime, day_weather: DayWeather) -> None:
        # Predicts all 24 hourly slots for a single day and appends successful outputs.
        for hour in range(24):
            dt = day_dt.replace(hour=hour, minute=0, second=0, microsecond=0)
            slot_extra = self._build_slot_kwargs(day_weather)

            # predict() raises on a bad slot (implausible value, transient DB or
            # feature error). Skip that hour instead of discarding the whole
            # multi-day forecast; _aggregate() fails if nothing survives.
            try:
                pred = self._service.predict(
                    location=self._location,
                    datetime_str=dt.isoformat(),
                    season=self._season,
                    day_of_week=dt.strftime("%A"),
                    forecast_temp=day_weather.temp,
                    forecast_humidity=day_weather.humidity,
                    is_weekend=1 if dt.weekday() >= 5 else 0,
                    **slot_extra,
                )
            except Exception as exc:
                self._state.skipped_slots += 1
                log.warning("Skipping slot %s: %s", dt.isoformat(), exc)
                continue

            if pred.get("success"):
                from ml.feature_engineering.diurnal_profile import multiplier
                mult = multiplier(hour, self._season)
                
                load_mw = pred["predicted_load_mw"] * mult
                pred["predicted_load_mw"] = round(load_mw, 2)
                
                if "uncertainty_band" in pred:
                    b = pred["uncertainty_band"]
                    b["p10"] = round(b["p10"] * mult, 2)
                    b["p50"] = round(b["p50"] * mult, 2)
                    b["p90"] = round(b["p90"] * mult, 2)
                
                features_hash = pred.get("features_hash")
                self._state.results.append(load_mw)
                self._state.slot_details.append(pred)
                self._state.hourly_series.append({
                    "datetime": dt.isoformat(),
                    "load_mw":  round(load_mw, 2),
                    "features_hash": features_hash,
                    # Consumed by the controller when reporting rows to drift
                    # monitoring; features_hash alone is not comparable.
                    "drift_features": pred.get("drift_features") or {},
                })

    #  Stage 3: Aggregation 

    def _aggregate(self) -> None:
        # Calculates average, peak, and minimum load statistics across all predicted hourly slots.
        if not self._state.results:
            # np.mean([]) is NaN, which would silently produce a "successful"
            # forecast of NaN MW.
            raise RuntimeError(
                f"No hourly slots could be predicted "
                f"({self._state.skipped_slots} slot(s) skipped)"
            )

        if self._state.skipped_slots:
            total = len(self._state.results) + self._state.skipped_slots
            skipped_ratio = self._state.skipped_slots / total
            log.warning(
                "Aggregating %d of %d slots; %d skipped (%.0f%%)",
                len(self._state.results), total, self._state.skipped_slots,
                skipped_ratio * 100,
            )
            # Aggregates over a small surviving subset are not a forecast.
            if skipped_ratio > self.MAX_SKIPPED_SLOT_RATIO:
                raise RuntimeError(
                    f"Too many hourly slots failed: {self._state.skipped_slots} "
                    f"of {total} skipped"
                )

        self._state.avg  = round(float(np.mean(self._state.results)), 2)
        self._state.peak = round(float(np.max(self._state.results)), 2)
        self._state.low  = round(float(np.min(self._state.results)), 2)
        log.debug(
            "Stage 3: aggregation avg=%.1f peak=%.1f low=%.1f n=%d",
            self._state.avg, self._state.peak, self._state.low, len(self._state.results),
        )

    #  Stage 4: Model metrics extraction 

    def _extract_model_metrics(self) -> None:
        # Pulls evaluation metrics from our loaded model artifact to determine the overall confidence score.
        log.debug("Stage 4: extracting model metrics")
        art = self._service.get_loaded_artifact()
        m = art.get("test_metrics", {}) if art else {}

        self._state.r2, self._state.mape_pct, self._state.mae_mw = extract_model_metrics(m)
        self._state.metrics_available = all(
            v is not None for v in (self._state.r2, self._state.mape_pct, self._state.mae_mw)
        )
        self._state.conf_level = confidence_level_for_r2(self._state.r2)

    #  Stage 5: Response builders 

    def _build_response(self) -> dict:
        # Packages the aggregated forecast results, quality notes, and model metadata into a final success payload.
        art = self._service.get_loaded_artifact()
        s = self._state  # short alias — avoids repeating self._state.* everywhere below

        exemplar = s.slot_details[0] if s.slot_details else {}
        model_type = (
            art.get("model_type", "unknown")
            if art
            else exemplar.get("model_type", "unknown")
        )

        prediction_text = self._build_prediction_text(model_type)

        return {
            "success":            True,
            "method":             "electricity_model_pkl",
            "location":           self._location,
            "prediction_days":    self._days,
            "predicted_avg_mw":   s.avg,
            "predicted_peak_mw":  s.peak,
            "predicted_low_mw":   s.low,
            "confidence_level":   s.conf_level,
            "prediction":         prediction_text,
            "model_info": {
                "model_type":              model_type,
                "r2_score":                float(s.r2) if isinstance(s.r2, (int, float)) else None,
                "mape_pct":                float(s.mape_pct) if isinstance(s.mape_pct, (int, float)) else None,
                "mae_mw":                  float(s.mae_mw) if isinstance(s.mae_mw, (int, float)) else None,
                "model_metrics_available": s.metrics_available,
                "metrics_status":          "available" if s.metrics_available else "unavailable",
                "trained_at":              str((art or {}).get("trained_at", "unknown"))[:19],
                "version":                 (art or {}).get("version", "1.0"),
            },
            "hourly_series": s.hourly_series,
            # Makes a partially degraded forecast distinguishable from a clean
            # one instead of hiding behind success=True.
            "slots_predicted": len(s.results),
            "slots_skipped":   s.skipped_slots,
            "degraded_mode":   s.skipped_slots > 0,
            "error":         None,
        }

    def _build_prediction_text(self, model_type: str) -> str:
        # Isolated here so _build_response stays focused on dict assembly.
        s = self._state
        if s.metrics_available:
            return (
                f"Based on the trained {model_type} model "
                f"(R\u00b2={float(s.r2):.3f}, MAPE={float(s.mape_pct):.2f}%), "
                f"the predicted electricity load for {self._location} over the next "
                f"{self._days} days averages {s.avg:.1f} MW "
                f"(peak {s.peak:.1f} MW, low {s.low:.1f} MW). "
                f"The model was trained on real TEPCO demand data and captures "
                f"seasonal, weather, and demand patterns."
            )
        return (
            f"Electricity load forecast generated for {self._location} over the next "
            f"{self._days} days "
            f"(average {s.avg:.1f} MW, peak {s.peak:.1f} MW, low {s.low:.1f} MW). "
            f"Model quality metrics are unavailable for this response."
        )
