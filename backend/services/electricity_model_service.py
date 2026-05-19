# This service acts as our primary interface for electricity load forecasting, managing
# model artifact loading and feature engineering so callers don't have to worry about the plumbing.

import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd

from backend.ml.artifact_loader import ModelArtifactLoader
from backend.ml.feature_engineering import build_features
from backend.ml.model_registry import normalize_region_slug
from backend.scripts.synthetic_weather import generate_daily_series
from backend.services.model_metrics import extract_model_metrics, confidence_level_for_r2

log = logging.getLogger(__name__)

SEASON_FOR_MONTH = {
    1: "Winter", 2: "Winter", 3: "Spring",
    4: "Spring", 5: "Spring", 6: "Summer",
    7: "Summer", 8: "Summer", 9: "Autumn",
    10: "Autumn", 11: "Autumn", 12: "Winter",
}

WEATHER_OVERRIDE_KEYS = (
    "forecast_temp",
    "forecast_humidity",
    "forecast_solar",
    "forecast_wind",
    "forecast_rain",
    "forecast_cloud",
)


# --- Response dataclasses ---

@dataclass
class ModelMetricsPayload:
    model_r2: Optional[float] = None
    model_mape_pct: Optional[float] = None
    model_mae_mw: Optional[float] = None
    model_metrics_available: bool = False
    model_metrics_status: str = "missing"
    confidence_level: str = "Low"


@dataclass
class ArtifactInfoPayload:
    model_type: str = "unknown"
    model_region: str = "Tokyo"
    model_path: Optional[str] = None


@dataclass
class UncertaintyBandPayload:
    p10: Optional[float] = None
    p50: Optional[float] = None
    p90: Optional[float] = None
    method: str = "mape_band"


@dataclass
class PredictionResponse:
    success: bool
    predicted_load_mw: Optional[float] = None
    confidence_band: Optional[List[float]] = None
    uncertainty_band: Optional[UncertaintyBandPayload] = None
    metrics: ModelMetricsPayload = field(default_factory=ModelMetricsPayload)
    artifact_info: ArtifactInfoPayload = field(default_factory=ArtifactInfoPayload)
    error: Optional[str] = None

    def to_dict(self) -> dict:
        # Translates our structured dataclass responses into standard dictionaries for API serialization.
        return asdict(self)


# Single RequestParams dataclass — consolidates all request fields and their defaults.
@dataclass
class RequestParams:
    # Temporal / location
    datetime_str: str = ""
    location: str = "Tokyo"
    day_of_week: str = ""
    season: str = ""
    is_holiday: int = 0
    is_weekend: int = -1        # -1 means auto-detect from the datetime

    # Plant simulation defaults
    plant_number: float = 5.0
    gen_capacity_mw: float = 200.0
    planned_outage_mw: float = 0.0
    belnder_forecast: float = 1076.5
    bidding_volume: float = 1056.1
    real_buying_volume: float = 1067.5
    user_amount: int = 18481
    weather_var_idx: float = 0.0

    # Weather / climatological defaults
    forecast_temp: float = 20.0
    forecast_humidity: float = 65.0
    forecast_solar: float = 4.5
    forecast_wind: float = 6.0
    forecast_rain: float = 4.8
    forecast_cloud: float = 3.3

    @classmethod
    def from_kwargs(cls, **kwargs) -> "RequestParams":
        # Single factory: pulls each field from raw kwargs, using the dataclass default if absent.
        return cls(
            datetime_str=str(kwargs.get("datetime_str") or ""),
            location=str(kwargs.get("location") or "Tokyo"),
            day_of_week=str(kwargs.get("day_of_week") or ""),
            season=str(kwargs.get("season") or ""),
            is_holiday=int(kwargs.get("is_holiday", 0)),
            is_weekend=int(kwargs.get("is_weekend", -1)),
            plant_number=float(kwargs.get("plant_number", 5.0)),
            gen_capacity_mw=float(kwargs.get("gen_capacity_mw", 200.0)),
            planned_outage_mw=float(kwargs.get("planned_outage_mw", 0.0)),
            belnder_forecast=float(kwargs.get("belnder_forecast", 1076.5)),
            bidding_volume=float(kwargs.get("bidding_volume", 1056.1)),
            real_buying_volume=float(kwargs.get("real_buying_volume", 1067.5)),
            user_amount=int(kwargs.get("user_amount", 18481)),
            weather_var_idx=float(kwargs.get("weather_var_idx", 0.0)),
            forecast_temp=float(kwargs.get("forecast_temp", 20.0)),
            forecast_humidity=float(kwargs.get("forecast_humidity", 65.0)),
            forecast_solar=float(kwargs.get("forecast_solar", 4.5)),
            forecast_wind=float(kwargs.get("forecast_wind", 6.0)),
            forecast_rain=float(kwargs.get("forecast_rain", 4.8)),
            forecast_cloud=float(kwargs.get("forecast_cloud", 3.3)),
        )


@dataclass(frozen=True)
class WeatherFeaturesPayload:
    forecast_temp: float
    forecast_humidity: float
    forecast_solar: float
    forecast_wind: float
    forecast_rain: float
    forecast_cloud: float


class ElectricityModelService:
    # A thread-safe wrapper that loads our trained machine learning model into memory
    # the first time it's needed, keeping startup fast and memory usage efficient.

    PKL_PATH = "data/electricity_model_gb.pkl"

    def __init__(self, pkl_path: Optional[str] = None):
        # Sets up our model loader, pointing it to the default pickle file unless overridden.
        self._loader = ModelArtifactLoader(pkl_path=pkl_path or self.PKL_PATH)

    # Internal helpers 

    def _build_raw_df(self, params: RequestParams) -> pd.DataFrame:
        # Builds a single-row DataFrame from a typed RequestParams object.
        dt = pd.to_datetime(params.datetime_str or datetime.now().isoformat())
        month = dt.month

        # Auto-detect weekend and day-of-week if not explicitly provided
        is_weekend = params.is_weekend if params.is_weekend >= 0 else (1 if dt.weekday() >= 5 else 0)
        day_of_week = params.day_of_week or dt.strftime("%A")
        season = params.season or SEASON_FOR_MONTH.get(month, "Spring")

        row = {
            "Datetime":                        dt,
            "Day_of_Week":                     day_of_week,
            "Plant_Area":                      params.location,
            "Plant_Number":                    params.plant_number,
            "Gen_Capacity(MW)":                params.gen_capacity_mw,
            "Planned_Outage(MW)":              params.planned_outage_mw,
            "BELNDER_Forecast_Volume":         params.belnder_forecast,
            "Bidding_Volume":                  params.bidding_volume,
            "Real_Buying_Volume":              params.real_buying_volume,
            "Forecast_Temperature(°C)":        params.forecast_temp,
            "Forecast_Humidity(%)":            params.forecast_humidity,
            "Forecast_Solar(kWh/m²/day)":      params.forecast_solar,
            "Forecast_WindSpeed(m/s)":         params.forecast_wind,
            "Forecast_Rainfall(mm)":           params.forecast_rain,
            "Forecast_CloudCover(0-10)":       params.forecast_cloud,
            "Weather_Variability_Index":       params.weather_var_idx,
            "Is_Holiday":                      params.is_holiday,
            "Is_Weekend":                      is_weekend,
            "User_Amount":                     params.user_amount,
            "Season":                          season,
        }
        return pd.DataFrame([row])

    # Weather resolution helpers 

    def _resolve_weather_features(
        self,
        day0: dict,
    ) -> WeatherFeaturesPayload:
        # Strict mean policy: weather comes from generated daily means only,
        # then falls back to baseline RequestParams defaults if daily data is absent.
        base = RequestParams()  # holds climatological defaults
        return WeatherFeaturesPayload(
            forecast_temp=float(day0.get("forecast_temp", base.forecast_temp)),
            forecast_humidity=float(day0.get("forecast_humidity", base.forecast_humidity)),
            forecast_solar=float(day0.get("forecast_solar", base.forecast_solar)),
            forecast_wind=float(day0.get("forecast_wind", base.forecast_wind)),
            forecast_rain=float(day0.get("forecast_rain", base.forecast_rain)),
            forecast_cloud=float(day0.get("forecast_cloud", base.forecast_cloud)),
        )

    def _drop_weather_overrides(self, extra: dict) -> dict:
        # Prevent runtime payload overrides from bypassing strict mean weather policy.
        cleaned: dict = {}
        for key, value in extra.items():
            if key not in WEATHER_OVERRIDE_KEYS:
                cleaned[key] = value
        return cleaned

    def _load_observability_service(self, observability_service: Any) -> Any:
        # Returns the provided service, or lazily imports the global singleton when omitted.
        if observability_service is not None:
            return observability_service
        try:
            from backend.infrastructure.ml_observability import observability
            return observability
        except Exception:
            return None

    def _assemble_extra_kwargs(
        self,
        request_data: dict,
        daily_weather: list,
        weather_features: WeatherFeaturesPayload,
        extra: dict,
    ) -> dict:
        # Merges all optional overrides into a single flat dict for the graph run.
        base = RequestParams()
        is_holiday = int(request_data.get("is_holiday", extra.get("is_holiday", 0)))
        belnder_val = float(
            request_data.get("belnder_forecast", extra.get("belnder_forecast", base.belnder_forecast))
        )
        cleaned_extra = self._drop_weather_overrides(extra)
        return {
            "is_holiday":      is_holiday,
            "belnder_forecast": belnder_val,
            "daily_features":  daily_weather,
            "forecast_temp": weather_features.forecast_temp,
            "forecast_humidity": weather_features.forecast_humidity,
            "forecast_solar": weather_features.forecast_solar,
            "forecast_wind": weather_features.forecast_wind,
            "forecast_rain": weather_features.forecast_rain,
            "forecast_cloud": weather_features.forecast_cloud,
            **cleaned_extra,
        }

    #Public API 

    def predict(self, **kwargs) -> dict:
        # Generates a load prediction for a single half-hour window.
        model_path = self._loader.pkl_path
        location = kwargs.get("location")

        if not self._loader.load():
            raise RuntimeError(
                f"Model artifact unavailable: path={model_path} location={normalize_region_slug(location)}"
            )
        art = self._loader.artifact

        try:
            params = RequestParams.from_kwargs(**kwargs)
            raw_df = self._build_raw_df(params)
            df = build_features(raw_df)

            feature_names = art.get("feature_names", [])
            missing_cols = [c for c in feature_names if c not in df.columns]
            if missing_cols:
                log.error("⚡ Missing feature columns for electricity model: %s", missing_cols)
                raise RuntimeError(
                    f"Missing required features: {missing_cols}"
                )

            pred = float(art["pipeline"].predict(df[feature_names])[0])

            metrics_payload = art.get("test_metrics", {})
            r2, mape_pct, mae_mw = extract_model_metrics(metrics_payload)
            metrics_available = all(v is not None for v in (r2, mape_pct, mae_mw))

            mape = (mape_pct if mape_pct is not None else 8.0) / 100
            band_pct = max(mape * 3, 0.08)
            lower = round(pred * (1 - band_pct), 1)
            upper = round(pred * (1 + band_pct), 1)

            res = PredictionResponse(
                success=True,
                predicted_load_mw=round(pred, 2),
                confidence_band=[lower, upper],
                uncertainty_band=UncertaintyBandPayload(
                    p10=lower,
                    p50=round(pred, 2),
                    p90=upper,
                    method="mape_band",
                ),
                metrics=ModelMetricsPayload(
                    model_r2=r2,
                    model_mape_pct=mape_pct,
                    model_mae_mw=mae_mw,
                    model_metrics_available=metrics_available,
                    model_metrics_status="available" if metrics_available else "missing",
                    confidence_level=confidence_level_for_r2(r2),
                ),
                artifact_info=ArtifactInfoPayload(
                    model_type=art.get("model_type", "unknown"),
                    model_region=art.get("region", normalize_region_slug(location)),
                    model_path=model_path,
                ),
                error=None,
            )
            return res.to_dict()

        except Exception as exc:
            log.error("⚡ Prediction error: %s", exc, exc_info=True)
            raise RuntimeError(f"Prediction runtime exception: {exc}") from exc

    def predict_for_weather_orchestrated(
        self,
        location: str,
        days: int = 7,
        forecast_temp: Optional[float] = None,
        forecast_humidity: Optional[float] = None,
        season: Optional[str] = None,
        observability_service: Any = None,
        request_data: Optional[Dict[str, Any]] = None,
        **extra,
    ) -> dict:
        # Orchestrates multi-day forecasting via LangGraph.
        log.info(
            "⚡ predict_for_weather_orchestrated location=%s days=%d temp=%s humidity=%s",
            location, days, forecast_temp, forecast_humidity,
        )
        req = request_data or {}

        # Step 1: resolve daily weather series
        daily_weather = extra.pop("daily_features", None) or generate_daily_series(days=days)
        day0 = daily_weather[0] if daily_weather else {}

        # Step 2: resolve strict-mean weather features from generated daily means
        weather_features = self._resolve_weather_features(day0)

        # Step 3: ensure we have an observability service (lazy singleton lookup)
        obs = self._load_observability_service(observability_service)

        # Step 4: assemble all optional kwargs for the graph
        extra_kwargs = self._assemble_extra_kwargs(req, daily_weather, weather_features, extra)

        # Step 5: run the LangGraph orchestration
        try:
            from backend.services.forecast_orchestration_graph import ForecastOrchestrationGraph

            graph = ForecastOrchestrationGraph(service=self, observability_service=obs)
            state = graph.run(
                location=location,
                days=days,
                forecast_temp=weather_features.forecast_temp,
                forecast_humidity=weather_features.forecast_humidity,
                season=season or req.get("season"),
                extra_kwargs=extra_kwargs,
            )
            response = state.get("pipeline_response") if isinstance(state, dict) else None
            if isinstance(response, dict):
                return response

        except RuntimeError as exc:
            if "LangGraph is required" in str(exc):
                log.error("⚡ Orchestrated forecast hard-failed: %s", exc)
                raise

        raise RuntimeError("LangGraph orchestration failed irrecoverably")

    def get_model_info(self) -> dict:
        # Returns model metadata for status/monitoring endpoints.
        return self._loader.get_model_info()
