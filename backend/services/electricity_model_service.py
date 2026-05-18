# This service acts as our primary interface for electricity load forecasting, managing
# model artifact loading and feature engineering so callers don't have to worry about the plumbing.

import logging
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd

from backend.ml.artifact_loader import ModelArtifactLoader
from backend.ml.feature_engineering import build_features
from backend.ml.model_registry import normalize_region_slug
from backend.scripts.synthetic_weather import generate_daily_series
from backend.services.model_metrics import extract_model_metrics, confidence_level_for_r2, DegradationReason

log = logging.getLogger(__name__)

SEASON_FOR_MONTH = {
    1: "Winter", 2: "Winter", 3: "Spring",
    4: "Spring", 5: "Spring", 6: "Summer",
    7: "Summer", 8: "Summer", 9: "Autumn",
    10: "Autumn", 11: "Autumn", 12: "Winter",
}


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
    degraded_mode: bool = False
    degraded_reasons: List[str] = field(default_factory=list)
    error: Optional[str] = None

    def to_dict(self) -> dict:
        # Translates our structured dataclass responses into standard dictionaries for API serialization.
        from dataclasses import asdict
        return asdict(self)


# default values for the features if not provided by the user
@dataclass(frozen=True)
class PlantSimulationConfig:
    gen_capacity_mw: float = 200.0
    planned_outage_mw: float = 0.0
    plant_number: float = 5.0
    belnder_forecast: float = 1076.5
    bidding_volume: float = 1056.1
    real_buying_volume: float = 1067.5
    user_amount: int = 18481
    weather_var_idx: float = 0.0


@dataclass(frozen=True)
class ClimatologicalBaseline:
    forecast_temp: float = 20.0
    forecast_humidity: float = 65.0
    forecast_solar: float = 4.5
    forecast_wind: float = 6.0
    forecast_rain: float = 4.8
    forecast_cloud: float = 3.3


class ElectricityModelService:
    # A thread-safe wrapper that loads our trained machine learning model into memory
    # the first time it's needed, keeping startup fast and memory usage efficient.

    PKL_PATH = "data/electricity_model_gb.pkl"

    def __init__(self, pkl_path: Optional[str] = None):
        # Sets up our model loader, pointing it to the default pickle file unless overridden.
        self._loader = ModelArtifactLoader(pkl_path=pkl_path or self.PKL_PATH)

    
    # Internal functions 
    def _build_raw_df(self, **kwargs) -> pd.DataFrame:
        # Assembles a single-row DataFrame from raw request parameters to feed into our feature engineering pipeline,
        # gets the datetime string from the request and converts it to a datetime object
        dt_str = kwargs.get("datetime_str") or datetime.now().isoformat()
        dt = pd.to_datetime(dt_str)
        month = dt.month
        # default values for the features if not provided by the user
        cfg = PlantSimulationConfig()
        base = ClimatologicalBaseline()
        # Builds dataframe row by row in format expected by the model as list of feature
        row = {
            "Datetime": dt,
            "Day_of_Week": kwargs.get("day_of_week", dt.strftime("%A")),
            "Plant_Area": kwargs.get("location", "Tokyo"),
            "Plant_Number": float(kwargs.get("plant_number", cfg.plant_number)),
            "Gen_Capacity(MW)": float(kwargs.get("gen_capacity_mw", cfg.gen_capacity_mw)),
            "Planned_Outage(MW)": float(kwargs.get("planned_outage_mw", cfg.planned_outage_mw)),
            "BELNDER_Forecast_Volume": float(kwargs.get("belnder_forecast", cfg.belnder_forecast)),
            "Bidding_Volume": float(kwargs.get("bidding_volume", cfg.bidding_volume)),
            "Real_Buying_Volume": float(kwargs.get("real_buying_volume", cfg.real_buying_volume)),
            "Forecast_Temperature(°C)": float(kwargs.get("forecast_temp", base.forecast_temp)),
            "Forecast_Humidity(%)": float(kwargs.get("forecast_humidity", base.forecast_humidity)),
            "Forecast_Solar(kWh/m²/day)": float(kwargs.get("forecast_solar", base.forecast_solar)),
            "Forecast_WindSpeed(m/s)": float(kwargs.get("forecast_wind", base.forecast_wind)),
            "Forecast_Rainfall(mm)": float(kwargs.get("forecast_rain", base.forecast_rain)),
            "Forecast_CloudCover(0-10)": float(kwargs.get("forecast_cloud", base.forecast_cloud)),
            "Weather_Variability_Index": float(kwargs.get("weather_var_idx", cfg.weather_var_idx)),
            "Is_Holiday": int(kwargs.get("is_holiday", 0)),
            "Is_Weekend": int(kwargs.get("is_weekend", 1 if dt.weekday() >= 5 else 0)),
            "User_Amount": int(kwargs.get("user_amount", cfg.user_amount)),
            "Season": kwargs.get("season") or SEASON_FOR_MONTH.get(month, "Spring"),
        }
        return pd.DataFrame([row])
    # builds degraded response
    def _build_degraded_response(self, reason: str, model_path: str, **kwargs) -> dict:
        # Builds a clean, standardized error payload when our model artifact isn't available to make predictions.
        log.warning("⚡ Degraded response: reason=%s model_path=%s", reason, model_path)
        res = PredictionResponse(
            success=False,
            error=reason,
            degraded_mode=True,
            degraded_reasons=[reason],
            metrics=ModelMetricsPayload(
                model_metrics_available=False,
                model_metrics_status="degraded_unavailable"
            ),
            artifact_info=ArtifactInfoPayload(
                model_path=model_path,
                model_region=normalize_region_slug(kwargs.get("location"))
            )
        )
        return res.to_dict()

    # Public API 
    #predicts electricity load
    def predict(self, **kwargs) -> dict:
        # Generates a load prediction for a single half-hour window, handling feature hydration and fallback checks.
        model_path = self._loader.pkl_path
        #loads the model if not already loaded
        if not self._loader.load():
            return self._build_degraded_response(
                reason=DegradationReason.ARTIFACT_UNAVAILABLE.value,
                model_path=model_path,
                **kwargs,
            )
        art = self._loader.artifact

        try:
            # Build 1-row DataFrame and extract features
            raw_df = self._build_raw_df(**kwargs)
            df = build_features(raw_df)
            
            feature_names = art.get("feature_names", [])
            #missing features
            missing_cols = [c for c in feature_names if c not in df.columns]
            # checks if any features are missing
            if missing_cols:
                msg = f"Missing feature columns for electricity model: {missing_cols}"
                log.error("⚡ %s", msg)
                return self._build_degraded_response(
                    reason=DegradationReason.MISSING_FEATURES.value,
                    model_path=model_path,
                    **kwargs,
                )

            # Predict
            pred = float(art["pipeline"].predict(df[feature_names])[0])

            # Extract metrics and compute confidence bands
            metrics_payload = art.get("test_metrics", {})
            r2, mape_pct, mae_mw = extract_model_metrics(metrics_payload)
            metrics_available = all(v is not None for v in (r2, mape_pct, mae_mw))

            mape = (mape_pct if mape_pct is not None else 8.0) / 100
            band_pct = max(mape * 3, 0.08)
            lower = round(pred * (1 - band_pct), 1)
            upper = round(pred * (1 + band_pct), 1)
            # returns the prediction in a dictionary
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
                    model_region=art.get("region", normalize_region_slug(kwargs.get("location"))),
                    model_path=model_path,
                ),
                degraded_mode=False,
                degraded_reasons=[],
                error=None,
            )
            return res.to_dict()
        # catches any exceptions
        except Exception as exc:
            log.error("⚡ Prediction error: %s", exc, exc_info=True)
            return self._build_degraded_response(
                reason=DegradationReason.RUNTIME_EXCEPTION.value,
                model_path=model_path,
                **kwargs,
            )
    # predicts for weather orchestrated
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
        # Triggers our LangGraph orchestration workflow to handle multi-day electricity load forecasting securely.
        log.info(
            "⚡ predict_for_weather_orchestrated location=%s days=%d temp=%s humidity=%s",
            location,
            days,
            forecast_temp,
            forecast_humidity,
        )
        req = request_data or {}

        # 1. Resolve daily weather series
        daily_weather = extra.pop('daily_features', None)
        if not daily_weather:
            daily_weather = generate_daily_series(days=days)
        day0 = daily_weather[0] if daily_weather else {}

        # 2. Build weather features: user override → synthetic → hardcoded default
        weather_features = {}
        base = ClimatologicalBaseline()
        base_dict = asdict(base)
        for key, default_val in base_dict.items():
            if req.get(key) is not None:
                val = req[key]
            elif key == 'forecast_temp' and forecast_temp is not None:
                val = forecast_temp
            elif key == 'forecast_humidity' and forecast_humidity is not None:
                val = forecast_humidity
            elif key in day0:
                val = day0[key]
            else:
                val = default_val
            weather_features[key] = float(val)

        # 3. Load observability service if not provided
        if observability_service is None:
            try:
                from backend.infrastructure.ml_observability import observability as observability_service
            except Exception:
                pass

        # 4. Assemble extra kwargs
        season_val = season or req.get('season')
        is_holiday = int(req.get('is_holiday', extra.get('is_holiday', 0)))
        cfg = PlantSimulationConfig()
        belnder_val = float(req.get('belnder_forecast', extra.get('belnder_forecast', cfg.belnder_forecast)))

        extra_kwargs = {
            'is_holiday': is_holiday,
            'belnder_forecast': belnder_val,
            'daily_features': daily_weather,
            **weather_features,
            **extra,
        }
        # builds the graph
        try:
            from backend.services.forecast_orchestration_graph import ForecastOrchestrationGraph

            graph = ForecastOrchestrationGraph(
                service=self,
                observability_service=observability_service,
            )
            state = graph.run(
                location=location,
                days=days,
                forecast_temp=weather_features['forecast_temp'],
                forecast_humidity=weather_features['forecast_humidity'],
                season=season_val,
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

        
        # returns model info
    def get_model_info(self) -> dict:
        """Return model metadata for status/monitoring endpoints."""
        return self._loader.get_model_info()

