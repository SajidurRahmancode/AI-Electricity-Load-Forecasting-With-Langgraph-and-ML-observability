# This service acts as our primary interface for electricity load forecasting, managing
# model artifact loading and feature engineering so callers don't have to worry about the plumbing.

import logging
from bisect import bisect_right
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, Optional

import pandas as pd

from ml.models.artifact_loader import ModelArtifactLoader
from ml.models.model_registry import SERVING_MODEL_PATH
from ml.feature_engineering.feature_engineering import build_features
from app.backend.scripts.synthetic_weather import generate_daily_series
from app.backend.services.model_metrics import extract_model_metrics, confidence_level_for_r2

log = logging.getLogger(__name__)

SEASON_FOR_MONTH = {
    1: "Winter", 2: "Winter", 3: "Spring",
    4: "Spring", 5: "Spring", 6: "Summer",
    7: "Summer", 8: "Summer", 9: "Autumn",
    10: "Autumn", 11: "Autumn", 12: "Winter",
}

# Features reported to drift monitoring. Deliberately excludes cyclical and
# calendar features (hour_sin/cos, month_sin/cos, Is_Weekend, ...): their mean
# is near-constant once aggregated over whole days, and compute_region_drift
# averages the per-feature scores unweighted, so including them would dilute
# the signal toward zero and mask real drift in the features that do move.
DRIFT_FEATURE_COLUMNS = (
    "Forecast_Temperature(°C)",
    "Forecast_Humidity(%)",
    "Forecast_CloudCover(0-10)",
    "lag_24h_load",
    "lag_168h_load",
)

WEATHER_OVERRIDE_KEYS = (
    "forecast_temp",
    "forecast_humidity",
    "forecast_solar",
    "forecast_wind",
    "forecast_rain",
    "forecast_cloud",
    "weather_code",
    "precipitation_prob",
)


#  Response dataclasses 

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


# PredictionResponse is standardized output format for all prediction calls, ensuring consistent API responses and easy extension in the future.
# It includes the predicted load, confidence intervals, model evaluation metrics, and artifact metadata, all wrapped in a success/error structure.
@dataclass
class PredictionResponse:
    success: bool
    predicted_load_mw: Optional[float] = None
    uncertainty_band: Optional[UncertaintyBandPayload] = None
    metrics: ModelMetricsPayload = field(default_factory=ModelMetricsPayload)
    artifact_info: ArtifactInfoPayload = field(default_factory=ArtifactInfoPayload)
    features_hash: Optional[str] = None
    # Numeric subset reported to drift monitoring (see DRIFT_FEATURE_COLUMNS).
    drift_features: Dict[str, float] = field(default_factory=dict)
    error: Optional[str] = None

    def to_dict(self) -> dict:
        # Translates our structured dataclass responses into standard dictionaries for API serialization because FastAPI's 
        # jsonify can handle nested dicts but not dataclasses directly.
        return asdict(self)


from pydantic import BaseModel, Field

# Single RequestParams — consolidates all request fields and their defaults.
class RequestParams(BaseModel):
    # Temporal / location
    datetime_str: str = ""
    location: str = "Tokyo" #
    day_of_week: str = ""
    season: str = ""
    is_holiday: int = -1        # 1 means holiday, 0 means not, -1 means auto-detect from the datetime via the holiday calendar.
    is_weekend: int = -1        # 1 means it's a weekend, 0 means it's a weekday, -1 means auto-detect from the datetime because we want to support both explicit overrides and implicit detection based on the date.

    # Plant simulation defaults
    plant_number: float = 5.0 # Number of plants
    gen_capacity_mw: float = 200.0 # Generation capacity in MW
    planned_outage_mw: float = 0.0 # Planned outage in MW
    bidding_volume: float = 1056.1 # Bidding volume
    real_buying_volume: float = 1067.5 # Real buying volume
    user_amount: int = 18481 # Number of users
    weather_var_idx: float = 0.0 # Weather variability index, a synthetic feature that captures overall weather volatility for the day, 

    # Weather / climatological defaults
    forecast_temp: float = 20.0 # Average temperature in °C, used as a baseline if daily weather data is not provided. 
    forecast_humidity: float = 65.0 # Average humidity in %, used as a baseline if daily weather data is not provided.
    forecast_solar: float = 4.5 # Average solar radiation in kWh/m², used as a baseline if daily weather data is not provided.
    forecast_wind: float = 6.0 # Average wind speed in m/s, used as a baseline if daily weather data is not provided.
    forecast_rain: float = 4.8 # Average rainfall in mm, used as a baseline if daily weather data is not provided.
    forecast_cloud: float = 3.3 # Average cloud cover in oktas, used as a baseline if daily weather data is not provided.
    weather_code: int = 100 # JMA weather code (100s=sunny, 200s=cloudy, 300s=rain); used for the Databricks serving schema.
    precipitation_prob: float = 20.0 # Forecast precipitation probability (%); used for the Databricks serving schema.

    @classmethod
    def from_kwargs(cls, **kwargs) -> "RequestParams":
        # Extract fields ignoring invalid kwargs and coercing types using Pydantic
        valid_fields = cls.model_fields.keys()
        clean_kwargs = {k: v for k, v in kwargs.items() if k in valid_fields and v is not None and str(v).strip() != ""}
        return cls(**clean_kwargs)


@dataclass(frozen=True)
class WeatherFeaturesPayload:
    forecast_temp: float
    forecast_humidity: float
    forecast_solar: float
    forecast_wind: float
    forecast_rain: float
    forecast_cloud: float
    weather_code: int
    precipitation_prob: float


# Shared defaults instance — avoids creating a throwaway RequestParams() every time we need a fallback value.
DEFAULT_PARAMS = RequestParams()

# Fallback MAPE assumed when model test metrics are unavailable (8% is a conservative industry estimate).
DEFAULT_MAPE_PCT: float = 8.0


class ElectricityModelService:
    # A thread-safe wrapper that loads our trained machine learning model into memory
    # the first time it's needed, keeping startup fast and memory usage efficient.

    # Shared with training via the registry so the two cannot drift apart.
    PKL_PATH = SERVING_MODEL_PATH

    def __init__(self, pkl_path: Optional[str] = None):
        # Sets up our model loader, pointing it to the default pickle file unless overridden.
        self._loader = ModelArtifactLoader(pkl_path=pkl_path or self.PKL_PATH)
        # region slug -> (fetched_at, [(datetime, load_mw), ...])
        self._history_cache: Dict[str, Any] = {}

    # Internal helpers 
    def _build_raw_df(self, params: RequestParams, historical_loads: Optional[dict] = None) -> pd.DataFrame:
        # Builds a single-row DataFrame from a typed RequestParams object.
        dt = pd.to_datetime(params.datetime_str or datetime.now().isoformat())
        month = dt.month

        # Auto-detect weekend/holiday and day-of-week if not explicitly provided
        is_weekend = params.is_weekend if params.is_weekend >= 0 else (1 if dt.weekday() >= 5 else 0)
        if params.is_holiday >= 0:
            is_holiday = params.is_holiday
        else:
            from app.backend.infrastructure.holiday_calendar import is_major_public_holiday_window
            is_holiday = 1 if is_major_public_holiday_window(dt.date()) else 0
        day_of_week = params.day_of_week or dt.strftime("%A")
        season = params.season or SEASON_FOR_MONTH.get(month, "Spring")

        row = {
            "Datetime":                        dt,
            "Day_of_Week":                     day_of_week,
            "Plant_Area":                      params.location,
            "Plant_Number":                    params.plant_number,
            "Gen_Capacity(MW)":                params.gen_capacity_mw,
            "Planned_Outage(MW)":              params.planned_outage_mw,
            "Bidding_Volume":                  params.bidding_volume,
            "Real_Buying_Volume":              params.real_buying_volume,
            "Forecast_Temperature(°C)":        params.forecast_temp,
            "Forecast_Humidity(%)":            params.forecast_humidity,
            "Forecast_Solar(kWh/m²/day)":      params.forecast_solar,
            "Forecast_WindSpeed(m/s)":         params.forecast_wind,
            "Forecast_Rainfall(mm)":           params.forecast_rain,
            "Forecast_CloudCover(0-10)":       params.forecast_cloud,
            "Weather_Variability_Index":       params.weather_var_idx,
            "Is_Holiday":                      is_holiday,
            "Is_Weekend":                      is_weekend,
            "User_Amount":                     params.user_amount,
            "Season":                          season,
        }
        if historical_loads:
            if historical_loads.get("load_24h_ago") is not None:
                row["lag_24h_load"] = historical_loads["load_24h_ago"]
            if historical_loads.get("load_168h_ago") is not None:
                row["lag_168h_load"] = historical_loads["load_168h_ago"]
        return pd.DataFrame([row])

    # Weather resolution helpers 

    def _resolve_weather_features(self, day0: dict) -> WeatherFeaturesPayload:
        # Strict mean policy: weather comes from generated daily means only,
        # then falls back to climatological defaults if daily data is absent.
        return WeatherFeaturesPayload(
            forecast_temp=float(day0.get("forecast_temp", DEFAULT_PARAMS.forecast_temp)),
            forecast_humidity=float(day0.get("forecast_humidity", DEFAULT_PARAMS.forecast_humidity)),
            forecast_solar=float(day0.get("forecast_solar", DEFAULT_PARAMS.forecast_solar)),
            forecast_wind=float(day0.get("forecast_wind", DEFAULT_PARAMS.forecast_wind)),
            forecast_rain=float(day0.get("forecast_rain", DEFAULT_PARAMS.forecast_rain)),
            forecast_cloud=float(day0.get("forecast_cloud", DEFAULT_PARAMS.forecast_cloud)),
            weather_code=int(day0.get("weather_code", DEFAULT_PARAMS.weather_code)),
            precipitation_prob=float(day0.get("precipitation_prob", DEFAULT_PARAMS.precipitation_prob)),
        )

    def _load_observability_service(self, observability_service: Any) -> Any:
        # Returns the provided service, or lazily imports the global singleton when omitted.
        if observability_service is not None:
            return observability_service
        try:
            from app.backend.infrastructure.ml_observability import observability
            return observability
        except Exception:
            return None
    
    _HISTORICAL_LOAD_DEFAULTS = {
        'load_1h_ago': 30000.0,
        'load_2h_ago': 29500.0,
        'load_24h_ago': 28500.0,
        'load_48h_ago': 29200.0,
        'load_168h_ago': 27800.0,
        'loads_last_3h': [29800.0, 29900.0, 30000.0],
        'loads_last_6h': [28500.0, 29000.0, 29500.0, 30000.0, 30500.0, 31000.0],
        'loads_last_12h': [29000.0] * 12,
        'loads_last_7d': [28500.0] * (24 * 7),
        'loads_last_14d': [28300.0] * (24 * 14),
        'loads_last_30d': [28000.0] * (24 * 30),
    }

    # Widest window the features need (30d rolling) plus the longest lag (168h).
    _HISTORY_LOOKBACK_HOURS = 24 * 30 + 168

    # A forecast run asks for one slot per hour, so the series is fetched once
    # per region and reused; the TTL keeps a long-lived service from serving
    # stale history.
    _HISTORY_CACHE_TTL_SECONDS = 300

    def _load_history_series(self, region_key: str) -> list:
        """Return the region's recent actual loads as (datetime, mw), ascending.

        Issued as a single query per region per request instead of eleven
        queries per hourly slot.
        """
        cached = self._history_cache.get(region_key)
        if cached is not None:
            fetched_at, series = cached
            if (datetime.now() - fetched_at).total_seconds() < self._HISTORY_CACHE_TTL_SECONDS:
                return series

        from app.backend.models import SessionLocal
        from app.backend.models.actual_load import ActualLoadRecord

        start_dt = datetime.now() - timedelta(hours=self._HISTORY_LOOKBACK_HOURS)
        with SessionLocal() as db:
            rows = (
                db.query(ActualLoadRecord)
                .filter(ActualLoadRecord.region == region_key)
                .filter(ActualLoadRecord.record_date >= start_dt.date())
                .order_by(ActualLoadRecord.record_date.asc(), ActualLoadRecord.hour.asc())
                .all()
            )

        series = [
            (
                datetime.combine(row.record_date, datetime.min.time())
                + timedelta(hours=int(row.hour)),
                float(row.actual_load_mw),
            )
            for row in rows
            if row.actual_load_mw is not None
        ]

        self._history_cache[region_key] = (datetime.now(), series)
        log.debug(
            "Fetched %d historical load rows for region=%s", len(series), region_key
        )
        return series

    def _derive_historical_loads(self, series: list, as_of: datetime) -> dict:
        """Derive lag and rolling-window features for a single slot timestamp.

        Lags are anchored to ``as_of`` (the slot being predicted) rather than
        wall-clock now, so each hourly slot gets its own feature values.
        """
        defaults = self._HISTORICAL_LOAD_DEFAULTS
        if not series:
            return dict(defaults)

        timestamps = [ts for ts, _ in series]

        def _load_at_or_before(target_dt: datetime) -> Optional[float]:
            idx = bisect_right(timestamps, target_dt)
            return series[idx - 1][1] if idx else None

        def _loads_in_window(hours_back: int) -> list:
            # Rolling windows summarize observed history. For a slot in the
            # future they must end at the last observed actual, otherwise the
            # window is truncated from the right (a slot 3 days out would get
            # ~4 days of "last 7 days").
            window_end = min(as_of, timestamps[-1])
            start_dt = window_end - timedelta(hours=hours_back)
            lo = bisect_right(timestamps, start_dt)
            hi = bisect_right(timestamps, window_end)
            return [load for _, load in series[lo:hi]]

        return {
            'load_1h_ago': _load_at_or_before(as_of - timedelta(hours=1)) or defaults['load_1h_ago'],
            'load_2h_ago': _load_at_or_before(as_of - timedelta(hours=2)) or defaults['load_2h_ago'],
            'load_24h_ago': _load_at_or_before(as_of - timedelta(hours=24)) or defaults['load_24h_ago'],
            'load_48h_ago': _load_at_or_before(as_of - timedelta(hours=48)) or defaults['load_48h_ago'],
            'load_168h_ago': _load_at_or_before(as_of - timedelta(hours=168)) or defaults['load_168h_ago'],
            'loads_last_3h': _loads_in_window(3) or defaults['loads_last_3h'],
            'loads_last_6h': _loads_in_window(6) or defaults['loads_last_6h'],
            'loads_last_12h': _loads_in_window(12) or defaults['loads_last_12h'],
            'loads_last_7d': _loads_in_window(24 * 7) or defaults['loads_last_7d'],
            'loads_last_14d': _loads_in_window(24 * 14) or defaults['loads_last_14d'],
            'loads_last_30d': _loads_in_window(24 * 30) or defaults['loads_last_30d'],
        }

    def _fetch_historical_loads(
        self,
        location: str = "Tokyo",
        as_of: Optional[datetime] = None,
    ) -> dict:
        """
        Fetch historical load data from ActualLoadRecord for feature engineering.

        Resolves historical load values at the lag intervals (1h, 2h, 24h, 48h,
        168h before ``as_of``) and rolling window data (3h, 6h, 12h, 7d, 14d,
        30d up to ``as_of``). Falls back to hardcoded defaults if the DB is
        unavailable or empty.

        Args:
            location: Region name, normalized to a region slug.
            as_of: Timestamp the lags are anchored to. Defaults to now.

        Returns:
            Dictionary with historical load data:
            - 'load_1h_ago': float
            - 'load_2h_ago': float
            - 'load_24h_ago': float
            - 'load_48h_ago': float
            - 'load_168h_ago': float
            - 'loads_last_3h': list[float]
            - 'loads_last_6h': list[float]
            - 'loads_last_12h': list[float]
            - 'loads_last_7d': list[float]
            - 'loads_last_14d': list[float]
            - 'loads_last_30d': list[float]
        """
        try:
            from ml.models.model_registry import normalize_region_slug

            region_key = normalize_region_slug(location)
            series = self._load_history_series(region_key)
            return self._derive_historical_loads(series, as_of or datetime.now())

        except Exception as e:
            log.warning(f"Failed to fetch historical loads from database: {e}. Using default values.")
            return dict(self._HISTORICAL_LOAD_DEFAULTS)

    def _assemble_extra_kwargs(
        self,
        request_data: dict,
        daily_weather: list,
        weather_features: WeatherFeaturesPayload,
        extra: dict,
    ) -> dict:
        # Merges all optional overrides into a single flat dict for the graph run.
        # is_holiday is an optional schema field, so an omitted value arrives as
        # None rather than being absent; fall back before coercing.
        raw_is_holiday = request_data.get("is_holiday")
        if raw_is_holiday is None:
            raw_is_holiday = extra.get("is_holiday", DEFAULT_PARAMS.is_holiday)
        is_holiday = int(raw_is_holiday)
        cleaned_extra = {k: v for k, v in extra.items() if k not in WEATHER_OVERRIDE_KEYS}
        extra_kwargs = {
            "is_holiday":      is_holiday,
            "daily_features":  daily_weather,
            "forecast_temp": weather_features.forecast_temp,
            "forecast_humidity": weather_features.forecast_humidity,
            "forecast_solar": weather_features.forecast_solar,
            "forecast_wind": weather_features.forecast_wind,
            "forecast_rain": weather_features.forecast_rain,
            "forecast_cloud": weather_features.forecast_cloud,
            "weather_code": weather_features.weather_code,
            "precipitation_prob": weather_features.precipitation_prob,
        }
        extra_kwargs.update(cleaned_extra)
        return extra_kwargs

    #Public API 
    def predict(self, **kwargs) -> dict:
        # Generates a load prediction for a single half-hour window.
        model_path = self._loader.pkl_path
        import os
        DATABRICKS_TOKEN = os.environ.get("DATABRICKS_TOKEN")
        
        local_loaded = self._loader.load()
        if not local_loaded and not DATABRICKS_TOKEN:
            raise RuntimeError(
                f"Model artifact unavailable: path={model_path} location={DEFAULT_PARAMS.location} and Databricks is unconfigured"
            )
        art = self._loader.artifact if local_loaded else {}

        try:
            params = RequestParams.from_kwargs(**kwargs)
            # Anchor lag/rolling features to the slot being predicted, otherwise
            # every hourly slot in a multi-day forecast receives identical
            # features derived from wall-clock now.
            slot_dt = datetime.now()
            if params.datetime_str:
                parsed_dt = pd.to_datetime(params.datetime_str).to_pydatetime()
                # The stored history is naive local time, and bisect cannot
                # compare naive against aware datetimes, so drop any offset a
                # caller supplied rather than falling back to defaults.
                if parsed_dt.tzinfo is not None:
                    parsed_dt = parsed_dt.replace(tzinfo=None)
                slot_dt = parsed_dt
            historical_loads = self._fetch_historical_loads(
                location=params.location, as_of=slot_dt
            )
            raw_df = self._build_raw_df(params, historical_loads=historical_loads)
            df = build_features(raw_df)

            if local_loaded:
                feature_names = art.get("feature_names", [])
            else:
                from ml.feature_engineering.feature_engineering import FORWARD_FORECAST_FEATURES
                feature_names = FORWARD_FORECAST_FEATURES
                
            missing_cols = [c for c in feature_names if c not in df.columns]
            if missing_cols:
                log.error("⚡ Missing feature columns for electricity model: %s", missing_cols)
                raise RuntimeError(
                    f"Missing required features: {missing_cols}"
                )

            # Compute features hash for ML Observability audit logs
            import hashlib
            import json
            feature_dict = df[feature_names].iloc[0].to_dict()
            # Convert values to floats/strings so they are JSON serializable
            serializable_features = {k: float(v) if pd.notnull(v) and isinstance(v, (int, float)) else str(v) for k, v in feature_dict.items()}
            features_hash = hashlib.sha256(json.dumps(serializable_features, sort_keys=True).encode()).hexdigest()

            # Numeric features for drift monitoring. Without these the
            # reference profile carries no feature stats and feature drift can
            # never breach its threshold.
            drift_features: Dict[str, float] = {}
            for column in DRIFT_FEATURE_COLUMNS:
                if column not in df.columns:
                    continue
                value = df[column].iloc[0]
                if pd.isnull(value):
                    continue
                try:
                    drift_features[column] = float(value)
                except (TypeError, ValueError):
                    continue

            import requests
            from ml.feature_engineering.feature_engineering import ElectricityFeatureCalculator
            
            DATABRICKS_ENDPOINT = "https://dbc-a7d1fef9-bb47.cloud.databricks.com/serving-endpoints/electricity-load-forecast-endpoint/invocations"
            
            pred = None
            if DATABRICKS_TOKEN:
                headers = {
                    "Authorization": f"Bearer {DATABRICKS_TOKEN}",
                    "Content-Type": "application/json"
                }

                # Initialize feature calculator with the historical data fetched above
                calculator = ElectricityFeatureCalculator(historical_loads)

                # Calculate the 26 features required by the Databricks serving schema
                dbx_features = calculator.calculate_features(
                    timestamp=raw_df["Datetime"].iloc[0],
                    temperature=params.forecast_temp,
                    weather_code=params.weather_code,
                    precipitation_prob=params.precipitation_prob,
                    is_weekend=int(raw_df["Is_Weekend"].iloc[0]),
                )
                
                # Databricks Serving Endpoints accept the "dataframe_records" format
                payload = {"dataframe_records": [dbx_features]}
                from app.backend.infrastructure.circuit_breaker import circuit_breakers
                
                def call_dbx():
                    response = requests.post(DATABRICKS_ENDPOINT, headers=headers, json=payload, timeout=10.0)
                    response.raise_for_status()
                    resp_json = response.json()
                    if "predictions" in resp_json:
                        return float(resp_json["predictions"][0])
                    else:
                        return float(resp_json[0])

                try:
                    res, used_fallback = circuit_breakers.databricks.call(
                        fn=call_dbx,
                        fallback=lambda: None
                    )
                    if res is not None:
                        pred = res
                        log.info("Databricks prediction successful.")
                except Exception as e:
                    log.warning("Databricks endpoint failed (%s). Falling back to local model.", e)
            
            if pred is None:
                if local_loaded and "pipeline" in art:
                    log.info("Using local ML model for prediction.")
                    pred = float(art["pipeline"].predict(df[feature_names])[0])
                else:
                    raise RuntimeError("Databricks prediction failed and local model artifact is unavailable.")
            
            # Bounds check the prediction to ensure it's physically possible
            if pred < 0 or pred > 200000:
                log.error("⚡ Impossible prediction value: %s MW", pred)
                raise ValueError(f"Model predicted impossible load value: {pred} MW")

            metrics_payload = art.get("test_metrics", {})
            r2, mape_pct, mae_mw = extract_model_metrics(metrics_payload)
            metrics_available = all(v is not None for v in (r2, mape_pct, mae_mw))

            mape = (mape_pct if mape_pct is not None else DEFAULT_MAPE_PCT) / 100
            band_pct = max(mape * 3, 0.08)
            lower = round(pred * (1 - band_pct), 1)
            upper = round(pred * (1 + band_pct), 1)

            res = PredictionResponse(
                success=True,
                predicted_load_mw=round(pred, 2),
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
                    model_region=art.get("region", DEFAULT_PARAMS.location),
                    model_path=model_path,
                ),
                features_hash=features_hash,
                drift_features=drift_features,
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
        season: Optional[str] = None,
        observability_service: Any = None,
        request_data: Optional[Dict[str, Any]] = None,
        **extra,
    ) -> dict:
        # Orchestrates multi-day forecasting via LangGraph.
        # Weather is always resolved from the generated daily series — callers do not pass weather directly.
        log.info("⚡ predict_for_weather_orchestrated location=%s days=%d", location, days)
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
            from app.backend.services.forecast_orchestration_graph import ForecastOrchestrationGraph
            from app.backend.infrastructure.circuit_breaker import circuit_breakers

            graph = ForecastOrchestrationGraph(service=self, observability_service=obs)
            
            def _run_graph():
                return graph.run(
                    location=location,
                    days=days,
                    forecast_temp=weather_features.forecast_temp,
                    forecast_humidity=weather_features.forecast_humidity,
                    season=season or req.get("season"),
                    extra_kwargs=extra_kwargs,
                )

            # Execute with circuit breaker protection
            state, _ = circuit_breakers.langgraph.call(_run_graph)
            
            response = state.get("pipeline_response") if isinstance(state, dict) else None
            if isinstance(response, dict):
                return response

        except RuntimeError as exc:
            if "LangGraph is required" in str(exc):
                log.error("⚡ Orchestrated forecast hard-failed: %s", exc)
                raise
            log.error("⚡ Orchestrated forecast runtime error: %s", exc, exc_info=True)
            raise RuntimeError(f"LangGraph orchestration failed irrecoverably: {exc}") from exc

        except Exception as exc:
            log.error("⚡ Orchestrated forecast unexpected error: %s", exc, exc_info=True)
            raise RuntimeError(f"LangGraph orchestration failed irrecoverably: {exc}") from exc

    def get_loaded_artifact(self) -> Optional[Dict[str, Any]]:
        # Exposes loaded artifact metadata to sibling services without exposing loader internals.
        return self._loader.artifact

    def get_model_info(self) -> dict:
        # Returns model metadata for status/monitoring endpoints.
        import os
        if os.environ.get("DATABRICKS_TOKEN"):
            from ml.feature_engineering.feature_engineering import DATABRICKS_SERVING_FEATURES
            return {
                "available": True,
                "pkl_path": "Databricks Unity Catalog: electricity.forecasting.electricity_load_model",
                "model_type": "LGBMRegressor (Databricks Serving)",
                "version": "champion",
                "trained_at": "unknown",
                "target": "Real_Used_Volume",
                "num_features": len(DATABRICKS_SERVING_FEATURES),
                "feature_names": DATABRICKS_SERVING_FEATURES,
                # Real serving-side test metrics/feature importances aren't retrievable
                # from the invocation endpoint, so we report them as unavailable
                # rather than inventing numbers.
                "test_metrics": {},
                "metrics_status": "unavailable_remote_serving",
                "top_features": {},
            }
        return self._loader.get_model_info()
