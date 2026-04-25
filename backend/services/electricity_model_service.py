"""
backend/electricity_model_service.py
=====================================
Generic production service wrapping electricity model artifacts.
"""

import logging
import threading
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from backend.ml.diurnal_profile import apply_diurnal_correction
from backend.ml.electricity_feature_rows import (
    DEFAULTS as _DEFAULTS,
    DOW_MAP as _DOW_MAP,
    SEASON_FOR_MONTH as _SEASON_FOR_MONTH,
    build_feature_row as _build_feature_row,
    heuristic_fallback_estimate as _heuristic_fallback_estimate,
    interpolate_hourly_temp as _interpolate_hourly_temp_fn,
)
from backend.ml.model_registry import (
    normalize_region_slug,
    resolve_horizon_model_path,
    resolve_quantile_pack_path,
    resolve_regional_model_path,
)

log = logging.getLogger(__name__)


class ElectricityModelService:
    """
    Lazy-loading singleton wrapper around the trained pkl model.
    Thread-safe: model is loaded once on first call.
    """

    PKL_PATH = "data/electricity_model_rf.pkl"

    def __init__(self, pkl_path: Optional[str] = None):
        if pkl_path:
            self.PKL_PATH = pkl_path
        self._artifact   = None
        self._lock       = threading.Lock()
        self._load_error: Optional[str] = None
        self._artifacts_by_path: dict[str, dict] = {}
        self._failed_artifact_mtime_by_path: dict[str, Optional[float]] = {}
        self._quantile_packs_by_path: dict[str, dict] = {}

    # ── Internal ──────────────────────────────────────────────────────────

    def _load(self) -> bool:
        """Load artifact from disk (called once, thread-safe)."""
        return self._load_artifact_for_path(self.PKL_PATH) is not None

    def _load_artifact_for_path(self, model_path: str) -> Optional[dict]:
        """Load a model artifact by path and cache it."""

        # Normalise the cache key so 'data/model.pkl' and 'data\\model.pkl'
        # (Windows Path conversion) always hit the same entry.
        cache_key = model_path.replace("\\", "/")

        path = Path(model_path)
        current_mtime = path.stat().st_mtime if path.exists() else None

        if cache_key in self._artifacts_by_path:
            return self._artifacts_by_path[cache_key]
        if self._failed_artifact_mtime_by_path.get(cache_key) == current_mtime:
            return None

        with self._lock:
            path = Path(model_path)
            current_mtime = path.stat().st_mtime if path.exists() else None
            if cache_key in self._artifacts_by_path:
                return self._artifacts_by_path[cache_key]
            if self._failed_artifact_mtime_by_path.get(cache_key) == current_mtime:
                return None
            try:
                import joblib
                if not path.exists():
                    self._load_error = f"Model file not found: {model_path}"
                    log.warning("⚡ %s", self._load_error)
                    self._failed_artifact_mtime_by_path[cache_key] = None
                    return None

                artifact = joblib.load(path)
                self._artifacts_by_path[cache_key] = artifact
                self._failed_artifact_mtime_by_path.pop(cache_key, None)
                if cache_key == self.PKL_PATH.replace("\\", "/"):
                    self._artifact = artifact

                m = artifact.get("test_metrics", {})
                log.info(
                    "⚡ ElectricityModel loaded  type=%s  R²=%s  MAE=%s MW  "
                    "MAPE=%s%%  trained=%s",
                    artifact.get("model_type", "unknown"),
                    m.get("R2", "N/A"),
                    m.get("MAE", "N/A"),
                    m.get("MAPE_%", "N/A"),
                    str(artifact.get("trained_at", "unknown"))[:19],
                )
                return artifact
            except Exception as exc:
                self._load_error = str(exc)
                log.error("⚡ Failed to load electricity model: %s", exc)
                self._failed_artifact_mtime_by_path[cache_key] = current_mtime
                return None

    def _resolve_model_path(self, location: str | None, horizon_hours: int | None = None) -> str:
        path = resolve_regional_model_path(self.PKL_PATH, location)
        if horizon_hours is not None:
            path = resolve_horizon_model_path(path, horizon_hours)
        log.log(5, "⚡ _resolve_model_path location=%s horizon=%s -> %s", location, horizon_hours, path)
        return path

    def _load_quantile_pack(self, model_path: str) -> Optional[dict]:
        pack_path = resolve_quantile_pack_path(model_path)
        cache_key = pack_path.replace("\\", "/")
        if cache_key in self._quantile_packs_by_path:
            log.log(5, "⚡ Quantile pack cache hit: %s", cache_key)
            return self._quantile_packs_by_path[cache_key]

        path = Path(pack_path)
        if not path.exists():
            log.debug("⚡ Quantile pack not found at %s", pack_path)
            return None

        try:
            import joblib

            pack = joblib.load(path)
            self._quantile_packs_by_path[cache_key] = pack
            log.info("⚡ Quantile pack loaded: %s", pack_path)
            return pack
        except Exception as exc:
            log.warning("⚡ Failed to load quantile pack %s: %s", pack_path, exc)
            return None

    def _query_recent_actual_loads(
        self,
        location: str,
        as_of: datetime,
        lookback_hours: int = 24 * 9,
    ) -> List[tuple[datetime, float]]:
        """Read recent actual-load history for lag hydration in online inference."""
        log.log(5, "⚡ _query_recent_actual_loads location=%s as_of=%s lookback=%dh", location, as_of, lookback_hours)
        try:
            from sqlalchemy import func

            from backend.models import ForecastActualLoadLink

            region = normalize_region_slug(location)
            window_start = as_of - timedelta(hours=lookback_hours)

            rows = (
                ForecastActualLoadLink.query
                .filter(func.lower(ForecastActualLoadLink.region) == region)
                .filter(ForecastActualLoadLink.forecast_datetime <= as_of)
                .filter(ForecastActualLoadLink.forecast_datetime >= window_start)
                .order_by(ForecastActualLoadLink.forecast_datetime.asc())
                .all()
            )

            hydrated = [
                (row.forecast_datetime, float(row.actual_load_mw))
                for row in rows
                if row.forecast_datetime is not None and row.actual_load_mw is not None
            ]

            if hydrated:
                log.log(5, "⚡ Lag hydration: %d actual-load records found for %s", len(hydrated), region)
                return hydrated

            # Compatibility fallback for legacy rows stored with non-canonical region strings.
            legacy_rows = (
                ForecastActualLoadLink.query
                .filter(ForecastActualLoadLink.forecast_datetime <= as_of)
                .filter(ForecastActualLoadLink.forecast_datetime >= window_start)
                .order_by(ForecastActualLoadLink.forecast_datetime.asc())
                .all()
            )
            hydrated = [
                (row.forecast_datetime, float(row.actual_load_mw))
                for row in legacy_rows
                if row.forecast_datetime is not None
                and row.actual_load_mw is not None
                and normalize_region_slug(getattr(row, "region", None)) == region
            ]
            if hydrated:
                log.log(5, "⚡ Lag hydration: %d legacy actual-load records for %s", len(hydrated), region)
                return hydrated

            # Final fallback: use forecast-ledger predicted load as surrogate history
            # when no actual-load links exist yet.
            from backend.models import LoadForecast

            ledger_rows = (
                LoadForecast.query
                .filter(LoadForecast.forecast_datetime <= as_of)
                .filter(LoadForecast.forecast_datetime >= window_start)
                .order_by(LoadForecast.forecast_datetime.asc())
                .all()
            )
            log.log(5, "⚡ Lag hydration: using %d ledger surrogates for %s", len(ledger_rows), region)
            return [
                (row.forecast_datetime, float(row.predicted_load_mw))
                for row in ledger_rows
                if row.forecast_datetime is not None
                and row.predicted_load_mw is not None
                and normalize_region_slug(getattr(row, "location", None)) == region
            ]
        except Exception as exc:
            log.warning("⚡ Failed to query recent actual load history for lag hydration: %s", exc)
            return []

    def _resolve_load_lag_values(
        self,
        location: str,
        dt: datetime,
        kwargs: Dict[str, Any],
    ) -> tuple[Dict[str, float], List[str]]:
        """Resolve load lag and rolling features from request override, DB history, or safe defaults."""

        lag_specs = [
            ("Real_Used_Volume_Lag_1H", "real_used_volume_lag_1h", 1),
            ("Real_Used_Volume_Lag_2H", "real_used_volume_lag_2h", 2),
            ("Real_Used_Volume_Lag_4H", "real_used_volume_lag_4h", 4),
            ("Real_Used_Volume_Lag_12H", "real_used_volume_lag_12h", 12),
            ("Real_Used_Volume_Lag_24H", "real_used_volume_lag_24h", 24),
            ("Real_Used_Volume_Lag_48H", "real_used_volume_lag_48h", 48),
            ("Real_Used_Volume_Lag_7D", "real_used_volume_lag_7d", 168),
        ]

        base_default = float(kwargs.get("belnder_forecast", _DEFAULTS["belnder_forecast"]))
        series = self._query_recent_actual_loads(location=location, as_of=dt)
        tolerance_seconds = 2 * 60 * 60

        resolved: Dict[str, float] = {}
        degraded_reasons: List[str] = []

        # Check if ANY short-horizon bootstrap values were provided.
        # If so, missing long-horizon lags (48h, 7d) are structurally expected
        # and should not be flagged as degradation.
        has_any_bootstrap = any(
            kwargs.get(kn) is not None for _, kn, _ in lag_specs
        )

        for feature_name, kwarg_name, lag_hours in lag_specs:
            explicit = kwargs.get(kwarg_name)
            if explicit is not None:
                try:
                    resolved[feature_name] = float(explicit)
                    continue
                except (TypeError, ValueError):
                    pass

            lag_target = dt - timedelta(hours=lag_hours)
            chosen = None
            if series:
                nearest_dt, nearest_val = min(
                    series,
                    key=lambda item: abs((item[0] - lag_target).total_seconds()),
                )
                if abs((nearest_dt - lag_target).total_seconds()) <= tolerance_seconds:
                    chosen = float(nearest_val)

            if chosen is None and series:
                # If exact lag timestamp is unavailable but we have recent history,
                # fall back to nearest available history instead of default constants.
                nearest_dt, nearest_val = min(
                    series,
                    key=lambda item: abs((item[0] - lag_target).total_seconds()),
                )
                chosen = float(nearest_val)

            if chosen is None:
                chosen = base_default
                # Only flag as degraded when there's no bootstrap AND no DB history.
                # When bootstrap covers short-horizon lags, missing long-horizon
                # lags (48h, 7d) are structurally expected, not degradation.
                if not has_any_bootstrap:
                    degraded_reasons.append(f"load_lag_history_unavailable_{lag_hours}h")

            resolved[feature_name] = float(chosen)

        recent_4h = [val for ts, val in series if ts > (dt - timedelta(hours=4)) and ts <= dt]
        recent_24h = [val for ts, val in series if ts > (dt - timedelta(hours=24)) and ts <= dt]

        # Count how many lags came from explicit (bootstrap/request) values vs DB
        explicit_lag_count = sum(
            1 for _, kwarg_name, _ in lag_specs
            if kwargs.get(kwarg_name) is not None
        )
        has_bootstrap = explicit_lag_count > 0 and not series

        if recent_4h:
            resolved["Real_Used_Volume_RollingMean_4H"] = float(np.mean(recent_4h))
        elif has_bootstrap:
            # Compute from bootstrap lag values: use the short-horizon lags
            vals_4h = [resolved[k] for k in ("Real_Used_Volume_Lag_1H", "Real_Used_Volume_Lag_2H", "Real_Used_Volume_Lag_4H") if k in resolved]
            resolved["Real_Used_Volume_RollingMean_4H"] = float(np.mean(vals_4h)) if vals_4h else float(resolved["Real_Used_Volume_Lag_1H"])
        else:
            resolved["Real_Used_Volume_RollingMean_4H"] = float(resolved["Real_Used_Volume_Lag_1H"])

        if recent_24h:
            resolved["Real_Used_Volume_RollingMean_24H"] = float(np.mean(recent_24h))
            resolved["Real_Used_Volume_RollingStd_24H"] = float(np.std(recent_24h))
            resolved["Real_Used_Volume_RollingMax_24H"] = float(np.max(recent_24h))
        elif has_bootstrap:
            # Compute from all available bootstrap lag values
            all_lag_vals = [resolved[fn] for fn, _, _ in lag_specs if fn in resolved]
            resolved["Real_Used_Volume_RollingMean_24H"] = float(np.mean(all_lag_vals)) if all_lag_vals else float(resolved["Real_Used_Volume_Lag_24H"])
            resolved["Real_Used_Volume_RollingStd_24H"] = float(np.std(all_lag_vals)) if len(all_lag_vals) > 1 else 0.0
            resolved["Real_Used_Volume_RollingMax_24H"] = float(np.max(all_lag_vals)) if all_lag_vals else float(resolved["Real_Used_Volume_Lag_24H"])
        else:
            resolved["Real_Used_Volume_RollingMean_24H"] = float(resolved["Real_Used_Volume_Lag_24H"])
            resolved["Real_Used_Volume_RollingStd_24H"] = 0.0
            resolved["Real_Used_Volume_RollingMax_24H"] = float(resolved["Real_Used_Volume_Lag_24H"])
            degraded_reasons.append("load_rolling_history_unavailable")

        if degraded_reasons:
            log.log(5, "⚡ Lag resolution degraded for %s: %s", location, sorted(set(degraded_reasons)))
        return resolved, sorted(set(degraded_reasons))

    def _build_row(self, **kwargs) -> tuple[pd.DataFrame, List[str]]:
        """Construct a single-row DataFrame with all required model features."""
        dt_str = kwargs.get("datetime_str") or datetime.now().isoformat()
        dt = pd.to_datetime(dt_str)
        location = kwargs.get("location", "Tokyo")

        load_lag_values, lag_reasons = self._resolve_load_lag_values(
            location=str(location), dt=dt, kwargs=kwargs,
        )
        return _build_feature_row(load_lag_values, _lag_reasons=lag_reasons, **kwargs)

    def _heuristic_fallback_estimate(self, **kwargs) -> tuple[float, float, float]:
        return _heuristic_fallback_estimate(**kwargs)

    def _build_degraded_response(self, reason: str, model_path: str, **kwargs) -> dict:
        """Return a success response with explicit degraded-mode metadata."""
        log.warning("⚡ Degraded response: reason=%s model_path=%s", reason, model_path)

        pred, lower, upper = self._heuristic_fallback_estimate(**kwargs)
        region = normalize_region_slug(kwargs.get("location"))

        return {
            "success": True,
            "predicted_load_mw": round(pred, 2),
            "confidence_band": [round(lower, 2), round(upper, 2)],
            "uncertainty_band": {
                "p10": round(lower, 2),
                "p50": round(pred, 2),
                "p90": round(upper, 2),
                "method": "heuristic_fallback_band",
            },
            "confidence_level": "Low",
            "model_type": "heuristic_fallback",
            "model_region": region,
            "model_path": model_path,
            "model_r2": None,
            "model_mape_pct": None,
            "model_mae_mw": None,
            "model_metrics_available": False,
            "model_metrics_status": "degraded_unavailable",
            "degraded_mode": True,
            "degraded_reasons": [reason],
            "fallback_policy": "deterministic_heuristic_load_estimate",
            "error": None,
        }

    # ── Public API ────────────────────────────────────────────────────────

    def is_available(self) -> bool:
        return self._load()

    def predict(self, **kwargs) -> dict:
        """Predict electricity load for one half-hour slot."""
        log.log(5, "⚡ predict() called location=%s datetime=%s", kwargs.get("location"), kwargs.get("datetime_str"))
        model_path = self._resolve_model_path(
            kwargs.get("location"),
            horizon_hours=kwargs.pop("horizon_hours", None),
        )
        art = self._load_artifact_for_path(model_path)
        if art is None:
            return self._build_degraded_response(
                reason="model_artifact_unavailable",
                model_path=model_path,
                **kwargs,
            )

        try:
            df, row_degraded_reasons = self._build_row(**kwargs)
            feature_names = art.get("feature_names", [])
            missing_cols = [c for c in feature_names if c not in df.columns]
            if missing_cols:
                msg = f"Missing feature columns for electricity model: {missing_cols}"
                log.error("⚡ %s", msg)
                return self._build_degraded_response(
                    reason="missing_required_features",
                    model_path=model_path,
                    **kwargs,
                )

            pred = float(art["pipeline"].predict(df[feature_names])[0])

            # Apply diurnal correction — injects realistic time-of-day variation
            dt_str = kwargs.get("datetime_str") or datetime.now().isoformat()
            dt = pd.to_datetime(dt_str)
            season = kwargs.get("season") or _SEASON_FOR_MONTH.get(dt.month, "Spring")
            pred = apply_diurnal_correction(pred, dt.hour, season)

            m = art.get("test_metrics", {})
            mape = m.get("MAPE_%", 8.0) / 100
            band_pct = max(mape * 3, 0.08)
            lower = round(pred * (1 - band_pct), 1)
            upper = round(pred * (1 + band_pct), 1)

            degraded_reasons = list(row_degraded_reasons)

            q_pack = self._load_quantile_pack(model_path)
            if q_pack and isinstance(q_pack, dict):
                q_pipes = q_pack.get("pipelines", {})
                try:
                    p10 = float(q_pipes["p10"].predict(df[feature_names])[0])
                    p50 = float(q_pipes["p50"].predict(df[feature_names])[0])
                    p90 = float(q_pipes["p90"].predict(df[feature_names])[0])
                    p10, p50, p90 = sorted([p10, p50, p90])
                    uncertainty_band = {
                        "p10": round(p10, 2),
                        "p50": round(p50, 2),
                        "p90": round(p90, 2),
                        "method": "quantile_regression",
                    }
                except Exception:
                    degraded_reasons.append("quantile_pack_prediction_failed")
                    uncertainty_band = {
                        "p10": round(lower, 2),
                        "p50": round(pred, 2),
                        "p90": round(upper, 2),
                        "method": "mape_band_fallback",
                    }
            else:
                degraded_reasons.append("quantile_pack_unavailable")
                uncertainty_band = {
                    "p10": round(lower, 2),
                    "p50": round(pred, 2),
                    "p90": round(upper, 2),
                    "method": "mape_band_fallback",
                }

            r2 = m.get("R2") if isinstance(m, dict) else None
            mape_pct = m.get("MAPE_%") if isinstance(m, dict) else None
            mae_mw = m.get("MAE") if isinstance(m, dict) else None
            metrics_available = all(
                isinstance(metric, (int, float))
                for metric in (r2, mape_pct, mae_mw)
            )

            if isinstance(r2, (int, float)) and r2 >= 0.90:
                conf_level = "High"
            elif isinstance(r2, (int, float)) and r2 >= 0.80:
                conf_level = "Medium"
            else:
                conf_level = "Low"

            return {
                "success":            True,
                "predicted_load_mw":  round(pred, 2),
                "confidence_band":    [lower, upper],
                "uncertainty_band":   uncertainty_band,
                "confidence_level":   conf_level,
                "model_type":         art.get("model_type", "unknown"),
                "model_region":       art.get("region", normalize_region_slug(kwargs.get("location"))),
                "model_path":         model_path,
                "model_r2":           float(r2) if isinstance(r2, (int, float)) else None,
                "model_mape_pct":     float(mape_pct) if isinstance(mape_pct, (int, float)) else None,
                "model_mae_mw":       float(mae_mw) if isinstance(mae_mw, (int, float)) else None,
                "model_metrics_available": metrics_available,
                "model_metrics_status": "available" if metrics_available else "missing",
                "degraded_mode":      bool(degraded_reasons),
                "degraded_reasons":   degraded_reasons,
                "fallback_policy":    (
                    "lag_history_default_fallback"
                    if any(reason.startswith("load_lag_history_unavailable") or reason == "load_rolling_history_unavailable" for reason in degraded_reasons)
                    else ("mape_band_only" if degraded_reasons else None)
                ),
                "error":              None,
            }

        except Exception as exc:
            log.error("⚡ Prediction error: %s", exc, exc_info=True)
            return self._build_degraded_response(
                reason="runtime_prediction_exception",
                model_path=model_path,
                **kwargs,
            )

    @staticmethod
    def _interpolate_hourly_temp(hour: int, temp_min: float, temp_max: float) -> float:
        return _interpolate_hourly_temp_fn(hour, temp_min, temp_max)

    def predict_for_weather(
        self,
        location:     str,
        days:         int = 7,
        forecast_temp: float = 20.0,
        forecast_humidity: float = 65.0,
        season:       Optional[str] = None,
        **extra,
    ) -> dict:
        """High-level helper called from weather prediction routes."""
        log.info("⚡ predict_for_weather location=%s days=%d temp=%.1f humidity=%.1f", location, days, forecast_temp, forecast_humidity)
        from backend.services.forecast_pipeline import ForecastPipeline

        pipeline = ForecastPipeline(
            service=self,
            location=location,
            days=days,
            forecast_temp=forecast_temp,
            forecast_humidity=forecast_humidity,
            season=season,
            **extra,
        )
        return pipeline.run()

    def predict_for_weather_orchestrated(
        self,
        location: str,
        days: int = 7,
        forecast_temp: float = 20.0,
        forecast_humidity: float = 65.0,
        season: Optional[str] = None,
        workflow_id: Optional[str] = None,
        websocket_service: Any = None,
        observability_service: Any = None,
        **extra,
    ) -> dict:
        """LangGraph-orchestrated numerical forecast path.

        Falls back to the direct pipeline when orchestration is unavailable.
        """
        log.info(
            "⚡ predict_for_weather_orchestrated location=%s days=%d temp=%.1f humidity=%.1f",
            location,
            days,
            forecast_temp,
            forecast_humidity,
        )
        try:
            from backend.services.forecast_orchestration_graph import ForecastOrchestrationGraph

            graph = ForecastOrchestrationGraph(
                service=self,
                websocket_service=websocket_service,
                observability_service=observability_service,
            )
            state = graph.run(
                location=location,
                days=days,
                forecast_temp=forecast_temp,
                forecast_humidity=forecast_humidity,
                season=season,
                extra_kwargs=extra,
                workflow_id=workflow_id,
            )
            response = state.get("pipeline_response") if isinstance(state, dict) else None
            if isinstance(response, dict):
                return response
        except Exception as exc:
            log.warning("⚡ Orchestrated forecast failed, falling back to direct pipeline: %s", exc)

        return self.predict_for_weather(
            location=location,
            days=days,
            forecast_temp=forecast_temp,
            forecast_humidity=forecast_humidity,
            season=season,
            **extra,
        )

    def get_model_info(self) -> dict:
        """Return model metadata for status/monitoring endpoints."""
        log.debug("⚡ get_model_info called pkl_path=%s", self.PKL_PATH)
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