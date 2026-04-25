"""
backend/electricity_model_service.py
=====================================
Production service wrapping electricity model artifacts.

Delegates artifact loading to ``ModelArtifactLoader`` and lag hydration
to ``lag_hydration`` — this module owns the prediction API and response
assembly.
"""

import logging
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from backend.ml.artifact_loader import ModelArtifactLoader
from backend.ml.diurnal_profile import apply_diurnal_correction
from backend.ml.electricity_feature_rows import (
    DEFAULTS as _DEFAULTS,
    SEASON_FOR_MONTH as _SEASON_FOR_MONTH,
    build_feature_row as _build_feature_row,
    heuristic_fallback_estimate as _heuristic_fallback_estimate,
)
from backend.ml.lag_hydration import resolve_load_lag_values
from backend.ml.model_registry import normalize_region_slug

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
        self._loader = ModelArtifactLoader(pkl_path=self.PKL_PATH)

    # ── Internal ──────────────────────────────────────────────────────────

    def _build_row(self, **kwargs) -> tuple[pd.DataFrame, List[str]]:
        """Construct a single-row DataFrame with all required model features."""
        dt_str = kwargs.get("datetime_str") or datetime.now().isoformat()
        dt = pd.to_datetime(dt_str)
        location = kwargs.get("location", "Tokyo")

        load_lag_values, lag_reasons = resolve_load_lag_values(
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
        return self._loader.is_available()

    def predict(self, **kwargs) -> dict:
        """Predict electricity load for one half-hour slot."""
        log.log(5, "⚡ predict() called location=%s datetime=%s", kwargs.get("location"), kwargs.get("datetime_str"))
        model_path = self._loader.resolve_model_path(
            kwargs.get("location"),
            horizon_hours=kwargs.pop("horizon_hours", None),
        )
        art = self._loader.load_artifact_for_path(model_path)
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

            q_pack = self._loader.load_quantile_pack(model_path)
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

    def predict_for_weather(
        self,
        location:     str,
        days:         int = 7,
        forecast_temp: float = 20.0,
        forecast_humidity: float = 65.0,
        season:       Optional[str] = None,
        **extra,
    ) -> dict:
        """High-level helper called from non-orchestrated prediction routes."""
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
                observability_service=observability_service,
            )
            state = graph.run(
                location=location,
                days=days,
                forecast_temp=forecast_temp,
                forecast_humidity=forecast_humidity,
                season=season,
                extra_kwargs=extra,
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
        return self._loader.get_model_info()


# ─── Singleton ────────────────────────────────────────────────────────────────

electricity_model = ElectricityModelService()
