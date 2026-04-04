"""
ml_observability.py — MLOps prediction tracing and metrics.

Writes structured JSONL traces to logs/ml_predictions.jsonl.
Maintains a rolling 1 000-entry in-memory metrics window for the
monitoring dashboard.

Usage:
    from backend.ml_observability import observability

    trace = observability.start_trace(location, days, "ensemble")
    try:
        result = do_prediction(...)
        observability.end_trace(trace, success=True, result=result)
    except Exception as e:
        trace.errors.append(str(e))
        observability.end_trace(trace, success=False)
        raise

    # Decorator shortcut (sync only)
    from backend.ml_observability import trace_prediction

    @trace_prediction("rag_llm")
    def predict_with_rag(self, location, days):
        ...
"""

import os
import json
import time
import hashlib
import logging
import threading
import math
from dataclasses import dataclass, field, asdict
from datetime import datetime
from functools import wraps
from typing import Any, Dict, List, Optional

from flask import has_app_context

logger = logging.getLogger(__name__)

LOG_DIR  = "logs"
LOG_FILE = os.path.join(LOG_DIR, "ml_predictions.jsonl")


def _to_float(value: Any) -> Optional[float]:
    """Best-effort numeric coercion for observability payloads."""
    try:
        if value is None:
            return None
        num = float(value)
        if math.isnan(num) or math.isinf(num):
            return None
        return num
    except (TypeError, ValueError):
        return None


def _to_iso_datetime(value: Any) -> Optional[str]:
    """Normalize datetime-like input to ISO string for deterministic matching."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).replace(tzinfo=None).isoformat()
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Trace dataclass
# ---------------------------------------------------------------------------

@dataclass
class PredictionTrace:
    """Full trace for one prediction request."""

    trace_id:   str
    location:   str
    days:       int
    method:     str

    # Timing
    start_time: float = field(default_factory=time.time)
    end_time:   Optional[float] = None
    duration_ms: Optional[float] = None

    # Model / quality
    model_used:        str   = ""
    confidence_score:  float = 0.0
    quality_score:     float = 0.0

    # RAG
    rag_docs_retrieved: int = 0

    # Ensemble breakdown
    methods_succeeded: int = 0
    methods_failed:    int = 0

    # Cache
    cache_hit:        bool  = False
    cache_similarity: float = 0.0

    # Security
    security_risk_level:   str = "low"
    injection_attempts:    int = 0

    # Diagnostics
    errors:        List[str] = field(default_factory=list)
    warnings:      List[str] = field(default_factory=list)
    fallbacks_used: List[str] = field(default_factory=list)

    # Per-agent traces (LangGraph)
    agent_traces: List[Dict] = field(default_factory=list)

    def finish(self) -> None:
        self.end_time   = time.time()
        self.duration_ms = round((self.end_time - self.start_time) * 1000, 2)

    def add_agent(
        self,
        name:       str,
        duration_ms: float,
        success:    bool,
        model:      str = "",
        output_len: int = 0,
    ) -> None:
        self.agent_traces.append({
            "agent":       name,
            "duration_ms": round(duration_ms, 2),
            "success":     success,
            "model":       model,
            "output_chars": output_len,
            "ts":          datetime.now().isoformat(),
        })

    def to_summary(self) -> Dict:
        return {
            "trace_id":      self.trace_id,
            "location":      self.location,
            "days":          self.days,
            "method":        self.method,
            "duration_ms":   round(self.duration_ms or 0, 2),
            "model":         self.model_used,
            "confidence":    round(self.confidence_score, 3),
            "cache_hit":     self.cache_hit,
            "rag_docs":      self.rag_docs_retrieved,
            "agents_run":    len(self.agent_traces),
            "errors":        len(self.errors),
            "fallbacks":     len(self.fallbacks_used),
            "security_risk": self.security_risk_level,
            "success":       len(self.errors) == 0,
        }


# ---------------------------------------------------------------------------
# Observability service
# ---------------------------------------------------------------------------

class MLObservabilityService:
    """
    Thread-safe MLOps observability for the weather prediction system.
    """

    WINDOW_SIZE = 1000

    def __init__(self, log_file: str = LOG_FILE) -> None:
        self._log_file = log_file
        self._lock     = threading.Lock()

        # Active (in-flight) traces
        self._active: Dict[str, PredictionTrace] = {}

        # Rolling metrics window
        self._window: List[Dict] = []

        # Drift and retraining policy state
        self._drift_windows_by_region: Dict[str, List[Dict]] = {}
        self._reference_profiles_by_region: Dict[str, Dict] = {}
        self._drift_state_by_region: Dict[str, Dict] = {}
        self._retrain_events: List[Dict] = []

        self._drift_window_size = int(os.getenv("DRIFT_WINDOW_SIZE", "500"))
        self._drift_reference_min = int(os.getenv("DRIFT_REFERENCE_MIN", "120"))
        self._feature_drift_threshold = float(os.getenv("FEATURE_DRIFT_THRESHOLD", "0.35"))
        self._prediction_drift_threshold = float(os.getenv("PREDICTION_DRIFT_THRESHOLD", "0.30"))
        self._error_drift_threshold = float(os.getenv("ERROR_DRIFT_THRESHOLD", "0.40"))
        self._required_consecutive_breaches = int(os.getenv("RETRAIN_CONSECUTIVE_BREACHES", "2"))
        self._retrain_cooldown_seconds = int(os.getenv("RETRAIN_COOLDOWN_SECONDS", "21600"))
        self._last_retrain_check: Optional[Dict] = None
        self._last_hydration_meta: Dict[str, Any] = {
            "hydrated": False,
            "hydrated_at": None,
            "records_loaded": 0,
        }

        # Ensure log directory exists
        os.makedirs(LOG_DIR, exist_ok=True)

        logger.info("📊 MLObservabilityService ready → %s", log_file)

    # ------------------------------------------------------------------
    def start_trace(
        self,
        location: str,
        days:     int,
        method:   str,
    ) -> PredictionTrace:
        """Begin tracking a prediction request; returns the trace object."""

        trace_id = hashlib.md5(
            f"{location}{days}{method}{time.time()}".encode()
        ).hexdigest()[:12]

        trace = PredictionTrace(
            trace_id=trace_id,
            location=location,
            days=days,
            method=method,
        )

        with self._lock:
            self._active[trace_id] = trace

        logger.debug("🔍 Trace [%s] START %s %dd via %s", trace_id, location, days, method)
        return trace

    # ------------------------------------------------------------------
    def end_trace(
        self,
        trace:   PredictionTrace,
        success: bool = True,
        result:  Optional[Dict] = None,
    ) -> PredictionTrace:
        """Complete, log, and remove a trace."""

        trace.finish()

        # Pull confidence / quality from result if not already set
        if result:
            conf = result.get("confidence_level") or result.get("confidence_score")
            if isinstance(conf, str):
                trace.confidence_score = {
                    "very high": 0.95, "high": 0.80,
                    "medium":    0.60, "low":  0.40,
                    "very low":  0.20,
                }.get(conf.lower(), 0.5)
            elif isinstance(conf, (int, float)):
                trace.confidence_score = float(conf)

            if not trace.model_used:
                trace.model_used = result.get("model_used", "")

        # --- Write JSONL ---
        log_entry = {**trace.to_summary(), "_full": asdict(trace)}
        self._write_log(log_entry)

        # --- Update rolling window ---
        with self._lock:
            self._window.append({
                "duration_ms": trace.duration_ms,
                "confidence":  trace.confidence_score,
                "cache_hit":   trace.cache_hit,
                "success":     success,
                "method":      trace.method,
                "ts":          datetime.now().isoformat(),
            })
            if len(self._window) > self.WINDOW_SIZE:
                self._window = self._window[-self.WINDOW_SIZE:]

            self._active.pop(trace.trace_id, None)

        status = "✅" if success else "❌"
        logger.info(
            "%s Trace [%s] %.0fms | conf=%.2f | cache=%s | errors=%d",
            status, trace.trace_id,
            trace.duration_ms or 0,
            trace.confidence_score,
            "HIT" if trace.cache_hit else "MISS",
            len(trace.errors),
        )
        return trace

    # ------------------------------------------------------------------
    def record_load_prediction(
        self,
        region: str,
        predicted_load_mw: float,
        features: Optional[Dict[str, Any]] = None,
        actual_load_mw: Optional[float] = None,
        forecast_id: Optional[int] = None,
        forecast_datetime: Optional[str] = None,
        horizon_hours: Optional[int] = None,
        degraded_mode: bool = False,
        method: str = "unknown",
    ) -> None:
        """Record a load prediction for drift monitoring and retrain policy."""

        region_key = (region or "default").strip().lower()
        predicted = _to_float(predicted_load_mw)
        if predicted is None:
            return

        feature_payload = {}
        for key, value in (features or {}).items():
            num = _to_float(value)
            if num is not None:
                feature_payload[str(key)] = num

        actual = _to_float(actual_load_mw)
        error_pct = None
        if actual is not None and actual > 0:
            error_pct = abs(actual - predicted) / actual

        entry = {
            "ts": datetime.now().isoformat(),
            "predicted_load_mw": predicted,
            "actual_load_mw": actual,
            "error_pct": error_pct,
            "forecast_id": int(forecast_id) if _to_float(forecast_id) is not None else None,
            "forecast_datetime": _to_iso_datetime(forecast_datetime),
            "horizon_hours": int(horizon_hours) if _to_float(horizon_hours) is not None else None,
            "features": feature_payload,
            "degraded_mode": bool(degraded_mode),
            "method": method,
        }

        with self._lock:
            window = self._drift_windows_by_region.setdefault(region_key, [])
            window.append(entry)
            if len(window) > self._drift_window_size:
                self._drift_windows_by_region[region_key] = window[-self._drift_window_size:]
                window = self._drift_windows_by_region[region_key]

            if region_key not in self._reference_profiles_by_region and len(window) >= self._drift_reference_min:
                self._reference_profiles_by_region[region_key] = self._build_reference_profile(
                    window[: self._drift_reference_min]
                )
                logger.info("Drift reference profile initialized for region=%s", region_key)

        self._persist_prediction_record(region_key=region_key, entry=entry)

    # ------------------------------------------------------------------
    def record_actual_load_observation(
        self,
        region: str,
        actual_load_mw: float,
        predicted_load_mw: Optional[float] = None,
        forecast_id: Optional[int] = None,
        forecast_datetime: Optional[str] = None,
        horizon_hours: Optional[int] = None,
        method: str = "actual_submission",
        features: Optional[Dict[str, Any]] = None,
        degraded_mode: bool = False,
    ) -> Dict[str, Any]:
        """Attach an actual load value to a prediction trace for KPI tracking.

        If ``predicted_load_mw`` is omitted, the latest region prediction that
        does not yet have an actual value is updated in-place.
        """

        region_key = (region or "default").strip().lower()
        actual = _to_float(actual_load_mw)
        if actual is None or actual <= 0:
            return {
                "success": False,
                "error": "actual_load_mw must be a positive numeric value",
                "region": region_key,
            }

        predicted = _to_float(predicted_load_mw)
        forecast_id_int = int(forecast_id) if _to_float(forecast_id) is not None else None
        forecast_datetime_iso = _to_iso_datetime(forecast_datetime)
        horizon_hours_int = int(horizon_hours) if _to_float(horizon_hours) is not None else None
        matched_existing = False
        match_method = "new_entry"

        with self._lock:
            window = self._drift_windows_by_region.setdefault(region_key, [])

            if forecast_id_int is not None:
                for entry in reversed(window):
                    entry_forecast_id = entry.get("forecast_id")
                    entry_actual = _to_float(entry.get("actual_load_mw"))
                    entry_pred = _to_float(entry.get("predicted_load_mw"))
                    if entry_actual is not None:
                        continue
                    if entry_forecast_id is None or int(entry_forecast_id) != forecast_id_int:
                        continue
                    if entry_pred is None:
                        continue
                    predicted = entry_pred
                    entry["actual_load_mw"] = actual
                    entry["error_pct"] = abs(actual - predicted) / actual
                    entry["actual_recorded_at"] = datetime.now().isoformat()
                    entry["actual_source_method"] = method
                    matched_existing = True
                    match_method = "forecast_id"
                    break
            elif forecast_datetime_iso and horizon_hours_int is not None:
                for entry in reversed(window):
                    entry_dt = _to_iso_datetime(entry.get("forecast_datetime"))
                    entry_h = _to_float(entry.get("horizon_hours"))
                    entry_actual = _to_float(entry.get("actual_load_mw"))
                    entry_pred = _to_float(entry.get("predicted_load_mw"))
                    if entry_actual is not None:
                        continue
                    if entry_dt != forecast_datetime_iso:
                        continue
                    if entry_h is None or int(entry_h) != horizon_hours_int:
                        continue
                    if entry_pred is None:
                        continue
                    predicted = entry_pred
                    entry["actual_load_mw"] = actual
                    entry["error_pct"] = abs(actual - predicted) / actual
                    entry["actual_recorded_at"] = datetime.now().isoformat()
                    entry["actual_source_method"] = method
                    matched_existing = True
                    match_method = "composite_key"
                    break
            elif predicted is None:
                for entry in reversed(window):
                    entry_pred = _to_float(entry.get("predicted_load_mw"))
                    entry_actual = _to_float(entry.get("actual_load_mw"))
                    if entry_pred is None or entry_actual is not None:
                        continue
                    predicted = entry_pred
                    entry["actual_load_mw"] = actual
                    entry["error_pct"] = abs(actual - predicted) / actual
                    entry["actual_recorded_at"] = datetime.now().isoformat()
                    entry["actual_source_method"] = method
                    matched_existing = True
                    match_method = "latest_unmatched_fallback"
                    break

        if predicted is None:
            return {
                "success": False,
                "error": "No unmatched prediction found for region; provide predicted_load_mw explicitly",
                "region": region_key,
            }

        if not matched_existing:
            self.record_load_prediction(
                region=region_key,
                predicted_load_mw=predicted,
                actual_load_mw=actual,
                forecast_id=forecast_id_int,
                forecast_datetime=forecast_datetime_iso,
                horizon_hours=horizon_hours_int,
                features=features,
                degraded_mode=degraded_mode,
                method=method,
            )

        return {
            "success": True,
            "region": region_key,
            "predicted_load_mw": predicted,
            "actual_load_mw": actual,
            "forecast_id": forecast_id_int,
            "forecast_datetime": forecast_datetime_iso,
            "horizon_hours": horizon_hours_int,
            "match_method": match_method,
            "error_pct": round(abs(actual - predicted) / actual, 6),
            "matched_existing_prediction": matched_existing,
            "recorded_at": datetime.now().isoformat(),
        }

    # ------------------------------------------------------------------
    def compute_forecast_health_metrics(
        self,
        region: str = "all",
        window_size: int = 200,
        high_load_quantile: float = 0.90,
    ) -> Dict[str, Any]:
        """Compute business-facing quality KPIs from recent matched pairs."""

        region_key = (region or "all").strip().lower()
        window_size = max(int(window_size or 1), 1)
        high_load_quantile = min(max(float(high_load_quantile), 0.5), 0.99)

        with self._lock:
            if region_key == "all":
                rows = []
                for values in self._drift_windows_by_region.values():
                    rows.extend(values)
            else:
                rows = list(self._drift_windows_by_region.get(region_key, []))

        valid_rows = []
        for row in rows:
            predicted = _to_float(row.get("predicted_load_mw"))
            actual = _to_float(row.get("actual_load_mw"))
            if predicted is None or actual is None or actual <= 0:
                continue
            valid_rows.append(
                {
                    "predicted": predicted,
                    "actual": actual,
                    "degraded_mode": bool(row.get("degraded_mode")),
                }
            )

        if not valid_rows:
            return {
                "available": False,
                "region": region_key,
                "sample_count": 0,
                "message": "No matched predicted/actual records available yet",
                "generated_at": datetime.now().isoformat(),
            }

        recent = valid_rows[-window_size:]
        sample_count = len(recent)

        errors_mw = [row["predicted"] - row["actual"] for row in recent]
        abs_errors_mw = [abs(v) for v in errors_mw]
        ape_pct = [(abs(row["predicted"] - row["actual"]) / row["actual"]) * 100.0 for row in recent]

        sorted_actuals = sorted(row["actual"] for row in recent)
        q_index = int((len(sorted_actuals) - 1) * high_load_quantile)
        high_load_threshold = sorted_actuals[q_index]
        high_load_rows = [row for row in recent if row["actual"] >= high_load_threshold]

        peak_error_pct = 0.0
        high_load_miss_rate_pct = 0.0
        if high_load_rows:
            peak_error_pct = sum(
                (abs(row["predicted"] - row["actual"]) / row["actual"]) * 100.0
                for row in high_load_rows
            ) / len(high_load_rows)

            # A miss means demand crossed the high-load threshold but prediction did not.
            misses = sum(1 for row in high_load_rows if row["predicted"] < high_load_threshold)
            high_load_miss_rate_pct = (misses / len(high_load_rows)) * 100.0

        bias_mw = sum(errors_mw) / sample_count
        bias_pct = (sum((row["predicted"] - row["actual"]) / row["actual"] for row in recent) / sample_count) * 100.0
        mape_pct = sum(ape_pct) / sample_count
        rmse_mw = math.sqrt(sum(err * err for err in errors_mw) / sample_count)
        degraded_share_pct = (sum(1 for row in recent if row["degraded_mode"]) / sample_count) * 100.0

        return {
            "available": True,
            "region": region_key,
            "sample_count": sample_count,
            "window_size": window_size,
            "high_load_quantile": high_load_quantile,
            "high_load_threshold_mw": round(high_load_threshold, 3),
            "peak_error_pct": round(peak_error_pct, 3),
            "bias_mw": round(bias_mw, 3),
            "bias_pct": round(bias_pct, 3),
            "high_load_miss_rate_pct": round(high_load_miss_rate_pct, 3),
            "mape_pct": round(mape_pct, 3),
            "mae_mw": round(sum(abs_errors_mw) / sample_count, 3),
            "rmse_mw": round(rmse_mw, 3),
            "under_forecast_rate_pct": round((sum(1 for v in errors_mw if v < 0) / sample_count) * 100.0, 3),
            "over_forecast_rate_pct": round((sum(1 for v in errors_mw if v > 0) / sample_count) * 100.0, 3),
            "degraded_share_pct": round(degraded_share_pct, 3),
            "generated_at": datetime.now().isoformat(),
        }

    # ------------------------------------------------------------------
    def _build_reference_profile(self, entries: List[Dict]) -> Dict:
        """Build baseline profile from a stable historical slice."""

        pred_values = [e["predicted_load_mw"] for e in entries if _to_float(e.get("predicted_load_mw")) is not None]
        error_values = [e["error_pct"] for e in entries if _to_float(e.get("error_pct")) is not None]

        feature_by_key: Dict[str, List[float]] = {}
        for row in entries:
            for key, value in (row.get("features") or {}).items():
                if _to_float(value) is None:
                    continue
                feature_by_key.setdefault(key, []).append(float(value))

        feature_profile = {}
        for key, values in feature_by_key.items():
            if not values:
                continue
            mean_val = float(sum(values) / len(values))
            variance = sum((x - mean_val) ** 2 for x in values) / max(len(values), 1)
            std_val = math.sqrt(max(variance, 0.0))
            feature_profile[key] = {
                "mean": mean_val,
                "std": std_val,
            }

        pred_mean = float(sum(pred_values) / len(pred_values)) if pred_values else 0.0
        pred_var = sum((x - pred_mean) ** 2 for x in pred_values) / max(len(pred_values), 1) if pred_values else 0.0
        pred_std = math.sqrt(max(pred_var, 0.0))

        err_mean = float(sum(error_values) / len(error_values)) if error_values else None
        err_std = None
        if error_values:
            err_var = sum((x - err_mean) ** 2 for x in error_values) / max(len(error_values), 1)
            err_std = math.sqrt(max(err_var, 0.0))

        return {
            "created_at": datetime.now().isoformat(),
            "sample_size": len(entries),
            "prediction_mean": pred_mean,
            "prediction_std": pred_std,
            "error_mean": err_mean,
            "error_std": err_std,
            "features": feature_profile,
        }

    # ------------------------------------------------------------------
    def _compute_region_drift(self, region_key: str) -> Optional[Dict]:
        """Compute drift scores for a single region."""

        reference = self._reference_profiles_by_region.get(region_key)
        window = self._drift_windows_by_region.get(region_key, [])
        if not reference or len(window) < self._drift_reference_min:
            return None

        recent = window[-self._drift_reference_min :]
        recent_pred = [e["predicted_load_mw"] for e in recent if _to_float(e.get("predicted_load_mw")) is not None]
        if not recent_pred:
            return None

        recent_pred_mean = float(sum(recent_pred) / len(recent_pred))
        pred_den = max(reference.get("prediction_std") or 0.0, abs(reference.get("prediction_mean") or 0.0) * 0.05, 1.0)
        prediction_drift = abs(recent_pred_mean - (reference.get("prediction_mean") or 0.0)) / pred_den

        feature_scores: List[float] = []
        per_feature: Dict[str, float] = {}
        reference_features = reference.get("features", {})
        for feature_name, stats in reference_features.items():
            values = []
            for row in recent:
                raw = (row.get("features") or {}).get(feature_name)
                num = _to_float(raw)
                if num is not None:
                    values.append(num)
            if not values:
                continue
            cur_mean = float(sum(values) / len(values))
            ref_mean = float(stats.get("mean", 0.0))
            ref_std = float(stats.get("std", 0.0))
            den = max(ref_std, abs(ref_mean) * 0.10, 1.0)
            score = abs(cur_mean - ref_mean) / den
            feature_scores.append(score)
            per_feature[feature_name] = round(score, 4)

        feature_drift = float(sum(feature_scores) / len(feature_scores)) if feature_scores else 0.0

        recent_errors = [e["error_pct"] for e in recent if _to_float(e.get("error_pct")) is not None]
        error_drift = None
        if recent_errors and reference.get("error_mean") is not None:
            cur_err = float(sum(recent_errors) / len(recent_errors))
            ref_err = float(reference.get("error_mean") or 0.0)
            den = max(float(reference.get("error_std") or 0.0), max(ref_err, 0.01) * 0.30, 0.01)
            error_drift = abs(cur_err - ref_err) / den

        breaches = []
        if feature_drift >= self._feature_drift_threshold:
            breaches.append("feature_drift")
        if prediction_drift >= self._prediction_drift_threshold:
            breaches.append("prediction_drift")
        if error_drift is not None and error_drift >= self._error_drift_threshold:
            breaches.append("error_drift")

        degraded_rate = sum(1 for r in recent if r.get("degraded_mode")) / len(recent)

        return {
            "region": region_key,
            "window_size": len(recent),
            "feature_drift_score": round(feature_drift, 4),
            "prediction_drift_score": round(prediction_drift, 4),
            "error_drift_score": round(error_drift, 4) if error_drift is not None else None,
            "degraded_rate": round(degraded_rate, 4),
            "breaches": breaches,
            "per_feature_scores": per_feature,
            "thresholds": {
                "feature": self._feature_drift_threshold,
                "prediction": self._prediction_drift_threshold,
                "error": self._error_drift_threshold,
            },
            "generated_at": datetime.now().isoformat(),
        }

    # ------------------------------------------------------------------
    def evaluate_retrain_need(self, region: str = "all") -> Dict:
        """Evaluate drift policy and decide whether retraining should trigger."""

        with self._lock:
            now = time.time()
            if region and region.lower() != "all":
                target_regions = [(region or "default").strip().lower()]
            else:
                target_regions = sorted(self._drift_windows_by_region.keys())

            region_reports = []
            triggered_regions = []

            for region_key in target_regions:
                drift = self._compute_region_drift(region_key)
                if drift is None:
                    continue

                state = self._drift_state_by_region.setdefault(
                    region_key,
                    {
                        "consecutive_breaches": 0,
                        "last_triggered_at": None,
                    },
                )

                if drift["breaches"]:
                    state["consecutive_breaches"] += 1
                else:
                    state["consecutive_breaches"] = 0

                last_triggered = state.get("last_triggered_at")
                cooldown_elapsed = (
                    True
                    if last_triggered is None
                    else (now - float(last_triggered)) >= self._retrain_cooldown_seconds
                )

                should_trigger = (
                    bool(drift["breaches"])
                    and state["consecutive_breaches"] >= self._required_consecutive_breaches
                    and cooldown_elapsed
                )

                if should_trigger:
                    triggered_regions.append(region_key)
                    state["last_triggered_at"] = now

                region_reports.append(
                    {
                        **drift,
                        "consecutive_breaches": state["consecutive_breaches"],
                        "triggered": should_trigger,
                    }
                )

            decision = {
                "trigger_retrain": bool(triggered_regions),
                "regions_triggered": triggered_regions,
                "required_consecutive_breaches": self._required_consecutive_breaches,
                "cooldown_seconds": self._retrain_cooldown_seconds,
                "region_reports": region_reports,
                "generated_at": datetime.now().isoformat(),
            }
            self._last_retrain_check = decision
            self._persist_state_snapshot_locked()
            return decision

    # ------------------------------------------------------------------
    def register_retrain_result(
        self,
        region: str,
        success: bool,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Record retraining outcomes and reset breach counters on success."""

        region_key = (region or "default").strip().lower()
        event = {
            "region": region_key,
            "success": bool(success),
            "details": details or {},
            "timestamp": datetime.now().isoformat(),
        }

        with self._lock:
            self._retrain_events.append(event)
            if len(self._retrain_events) > 200:
                self._retrain_events = self._retrain_events[-200:]

            if success:
                state = self._drift_state_by_region.setdefault(
                    region_key,
                    {"consecutive_breaches": 0, "last_triggered_at": None},
                )
                state["consecutive_breaches"] = 0

            self._persist_state_snapshot_locked()

    # ------------------------------------------------------------------
    def get_retrain_status(self) -> Dict:
        """Return latest retrain policy status and recent retrain events."""

        with self._lock:
            state_snapshot = {
                region: {
                    "consecutive_breaches": info.get("consecutive_breaches", 0),
                    "last_triggered_at": info.get("last_triggered_at"),
                }
                for region, info in self._drift_state_by_region.items()
            }
            return {
                "last_check": self._last_retrain_check,
                "drift_state": state_snapshot,
                "recent_retrain_events": list(self._retrain_events[-20:]),
                "tracked_regions": sorted(self._drift_windows_by_region.keys()),
                "hydration": dict(self._last_hydration_meta),
            }

    # ------------------------------------------------------------------
    def hydrate_state_from_db(self, max_records: Optional[int] = None) -> Dict[str, Any]:
        """Restore prediction/drift/retrain state from DB-backed observability tables."""

        if not has_app_context():
            return {
                "success": False,
                "hydrated": False,
                "reason": "no_app_context",
                "records_loaded": 0,
            }

        try:
            from backend.models import (
                ObservabilityPredictionRecord,
                ObservabilityStateSnapshot,
            )
        except Exception as exc:
            logger.warning("⚠️ Observability hydration models unavailable: %s", exc)
            return {
                "success": False,
                "hydrated": False,
                "reason": "model_import_failed",
                "records_loaded": 0,
            }

        safe_limit = int(max_records or os.getenv("OBSERVABILITY_HYDRATE_MAX_RECORDS", "4000"))
        safe_limit = max(100, min(safe_limit, 20000))

        try:
            rows = (
                ObservabilityPredictionRecord.query
                .order_by(ObservabilityPredictionRecord.recorded_at.asc())
                .limit(safe_limit)
                .all()
            )
        except Exception as exc:
            logger.warning("⚠️ Failed reading observability prediction records: %s", exc)
            rows = []

        rebuilt_by_region: Dict[str, List[Dict[str, Any]]] = {}
        for row in rows:
            region_key = (row.region or "default").strip().lower()
            entry = {
                "ts": row.recorded_at.isoformat() if row.recorded_at else datetime.now().isoformat(),
                "predicted_load_mw": _to_float(row.predicted_load_mw),
                "actual_load_mw": _to_float(row.actual_load_mw),
                "error_pct": _to_float(row.error_pct),
                "forecast_id": row.forecast_id,
                "forecast_datetime": row.forecast_datetime.isoformat() if row.forecast_datetime else None,
                "horizon_hours": row.horizon_hours,
                "features": {},
                "degraded_mode": bool(row.degraded_mode),
                "method": row.method,
            }
            if row.features_json:
                try:
                    parsed = json.loads(row.features_json)
                    if isinstance(parsed, dict):
                        entry["features"] = parsed
                except Exception:
                    pass
            rebuilt_by_region.setdefault(region_key, []).append(entry)

        # Restore latest snapshot (reference profiles, drift counters, retrain events).
        snapshot_payload: Dict[str, Any] = {}
        try:
            snapshot = ObservabilityStateSnapshot.query.filter_by(
                state_key="ml_observability"
            ).first()
            if snapshot and snapshot.state_json:
                parsed = json.loads(snapshot.state_json)
                if isinstance(parsed, dict):
                    snapshot_payload = parsed
        except Exception as exc:
            logger.warning("⚠️ Failed reading observability state snapshot: %s", exc)

        with self._lock:
            self._drift_windows_by_region = {}
            for region_key, entries in rebuilt_by_region.items():
                self._drift_windows_by_region[region_key] = entries[-self._drift_window_size :]

            self._reference_profiles_by_region = (
                snapshot_payload.get("reference_profiles")
                if isinstance(snapshot_payload.get("reference_profiles"), dict)
                else {}
            )
            self._drift_state_by_region = (
                snapshot_payload.get("drift_state")
                if isinstance(snapshot_payload.get("drift_state"), dict)
                else {}
            )

            retrain_events = snapshot_payload.get("retrain_events")
            if isinstance(retrain_events, list):
                self._retrain_events = retrain_events[-200:]
            else:
                self._retrain_events = []

            self._last_retrain_check = (
                snapshot_payload.get("last_retrain_check")
                if isinstance(snapshot_payload.get("last_retrain_check"), dict)
                else None
            )

            self._last_hydration_meta = {
                "hydrated": True,
                "hydrated_at": datetime.now().isoformat(),
                "records_loaded": len(rows),
                "regions_loaded": sorted(self._drift_windows_by_region.keys()),
            }

        return {
            "success": True,
            "hydrated": True,
            "records_loaded": len(rows),
            "regions_loaded": sorted(rebuilt_by_region.keys()),
        }

    # ------------------------------------------------------------------
    def _persist_prediction_record(self, region_key: str, entry: Dict[str, Any]) -> None:
        """Persist one prediction/actual row for restart-safe observability state."""

        if os.getenv("OBSERVABILITY_DB_PERSIST", "true").strip().lower() != "true":
            return
        if not has_app_context():
            return

        try:
            from backend.models import db, ObservabilityPredictionRecord

            recorded_at = datetime.now()
            try:
                raw_ts = entry.get("ts")
                if raw_ts:
                    recorded_at = datetime.fromisoformat(str(raw_ts).replace("Z", "+00:00")).replace(tzinfo=None)
            except ValueError:
                recorded_at = datetime.now()

            forecast_datetime = None
            try:
                raw_forecast_dt = entry.get("forecast_datetime")
                if raw_forecast_dt:
                    forecast_datetime = datetime.fromisoformat(str(raw_forecast_dt).replace("Z", "+00:00")).replace(tzinfo=None)
            except ValueError:
                forecast_datetime = None

            row = ObservabilityPredictionRecord(
                region=(region_key or "default").strip().lower(),
                forecast_id=int(entry.get("forecast_id")) if _to_float(entry.get("forecast_id")) is not None else None,
                forecast_datetime=forecast_datetime,
                horizon_hours=int(entry.get("horizon_hours")) if _to_float(entry.get("horizon_hours")) is not None else None,
                predicted_load_mw=float(_to_float(entry.get("predicted_load_mw")) or 0.0),
                actual_load_mw=_to_float(entry.get("actual_load_mw")),
                error_pct=_to_float(entry.get("error_pct")),
                features_json=json.dumps(entry.get("features") or {}, sort_keys=True),
                degraded_mode=bool(entry.get("degraded_mode")),
                method=str(entry.get("method") or "unknown"),
                recorded_at=recorded_at,
            )
            db.session.add(row)
            db.session.commit()
        except Exception as exc:
            try:
                from backend.models import db
                db.session.rollback()
            except Exception:
                pass
            logger.debug("Observability prediction persistence skipped: %s", exc)

    # ------------------------------------------------------------------
    def _persist_state_snapshot_locked(self) -> None:
        """Persist drift/retrain state snapshot; caller should hold lock or accept eventual consistency."""

        if os.getenv("OBSERVABILITY_DB_PERSIST", "true").strip().lower() != "true":
            return
        if not has_app_context():
            return

        try:
            from backend.models import db, ObservabilityStateSnapshot

            payload = {
                "reference_profiles": self._reference_profiles_by_region,
                "drift_state": self._drift_state_by_region,
                "retrain_events": self._retrain_events[-200:],
                "last_retrain_check": self._last_retrain_check,
                "generated_at": datetime.now().isoformat(),
            }
            row = ObservabilityStateSnapshot.query.filter_by(state_key="ml_observability").first()
            if row is None:
                row = ObservabilityStateSnapshot(
                    state_key="ml_observability",
                    state_json=json.dumps(payload, default=str),
                    updated_at=datetime.utcnow(),
                )
                db.session.add(row)
            else:
                row.state_json = json.dumps(payload, default=str)
                row.updated_at = datetime.utcnow()
            db.session.commit()
        except Exception as exc:
            try:
                from backend.models import db
                db.session.rollback()
            except Exception:
                pass
            logger.debug("Observability state snapshot persistence skipped: %s", exc)

    # ------------------------------------------------------------------
    def get_dashboard_metrics(self) -> Dict:
        """Aggregate metrics for the monitoring API endpoint."""
        with self._lock:
            window = list(self._window)
            active_count = len(self._active)

        if not window:
            return {
                "summary":  {"total_predictions": 0, "active_traces": active_count},
                "latency":  {},
                "quality":  {},
                "methods":  {},
                "drift_retraining": self.get_retrain_status(),
                "window_size": 0,
                "generated_at": datetime.now().isoformat(),
            }

        total     = len(window)
        successes = [m for m in window if m["success"]]
        hits      = [m for m in window if m["cache_hit"]]

        durations    = [m["duration_ms"] for m in window if m["duration_ms"]]
        confidences  = [m["confidence"]  for m in window if m["confidence"] > 0]

        def pct(n: int) -> float:
            return round(n / total * 100, 1)

        def percentile(data: List[float], p: int) -> float:
            if not data:
                return 0.0
            idx = int(len(data) * p / 100)
            return round(sorted(data)[min(idx, len(data) - 1)], 1)

        method_counts: Dict[str, int] = {}
        for m in window:
            key = m.get("method", "unknown")
            method_counts[key] = method_counts.get(key, 0) + 1

        return {
            "summary": {
                "total_predictions": total,
                "success_rate_pct":  pct(len(successes)),
                "cache_hit_rate_pct": pct(len(hits)),
                "active_traces":     active_count,
            },
            "latency": {
                "avg_ms": round(sum(durations) / len(durations), 1) if durations else 0,
                "p50_ms": percentile(durations, 50),
                "p95_ms": percentile(durations, 95),
                "p99_ms": percentile(durations, 99),
            },
            "quality": {
                "avg_confidence": round(
                    sum(confidences) / len(confidences), 3
                ) if confidences else 0,
                "high_conf_rate_pct": round(
                    len([c for c in confidences if c >= 0.8]) /
                    len(confidences) * 100, 1
                ) if confidences else 0,
            },
            "methods":     method_counts,
            "drift_retraining": self.get_retrain_status(),
            "window_size": total,
            "generated_at": datetime.now().isoformat(),
        }

    # ------------------------------------------------------------------
    def _write_log(self, entry: Dict) -> None:
        try:
            with open(self._log_file, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, default=str) + "\n")
        except Exception as exc:
            logger.error("Failed to write trace log: %s", exc)


# ---------------------------------------------------------------------------
# Decorator helper
# ---------------------------------------------------------------------------

def trace_prediction(method_name: str):
    """
    Sync decorator that automatically starts/ends an observability trace.

    Usage:
        @trace_prediction("ensemble")
        def predict_weather_ensemble(self, location, days, ...):
            ...
    """
    def decorator(fn):
        @wraps(fn)
        def wrapper(self, *args, **kwargs):
            # Best-effort extraction of location / days
            location = kwargs.get("location") or (args[0] if args else "unknown")
            days     = kwargs.get("prediction_days") or kwargs.get("days") or (
                args[1] if len(args) > 1 else 3
            )

            trace = observability.start_trace(str(location), int(days), method_name)
            try:
                result = fn(self, *args, **kwargs)
                observability.end_trace(trace, success=True, result=result)
                if isinstance(result, dict):
                    result["trace_id"] = trace.trace_id
                return result
            except Exception as exc:
                trace.errors.append(str(exc))
                observability.end_trace(trace, success=False)
                raise
        return wrapper
    return decorator


# Global singleton
observability = MLObservabilityService()
