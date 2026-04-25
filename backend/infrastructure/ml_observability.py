"""
ml_observability.py — MLOps prediction tracing and metrics.

Writes structured JSONL traces to logs/ml_predictions.jsonl.
Maintains a rolling 1 000-entry in-memory metrics window for the
monitoring dashboard.

Usage:
    from backend.infrastructure.ml_observability import observability

    trace = observability.start_trace(location, days, "ensemble")
    try:
        result = do_prediction(...)
        observability.end_trace(trace, success=True, result=result)
    except Exception as e:
        trace.errors.append(str(e))
        observability.end_trace(trace, success=False)
        raise
"""

import os
import json
import time
import hashlib
import logging
import threading
import math
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from functools import wraps
from typing import Any, Dict, List, Optional

from flask import has_app_context

from backend.helpers.utils import as_float
from backend.ml import drift_detection as _dd

logger = logging.getLogger(__name__)

LOG_DIR  = "logs"
LOG_FILE = os.path.join(LOG_DIR, "ml_predictions.jsonl")

# Local alias — identical to backend.utils.as_float (NaN/Inf safe).
_to_float = as_float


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

    # Ensemble breakdown
    methods_succeeded: int = 0
    methods_failed:    int = 0

    # Security
    security_risk_level:   str = "low"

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
                "success":     success,
                "method":      trace.method,
                "ts":          datetime.now().isoformat(),
            })
            if len(self._window) > self.WINDOW_SIZE:
                self._window = self._window[-self.WINDOW_SIZE:]

            self._active.pop(trace.trace_id, None)

        status = "✅" if success else "❌"
        logger.info(
            "%s Trace [%s] %.0fms | conf=%.2f | errors=%d",
            status, trace.trace_id,
            trace.duration_ms or 0,
            trace.confidence_score,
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
        max_age_hours: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Compute business-facing quality KPIs from recent matched pairs."""

        region_key = (region or "all").strip().lower()
        window_size = max(int(window_size or 1), 1)
        high_load_quantile = min(max(float(high_load_quantile), 0.5), 0.99)

        # Default recency: only use records from the last 7 days so stale
        # predictions from before model fixes don't pollute health metrics.
        if max_age_hours is None:
            max_age_hours = float(os.getenv("HEALTH_MAX_AGE_HOURS", "168"))
        cutoff = datetime.now() - timedelta(hours=max(0.1, float(max_age_hours)))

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
            # Apply recency filter: skip records older than max_age_hours
            ts_str = row.get("ts")
            if ts_str:
                try:
                    row_dt = datetime.fromisoformat(str(ts_str).replace("Z", "+00:00")).replace(tzinfo=None)
                    if row_dt < cutoff:
                        continue
                except (ValueError, TypeError):
                    pass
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
                "message": "No matched predicted/actual records available within the recency window",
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
        high_load_insufficient = False
        min_high_load_samples = max(5, int(sample_count * 0.05))
        if high_load_rows:
            peak_error_pct = sum(
                (abs(row["predicted"] - row["actual"]) / row["actual"]) * 100.0
                for row in high_load_rows
            ) / len(high_load_rows)

            # A miss means demand crossed the high-load threshold but prediction did not.
            misses = sum(1 for row in high_load_rows if row["predicted"] < high_load_threshold)
            if len(high_load_rows) >= min_high_load_samples:
                high_load_miss_rate_pct = (misses / len(high_load_rows)) * 100.0
            else:
                # Too few high-load samples for a reliable miss rate; report raw
                # ratio but flag it so downstream consumers can deweight the metric.
                high_load_miss_rate_pct = (misses / len(high_load_rows)) * 100.0
                high_load_insufficient = True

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
            "high_load_insufficient_sample": high_load_insufficient,
            "high_load_sample_count": len(high_load_rows),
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
        return _dd.build_reference_profile(entries)

    # ------------------------------------------------------------------
    def _compute_region_drift(self, region_key: str) -> Optional[Dict]:
        return _dd.compute_region_drift(
            region_key,
            self._reference_profiles_by_region.get(region_key),
            self._drift_windows_by_region.get(region_key, []),
            self._drift_reference_min,
            {"feature": self._feature_drift_threshold,
             "prediction": self._prediction_drift_threshold,
             "error": self._error_drift_threshold},
        )

    # ------------------------------------------------------------------
    def evaluate_retrain_need(self, region: str = "all") -> Dict:
        """Evaluate drift policy and decide whether retraining should trigger."""
        with self._lock:
            if region and region.lower() != "all":
                target_regions = [(region or "default").strip().lower()]
            else:
                target_regions = sorted(self._drift_windows_by_region.keys())

            decision = _dd.evaluate_retrain_decision(
                target_regions,
                self._drift_windows_by_region,
                self._reference_profiles_by_region,
                self._drift_state_by_region,
                self._drift_reference_min,
                {"feature": self._feature_drift_threshold,
                 "prediction": self._prediction_drift_threshold,
                 "error": self._error_drift_threshold},
                self._required_consecutive_breaches,
                self._retrain_cooldown_seconds,
            )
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
            return {"success": False, "hydrated": False, "reason": "no_app_context", "records_loaded": 0}

        safe_limit = int(max_records or os.getenv("OBSERVABILITY_HYDRATE_MAX_RECORDS", "4000"))
        rebuilt_by_region = _dd.load_predictions_from_db(safe_limit)
        snapshot_payload = _dd.load_state_snapshot_from_db()
        total_rows = sum(len(v) for v in rebuilt_by_region.values())

        with self._lock:
            self._drift_windows_by_region = {}
            for region_key, entries in rebuilt_by_region.items():
                self._drift_windows_by_region[region_key] = entries[-self._drift_window_size:]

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
            self._retrain_events = retrain_events[-200:] if isinstance(retrain_events, list) else []

            self._last_retrain_check = (
                snapshot_payload.get("last_retrain_check")
                if isinstance(snapshot_payload.get("last_retrain_check"), dict)
                else None
            )

            self._last_hydration_meta = {
                "hydrated": True,
                "hydrated_at": datetime.now().isoformat(),
                "records_loaded": total_rows,
                "regions_loaded": sorted(self._drift_windows_by_region.keys()),
            }

        return {
            "success": True,
            "hydrated": True,
            "records_loaded": total_rows,
            "regions_loaded": sorted(rebuilt_by_region.keys()),
        }

    # ------------------------------------------------------------------
    def _persist_prediction_record(self, region_key: str, entry: Dict[str, Any]) -> None:
        _dd.persist_prediction_record(region_key, entry)

    # ------------------------------------------------------------------
    def _persist_state_snapshot_locked(self) -> None:
        """Persist drift/retrain state snapshot; caller should hold lock."""
        _dd.persist_state_snapshot(
            self._reference_profiles_by_region,
            self._drift_state_by_region,
            self._retrain_events,
            self._last_retrain_check,
        )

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
# Global singleton
observability = MLObservabilityService()
