"""
ml_observability.py — MLOps prediction tracing and metrics.

Writes structured JSONL traces to logs/ml_predictions.jsonl.
Maintains a rolling 1 000-entry in-memory metrics window for the
monitoring dashboard.

Drift monitoring and retrain policy are delegated to:
- ``observability_drift.DriftMonitor``
- ``observability_retrain.RetrainPolicy``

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
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

LOG_DIR  = "logs"
LOG_FILE = os.path.join(LOG_DIR, "ml_predictions.jsonl")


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
    Thread-safe MLOps observability for the electricity prediction system.
    """

    WINDOW_SIZE = 1000

    def __init__(self, log_file: str = LOG_FILE) -> None:
        self._log_file = log_file
        self._lock     = threading.Lock()

        # Active (in-flight) traces
        self._active: Dict[str, PredictionTrace] = {}

        # Rolling metrics window
        self._window: List[Dict] = []

        # Drift and retraining policy state (shared with sub-modules)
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

        # Compose sub-modules
        from backend.infrastructure.observability_drift import DriftMonitor
        from backend.infrastructure.observability_retrain import RetrainPolicy

        self._drift = DriftMonitor(self)
        self._retrain = RetrainPolicy(self)

        # Ensure log directory exists
        os.makedirs(LOG_DIR, exist_ok=True)

        logger.info("📊 MLObservabilityService ready → %s", log_file)

    # ------------------------------------------------------------------
    # Tracing
    # ------------------------------------------------------------------

    def start_trace(
        self,
        location: str,
        days:     int,
        method:   str,
    ) -> PredictionTrace:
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

    def end_trace(
        self,
        trace:   PredictionTrace,
        success: bool = True,
        result:  Optional[Dict] = None,
    ) -> PredictionTrace:
        trace.finish()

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

        log_entry = {**trace.to_summary(), "_full": asdict(trace)}
        self._write_log(log_entry)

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
    # Dashboard
    # ------------------------------------------------------------------

    def get_dashboard_metrics(self) -> Dict:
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
    # Delegated: Drift monitoring
    # ------------------------------------------------------------------

    def record_load_prediction(self, **kwargs) -> None:
        return self._drift.record_load_prediction(**kwargs)

    def record_actual_load_observation(self, **kwargs) -> Dict[str, Any]:
        return self._drift.record_actual_load_observation(**kwargs)

    def compute_forecast_health_metrics(self, **kwargs) -> Dict[str, Any]:
        return self._drift.compute_forecast_health_metrics(**kwargs)

    # ------------------------------------------------------------------
    # Delegated: Retrain policy
    # ------------------------------------------------------------------

    def evaluate_retrain_need(self, region: str = "all") -> Dict:
        return self._retrain.evaluate_retrain_need(region=region)

    def register_retrain_result(self, **kwargs) -> None:
        return self._retrain.register_retrain_result(**kwargs)

    def get_retrain_status(self) -> Dict:
        return self._retrain.get_retrain_status()

    def hydrate_state_from_db(self, **kwargs) -> Dict[str, Any]:
        return self._retrain.hydrate_state_from_db(**kwargs)

    # ------------------------------------------------------------------
    # Internal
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
