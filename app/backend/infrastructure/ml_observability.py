# This module defines a thread-safe MLOps observability service that tracks detailed traces of each electricity load prediction request, 
# including timing, model used, confidence scores, and any errors. Traces are logged to a JSONL file for persistence, 
# while a rolling in-memory window of recent predictions is maintained to compute live dashboard metrics like latency percentiles and success rates.

import collections
import os
import json
import time
import hashlib
import logging
import threading
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

LOG_DIR  = "logs"
LOG_FILE = os.path.join(LOG_DIR, "ml_predictions.jsonl")


# Confidence score mapping for categorical confidence levels to numeric values
class ConfidenceScoreMapping(float, Enum):
    VERY_HIGH = 0.95
    HIGH = 0.80
    MEDIUM = 0.60
    LOW = 0.40
    VERY_LOW = 0.20


# Data classes for structured trace and dashboard metrics
@dataclass
class TraceSummaryPayload:
    trace_id: str
    location: str
    days: int
    method: str
    duration_ms: float
    model: str
    confidence: float
    agents_run: int
    errors: int
    success: bool

    def to_dict(self) -> dict:
        from dataclasses import asdict
        return asdict(self)

# this dataclass represents a single entry in our rolling metrics window, 
# which we use to compute live dashboard metrics without having to read the entire log file. 
# Each entry captures the duration, confidence, success status, method used, and timestamp of a prediction request.
@dataclass
class WindowMetricEntry:
    duration_ms: Optional[float]
    confidence: float
    success: bool
    method: str
    ts: str

    def to_dict(self) -> dict:
        from dataclasses import asdict
        return asdict(self)


@dataclass
class DashboardSummaryMetrics:
    total_predictions: int = 0
    success_rate_pct: float = 0.0
    active_traces: int = 0


@dataclass
class DashboardLatencyMetrics:
    avg_ms: float = 0.0
    p50_ms: float = 0.0
    p95_ms: float = 0.0
    p99_ms: float = 0.0


@dataclass
class DashboardQualityMetrics:
    avg_confidence: float = 0.0
    high_conf_rate_pct: float = 0.0


@dataclass
class DashboardMetricsResponse:
    summary: DashboardSummaryMetrics = field(default_factory=DashboardSummaryMetrics)
    latency: DashboardLatencyMetrics = field(default_factory=DashboardLatencyMetrics)
    quality: DashboardQualityMetrics = field(default_factory=DashboardQualityMetrics)
    methods: Dict[str, int] = field(default_factory=dict)
    drift_retraining: Dict = field(default_factory=dict)
    window_size: int = 0
    generated_at: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict:
        from dataclasses import asdict
        return asdict(self)


# Trace dataclass
@dataclass
class PredictionTrace:
    # Full trace for one prediction request.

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

    # Diagnostics
    errors:        List[str] = field(default_factory=list)
    warnings:      List[str] = field(default_factory=list)

    # Per-agent traces (LangGraph)
    agent_traces: List[Dict] = field(default_factory=list)

    def finish(self) -> None:
       # Stamp ``end_time`` and compute ``duration_ms`` from ``start_time``.
        self.end_time   = time.time()
        self.duration_ms = round((self.end_time - self.start_time) * 1000, 2)

    def to_summary(self) -> Dict:
       # Return a lightweight summary dict for dashboard display and JSONL logging.
        payload = TraceSummaryPayload(
            trace_id=self.trace_id,
            location=self.location,
            days=self.days,
            method=self.method,
            duration_ms=round(self.duration_ms or 0, 2),
            model=self.model_used,
            confidence=round(self.confidence_score, 3),
            agents_run=len(self.agent_traces),
            errors=len(self.errors),
            success=len(self.errors) == 0,
        )
        return payload.to_dict()



# Observability service

class MLObservabilityService:
    
    #Thread-safe MLOps observability for the electricity prediction system.


    WINDOW_SIZE = 1000
    # This class provides a thread-safe MLOps observability service for our electricity prediction system. 
    # It tracks detailed traces of each prediction request, including timing, model used, confidence scores, and any errors. 
    # Traces are logged to a JSONL file for persistence, while a rolling in-memory window of recent predictions is maintained to compute 
    # live dashboard metrics like latency percentiles and success rates.
    def __init__(self, log_file: str = LOG_FILE) -> None:
       
        self._log_file = log_file
        self._lock     = threading.Lock()

        # Active (in-flight) traces
        self._active: Dict[str, PredictionTrace] = {}

        # Rolling metrics window
        self._window: collections.deque = collections.deque(maxlen=self.WINDOW_SIZE)

        # Drift and retraining policy state (shared with sub-modules)
        self._drift_windows_by_region: Dict[str, List[Dict]] = {}
        self._reference_profiles_by_region: Dict[str, Dict] = {}
        self._drift_state_by_region: Dict[str, Dict] = {}
        self._retrain_events: List[Dict] = []

        # A forecast run records one entry per hour, so the count cap is only a
        # memory backstop; retention is primarily by age, because an actual can
        # only be matched once the forecast hour has passed.
        self._drift_window_size = int(os.getenv("DRIFT_WINDOW_SIZE", "20000"))
        self._drift_retention_days = int(os.getenv("DRIFT_RETENTION_DAYS", "30"))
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
        from app.backend.infrastructure.observability_drift import DriftMonitor
        from app.backend.infrastructure.observability_retrain import RetrainPolicy

        self._drift = DriftMonitor(self)
        self._retrain = RetrainPolicy(self)

        # Ensure log directory exists
        os.makedirs(LOG_DIR, exist_ok=True)

        logger.info("📊 MLObservabilityService ready → %s", log_file)

    # Tracing
    def start_trace(
        self,
        location: str,
        days:     int,
        method:   str,
    ) -> PredictionTrace:
        # Generates a unique tracking ID and registers a new prediction trace before execution starts.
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
        """Finalize a trace: compute duration, write JSONL log, update rolling window.

        Args:
            trace: The ``PredictionTrace`` returned by ``start_trace``.
            success: Whether the prediction completed without error.
            result: Optional prediction result dict used to extract confidence.

        Returns:
            The finalized trace (same object, mutated in place).
        """
        trace.finish()

        if result:
            conf = result.get("confidence_level") or result.get("confidence_score")
            if isinstance(conf, str):
                conf_map = {
                    "very high": ConfidenceScoreMapping.VERY_HIGH.value,
                    "high": ConfidenceScoreMapping.HIGH.value,
                    "medium": ConfidenceScoreMapping.MEDIUM.value,
                    "low": ConfidenceScoreMapping.LOW.value,
                    "very low": ConfidenceScoreMapping.VERY_LOW.value,
                }
                trace.confidence_score = conf_map.get(conf.lower(), 0.5)
            elif isinstance(conf, (int, float)):
                trace.confidence_score = float(conf)

            if not trace.model_used:
                trace.model_used = result.get("model_used", "")

        log_entry = {**trace.to_summary(), "_full": asdict(trace)}
        self._write_log(log_entry)
        # This means that if 
        with self._lock:
            entry = WindowMetricEntry(
                duration_ms=trace.duration_ms,
                confidence=trace.confidence_score,
                success=success,
                method=trace.method,
                ts=datetime.now().isoformat(),
            )
            self._window.append(entry.to_dict())

            self._active.pop(trace.trace_id, None)

        status = "✅" if success else "❌"
        logger.info(
            "%s Trace [%s] %.0fms | conf=%.2f | errors=%d",
            status, trace.trace_id,
            trace.duration_ms or 0,
            trace.confidence_score,
            len(trace.errors),
        )

        # Predictions are NOT recorded here. end_trace runs in the orchestration
        # graph's finally block, which completes before the controller persists
        # LoadForecast rows, so no forecast_id exists yet and every entry would
        # be permanently unmatchable against actual-load ingestion. The
        # controller records them after committing, via record_forecast_rows().
        return trace

    def record_forecast_rows(
        self,
        region: str,
        rows: List[Dict[str, Any]],
        method: str = "unknown",
        degraded_mode: bool = False,
    ) -> int:
        """Record committed forecast rows into the drift windows.

        Call this *after* the LoadForecast rows are committed, passing each
        row's database id. The id is what ``record_actual_load_observation``
        matches on, so recording before the commit (as end_trace used to) left
        every entry permanently unmatched.

        Each row accepts ``forecast_id``, ``forecast_datetime``,
        ``predicted_load_mw``, optional ``horizon_hours`` and optional
        ``features``.
        """
        # Use the same slug actual-load ingestion records under, otherwise
        # predictions and actuals land in two disjoint windows (for example
        # "tokyo area" vs "tokyo_area").
        try:
            from ml.models.model_registry import normalize_region_slug

            region_key = normalize_region_slug(region)
        except Exception:
            region_key = region

        entries = []
        for row in rows:
            predicted = row.get("predicted_load_mw")
            if predicted is None:
                continue
            entry = self.record_load_prediction(
                region=region_key,
                forecast_id=row.get("forecast_id"),
                forecast_datetime=row.get("forecast_datetime"),
                horizon_hours=row.get("horizon_hours"),
                predicted_load_mw=predicted,
                method=method,
                features=row.get("features") or {},
                degraded_mode=degraded_mode,
                # Batched into a single session below instead of one
                # open/insert/commit cycle per hourly row.
                persist=False,
            )
            if entry is not None:
                entries.append(entry)

        if entries:
            from ml.monitoring.drift_detection import persist_prediction_records

            persist_prediction_records(region_key, entries)
            logger.info(
                "Recorded %d forecast prediction(s) for region=%s",
                len(entries), region_key,
            )
        return len(entries)

    # Dashboard
    def get_dashboard_metrics(self) -> Dict:
        # Aggregates latency percentiles, success rates, and confidence scores from our rolling metrics window.
        with self._lock:
            window = list(self._window)
            active_count = len(self._active)

        if not window:
            return DashboardMetricsResponse(
                summary=DashboardSummaryMetrics(total_predictions=0, active_traces=active_count),
                drift_retraining=self.get_retrain_status(),
            ).to_dict()

        total     = len(window)
        successes = [m for m in window if m["success"]]

        durations    = sorted(m["duration_ms"] for m in window if m["duration_ms"])
        confidences  = [m["confidence"]  for m in window if m["confidence"] > 0]
        
        # This means that if the number of successfull predictions is n, 
        # then the success rate is n/total * 100. The same logic applies to other methods in
        # this function.
        def pct(n: int) -> float:
            return round(n / total * 100, 1)
        # This means that if we want to calculate the p-th percentile of the data,
        # we first sort the data and then take the element at the p-th position.
        def percentile(data: List[float], p: int) -> float:
            if not data:
                return 0.0
            idx = int(len(data) * p / 100)
            return round(data[min(idx, len(data) - 1)], 1)
        # This means that if we want to calculate the p-th percentile of the data,
        # we first sort the data and then take the element at the p-th position. Same logic
        # applies to other methods in this function.
        method_counts: Dict[str, int] = {}
        for m in window:
            key = m.get("method", "unknown")
            method_counts[key] = method_counts.get(key, 0) + 1

        res = DashboardMetricsResponse(
            summary=DashboardSummaryMetrics(
                total_predictions=total,
                success_rate_pct=pct(len(successes)),
                active_traces=active_count,
            ),
            latency=DashboardLatencyMetrics(
                avg_ms=round(sum(durations) / len(durations), 1) if durations else 0,
                p50_ms=percentile(durations, 50),
                p95_ms=percentile(durations, 95),
                p99_ms=percentile(durations, 99),
            ),
            quality=DashboardQualityMetrics(
                avg_confidence=round(
                    sum(confidences) / len(confidences), 3
                ) if confidences else 0,
                high_conf_rate_pct=round(
                    len([c for c in confidences if c >= 0.8]) /
                    len(confidences) * 100, 1
                ) if confidences else 0,
            ),
            methods=method_counts,
            drift_retraining=self.get_retrain_status(),
            window_size=total,
            generated_at=datetime.now().isoformat(),
        )
        return res.to_dict()

    # Internal

    def _write_log(self, entry: Dict) -> None:
        # Appends a completed prediction trace as a single line of JSON to our persistent log file.
        try:
            with open(self._log_file, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, default=str) + "\n")
        except Exception as exc:
            logger.error("Failed to write trace log: %s", exc)

    # ------------------------------------------------------------------
    # Delegated: Drift monitoring
    # ------------------------------------------------------------------

    def record_load_prediction(self, **kwargs):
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


# Global singleton
observability = MLObservabilityService()

def get_observability() -> MLObservabilityService:
    # FastAPI dependency injector to avoid direct singleton coupling in the API layer.
    return observability
