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
        return trace

    # Dashboard
    def get_dashboard_metrics(self) -> Dict:
        # Aggregates latency percentiles, success rates, and confidence scores from our rolling metrics window.
        with self._lock:
            window = list(self._window)
            active_count = len(self._active)

        if not window:
            return DashboardMetricsResponse(
                summary=DashboardSummaryMetrics(total_predictions=0, active_traces=active_count),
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


# Global singleton
observability = MLObservabilityService()
