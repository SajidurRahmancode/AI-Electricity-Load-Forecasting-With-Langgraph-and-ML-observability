"""LangGraph orchestration wrapper for numerical electricity forecasting."""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, List, Optional, TypedDict

from backend.services.forecast_pipeline import ForecastPipeline

try:
    from backend.infrastructure.jma_weather_features import resolve_jma_daily_forecasts
except Exception:
    resolve_jma_daily_forecasts = None

try:
    from langgraph.graph import END, StateGraph
except Exception:
    END = None
    StateGraph = None

logger = logging.getLogger(__name__)

_NODE_TO_AGENT = {
    "resolve_weather": "data_collection",
    "route_model_path": "pattern_analysis",
    "run_predictions": "meteorological",
    "aggregate_results": "confidence_assessment",
    "extract_metrics": "confidence_assessment",
    "classify_degradation": "quality_control",
    "build_response": "quality_control",
}

_NODE_PROGRESS = {
    "resolve_weather": 0.15,
    "route_model_path": 0.25,
    "run_predictions": 0.55,
    "aggregate_results": 0.70,
    "extract_metrics": 0.80,
    "classify_degradation": 0.90,
    "build_response": 1.00,
}


class ForecastOrchestraState(TypedDict, total=False):
    # Inputs
    location: str
    days: int
    forecast_temp: float
    forecast_humidity: float
    season: Optional[str]
    extra_kwargs: Dict[str, Any]
    workflow_id: Optional[str]

    # Stage outputs
    jma_resolved: bool
    jma_daily_features: List[Dict[str, Any]]
    jma_source: str
    jma_retry_count: int

    prediction_results: List[float]
    hourly_series: List[Dict[str, Any]]
    slot_details: List[Dict[str, Any]]
    aggregation: Dict[str, float]
    model_metrics: Dict[str, Any]
    degradation: Dict[str, Any]

    # Routing / control flow
    route_decision: str
    pipeline_response: Dict[str, Any]
    retry_weather: bool

    # Observability
    trace_id: str
    node_traces: List[Dict[str, Any]]
    error: Optional[str]

    # Internal objects
    _pipeline: Any
    _observability_trace: Any


class ForecastOrchestrationGraph:
    """LangGraph wrapper that orchestrates existing ForecastPipeline stages."""

    def __init__(
        self,
        *,
        service,
        websocket_service: Any = None,
        observability_service: Any = None,
    ) -> None:
        self._service = service
        self._websocket_service = websocket_service
        self._observability_service = observability_service
        self._graph = self._create_graph() if StateGraph and END else None

    def run(
        self,
        *,
        location: str,
        days: int,
        forecast_temp: float,
        forecast_humidity: float,
        season: Optional[str],
        extra_kwargs: Optional[Dict[str, Any]] = None,
        workflow_id: Optional[str] = None,
    ) -> ForecastOrchestraState:
        """Execute the orchestration graph and return final state."""

        state: ForecastOrchestraState = {
            "location": location,
            "days": int(days),
            "forecast_temp": float(forecast_temp),
            "forecast_humidity": float(forecast_humidity),
            "season": season,
            "extra_kwargs": dict(extra_kwargs or {}),
            "workflow_id": workflow_id,
            "jma_resolved": False,
            "jma_daily_features": [],
            "jma_source": "defaults",
            "jma_retry_count": 0,
            "prediction_results": [],
            "hourly_series": [],
            "slot_details": [],
            "aggregation": {},
            "model_metrics": {},
            "degradation": {},
            "route_decision": "full_model",
            "pipeline_response": {},
            "retry_weather": False,
            "trace_id": "",
            "node_traces": [],
            "error": None,
        }

        if state["extra_kwargs"].get("jma_daily_features"):
            state["jma_daily_features"] = state["extra_kwargs"]["jma_daily_features"]

        obs_trace = None
        if self._observability_service and hasattr(self._observability_service, "start_trace"):
            try:
                obs_trace = self._observability_service.start_trace(
                    location=location,
                    days=int(days),
                    method="electricity_langgraph_orchestration",
                )
                state["trace_id"] = getattr(obs_trace, "trace_id", "") or ""
                state["_observability_trace"] = obs_trace
            except Exception as exc:
                logger.warning("Failed to start observability trace: %s", exc)

        try:
            if self._graph is not None:
                state = self._graph.invoke(state)
            else:
                state = self._run_linear(state)

            if not state.get("pipeline_response"):
                state["pipeline_response"] = {
                    "success": False,
                    "error": "Orchestration completed without a pipeline response",
                    "degraded_mode": True,
                    "degraded_reasons": ["missing_pipeline_response"],
                }
        except Exception as exc:
            logger.error("Forecast orchestration failed: %s", exc, exc_info=True)
            state["error"] = str(exc)
            state["pipeline_response"] = {
                "success": False,
                "error": f"Orchestration failed: {exc}",
                "degraded_mode": True,
                "degraded_reasons": ["orchestration_runtime_exception"],
            }

        success = bool((state.get("pipeline_response") or {}).get("success"))
        if self._observability_service and obs_trace and hasattr(self._observability_service, "end_trace"):
            try:
                self._observability_service.end_trace(
                    obs_trace,
                    success=success,
                    result=state.get("pipeline_response"),
                )
            except Exception as exc:
                logger.warning("Failed to end observability trace: %s", exc)

        return state

    # ------------------------------------------------------------------
    # Graph creation and linear fallback
    # ------------------------------------------------------------------

    def _create_graph(self):
        workflow = StateGraph(ForecastOrchestraState)

        workflow.add_node("resolve_weather", self._wrap_node("resolve_weather", self._node_resolve_weather))
        workflow.add_node("route_model_path", self._wrap_node("route_model_path", self._node_route_model_path))
        workflow.add_node("run_predictions", self._wrap_node("run_predictions", self._node_run_predictions))
        workflow.add_node("aggregate_results", self._wrap_node("aggregate_results", self._node_aggregate_results))
        workflow.add_node("extract_metrics", self._wrap_node("extract_metrics", self._node_extract_metrics))
        workflow.add_node("classify_degradation", self._wrap_node("classify_degradation", self._node_classify_degradation))
        workflow.add_node("build_response", self._wrap_node("build_response", self._node_build_response))

        workflow.set_entry_point("resolve_weather")

        workflow.add_conditional_edges(
            "resolve_weather",
            self._route_after_weather,
            {
                "retry": "resolve_weather",
                "next": "route_model_path",
            },
        )
        workflow.add_conditional_edges(
            "route_model_path",
            self._route_model_choice,
            {
                "full_model": "run_predictions",
                "degraded_path": "run_predictions",
            },
        )
        workflow.add_conditional_edges(
            "run_predictions",
            self._route_after_predictions,
            {
                "empty": "build_response",
                "continue": "aggregate_results",
            },
        )
        workflow.add_edge("aggregate_results", "extract_metrics")
        workflow.add_edge("extract_metrics", "classify_degradation")
        workflow.add_edge("classify_degradation", "build_response")
        workflow.add_edge("build_response", END)

        return workflow.compile()

    def _run_linear(self, state: ForecastOrchestraState) -> ForecastOrchestraState:
        # Retry loop for weather resolution in environments without LangGraph.
        while True:
            state = self._wrap_node("resolve_weather", self._node_resolve_weather)(state)
            if not state.get("retry_weather"):
                break

        state = self._wrap_node("route_model_path", self._node_route_model_path)(state)
        state = self._wrap_node("run_predictions", self._node_run_predictions)(state)

        if not state.get("prediction_results"):
            return self._wrap_node("build_response", self._node_build_response)(state)

        state = self._wrap_node("aggregate_results", self._node_aggregate_results)(state)
        state = self._wrap_node("extract_metrics", self._node_extract_metrics)(state)
        state = self._wrap_node("classify_degradation", self._node_classify_degradation)(state)
        state = self._wrap_node("build_response", self._node_build_response)(state)
        return state

    # ------------------------------------------------------------------
    # Node wrappers and routing functions
    # ------------------------------------------------------------------

    def _wrap_node(self, node_name: str, handler):
        def _runner(state: ForecastOrchestraState) -> ForecastOrchestraState:
            start = time.perf_counter()
            self._broadcast_node(node_name, state, "running", f"Starting {node_name}")

            success = True
            error_message = None
            try:
                state = handler(state)
            except Exception as exc:
                success = False
                error_message = str(exc)
                state["error"] = error_message
                raise
            finally:
                duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
                node_trace = {
                    "node": node_name,
                    "duration_ms": duration_ms,
                    "success": success,
                    "error": error_message,
                    "ts": time.time(),
                }
                state.setdefault("node_traces", []).append(node_trace)

                obs_trace = state.get("_observability_trace")
                if obs_trace is not None and hasattr(obs_trace, "add_agent"):
                    try:
                        obs_trace.add_agent(
                            name=node_name,
                            duration_ms=duration_ms,
                            success=success,
                            model="forecast_pipeline",
                            output_len=len(str(node_trace)),
                        )
                    except Exception:
                        pass

                final_status = "completed" if success else "error"
                message = f"Completed {node_name}" if success else f"Failed {node_name}: {error_message}"
                self._broadcast_node(node_name, state, final_status, message)

            return state

        return _runner

    @staticmethod
    def _route_after_weather(state: ForecastOrchestraState) -> str:
        return "retry" if state.get("retry_weather") else "next"

    @staticmethod
    def _route_model_choice(state: ForecastOrchestraState) -> str:
        return state.get("route_decision") or "full_model"

    @staticmethod
    def _route_after_predictions(state: ForecastOrchestraState) -> str:
        return "empty" if not state.get("prediction_results") else "continue"

    # ------------------------------------------------------------------
    # Concrete node implementations
    # ------------------------------------------------------------------

    def _node_resolve_weather(self, state: ForecastOrchestraState) -> ForecastOrchestraState:
        extras = dict(state.get("extra_kwargs") or {})
        provided_daily = extras.get("jma_daily_features")

        state["retry_weather"] = False

        if provided_daily:
            state["jma_daily_features"] = list(provided_daily)
            state["jma_resolved"] = True
            state["jma_source"] = "request_or_upstream"
            return state

        if resolve_jma_daily_forecasts is None:
            state["jma_daily_features"] = []
            state["jma_resolved"] = False
            state["jma_source"] = "defaults"
            return state

        try:
            jma_result = resolve_jma_daily_forecasts(
                location=state["location"],
                days=state["days"],
                max_staleness_hours=float(os.getenv("JMA_STALENESS_HOURS", "2.0")),
            )
            if jma_result and (jma_result.get("day_features") or []):
                day_features = list(jma_result.get("day_features") or [])
                state["jma_daily_features"] = day_features
                state["jma_resolved"] = True
                state["jma_source"] = str(jma_result.get("_weather_source") or "jma_live")
                extras["jma_daily_features"] = day_features
                state["extra_kwargs"] = extras
                return state

            retry_count = int(state.get("jma_retry_count") or 0)
            if retry_count < 2:
                state["jma_retry_count"] = retry_count + 1
                state["retry_weather"] = True
            state["jma_daily_features"] = []
            state["jma_resolved"] = False
            state["jma_source"] = "defaults"
            return state
        except Exception as exc:
            retry_count = int(state.get("jma_retry_count") or 0)
            if retry_count < 2:
                state["jma_retry_count"] = retry_count + 1
                state["retry_weather"] = True
            else:
                state["error"] = f"JMA resolution failed: {exc}"

            state["jma_daily_features"] = []
            state["jma_resolved"] = False
            state["jma_source"] = "defaults"
            return state

    def _node_route_model_path(self, state: ForecastOrchestraState) -> ForecastOrchestraState:
        model_ready = bool(self._service._load())
        has_reliable_weather = state.get("jma_source") != "defaults"

        if model_ready and has_reliable_weather:
            state["route_decision"] = "full_model"
        else:
            state["route_decision"] = "degraded_path"
        return state

    def _node_run_predictions(self, state: ForecastOrchestraState) -> ForecastOrchestraState:
        pipe = ForecastPipeline(
            service=self._service,
            location=state["location"],
            days=state["days"],
            forecast_temp=state["forecast_temp"],
            forecast_humidity=state["forecast_humidity"],
            season=state.get("season"),
            **(state.get("extra_kwargs") or {}),
        )

        pipe._resolve_jma_weather()
        pipe._run_prediction_loop()

        state["_pipeline"] = pipe
        state["prediction_results"] = list(pipe._results)
        state["slot_details"] = list(pipe._slot_details)
        state["hourly_series"] = list(pipe._hourly_series)

        if not state["prediction_results"]:
            state["pipeline_response"] = pipe._build_empty_response()

        return state

    def _node_aggregate_results(self, state: ForecastOrchestraState) -> ForecastOrchestraState:
        pipe = state.get("_pipeline")
        if not pipe:
            return state
        pipe._aggregate()
        state["aggregation"] = {
            "avg": pipe._avg,
            "peak": pipe._peak,
            "low": pipe._low,
        }
        return state

    def _node_extract_metrics(self, state: ForecastOrchestraState) -> ForecastOrchestraState:
        pipe = state.get("_pipeline")
        if not pipe:
            return state
        pipe._extract_model_metrics()
        state["model_metrics"] = {
            "r2": pipe._r2,
            "mape": pipe._mape_pct,
            "mae": pipe._mae_mw,
            "confidence_level": pipe._conf_level,
            "available": pipe._metrics_available,
        }
        return state

    def _node_classify_degradation(self, state: ForecastOrchestraState) -> ForecastOrchestraState:
        pipe = state.get("_pipeline")
        if not pipe:
            return state
        pipe._classify_degradation()
        state["degradation"] = {
            "degraded_mode": pipe._degraded_mode,
            "degraded_reasons": list(pipe._degraded_reasons),
            "data_quality_notes": list(pipe._data_quality_notes),
        }
        return state

    def _node_build_response(self, state: ForecastOrchestraState) -> ForecastOrchestraState:
        pipe = state.get("_pipeline")
        if pipe and not state.get("pipeline_response"):
            state["pipeline_response"] = pipe._build_response()

        response = dict(state.get("pipeline_response") or {})
        response["orchestration_trace"] = {
            "trace_id": state.get("trace_id"),
            "route_decision": state.get("route_decision"),
            "jma_source": state.get("jma_source"),
            "jma_retry_count": state.get("jma_retry_count", 0),
            "node_traces": state.get("node_traces", []),
        }

        workflow_id = state.get("workflow_id")
        if workflow_id:
            response["workflow_id"] = workflow_id

        state["pipeline_response"] = response
        return state

    # ------------------------------------------------------------------
    # WebSocket utility
    # ------------------------------------------------------------------

    def _broadcast_node(
        self,
        node_name: str,
        state: ForecastOrchestraState,
        status: str,
        message: str,
    ) -> None:
        if not self._websocket_service or not hasattr(self._websocket_service, "update_agent_status"):
            return

        workflow_id = state.get("workflow_id")
        if not workflow_id:
            return

        agent_key = _NODE_TO_AGENT.get(node_name, "quality_control")
        agent_id = f"{workflow_id}_{agent_key}"
        try:
            self._websocket_service.update_agent_status(
                agent_id=agent_id,
                status=status,
                progress=_NODE_PROGRESS.get(node_name, 0.0),
                message=message,
                data={"node": node_name},
            )
        except Exception as exc:
            logger.debug("WebSocket update skipped for %s: %s", node_name, exc)


__all__ = ["ForecastOrchestrationGraph", "ForecastOrchestraState"]
