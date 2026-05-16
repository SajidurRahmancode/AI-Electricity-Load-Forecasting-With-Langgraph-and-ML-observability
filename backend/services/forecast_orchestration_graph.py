"""LangGraph orchestration wrapper for numerical electricity forecasting."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, TypedDict

from backend.services.forecast_pipeline import ForecastPipeline

try:
    from langgraph.graph import END, StateGraph
except (ModuleNotFoundError, ImportError) as exc:
    END = None
    StateGraph = None
    _LANGGRAPH_IMPORT_ERROR = exc
else:
    _LANGGRAPH_IMPORT_ERROR = None

logger = logging.getLogger(__name__)


class ForecastOrchestraState(TypedDict, total=False):
    """Typed state dict returned by the orchestration wrapper."""

    location: str
    days: int
    forecast_temp: float
    forecast_humidity: float
    season: Optional[str]
    extra_kwargs: Dict[str, Any]

    pipeline_response: Dict[str, Any]
    trace_id: str
    error: Optional[str]


class ForecastOrchestrationGraph:
    """Minimal 2-node LangGraph orchestration around ForecastPipeline."""

    def __init__(
        self,
        *,
        service,
        observability_service: Any = None,
    ) -> None:
        """Store dependencies and compile a minimal LangGraph workflow."""
        self._service = service
        self._observability_service = observability_service
        # Validate that LangGraph is available at initialization time to fail fast if not properly configured
        if StateGraph is None or END is None:
            raise RuntimeError(
                "LangGraph is required for orchestration and no fallback is configured"
            ) from _LANGGRAPH_IMPORT_ERROR
        self._graph = self._create_graph()

    def run(
        self,
        *,
        location: str,
        days: int,
        forecast_temp: float,
        forecast_humidity: float,
        season: Optional[str],
        extra_kwargs: Optional[Dict[str, Any]] = None,
    ) -> ForecastOrchestraState:
        """Execute a 2-node LangGraph flow and return a stable state payload."""

        state: ForecastOrchestraState = {
            "location": location,
            "days": int(days),
            "forecast_temp": float(forecast_temp),
            "forecast_humidity": float(forecast_humidity),
            "season": season,
            "extra_kwargs": dict(extra_kwargs or {}),
            "pipeline_response": {},
            "trace_id": "",
            "error": None,
        }
        # Note: the graph nodes will mutate the state in-place, so we return the same state dict after execution with added response/error info
        obs_trace = None
        # Start an observability trace if the service is available and supports it; fail gracefully if not
        if self._observability_service and hasattr(self._observability_service, "start_trace"):
            try:
                obs_trace = self._observability_service.start_trace(
                    location=location,
                    days=int(days),
                    method="electricity_langgraph_orchestration",
                )
                state["trace_id"] = getattr(obs_trace, "trace_id", "") or ""
            except Exception as exc:
                logger.warning("Failed to start observability trace: %s", exc)
        # Execute the LangGraph workflow
        try:
            state = self._graph.invoke(state)
        except Exception as exc:
            logger.error("Forecast orchestration failed: %s", exc, exc_info=True)
            state["error"] = str(exc)
            state["pipeline_response"] = {
                "success": False,
                "error": f"Orchestration failed: {exc}",
                "degraded_mode": True,
                "degraded_reasons": ["orchestration_runtime_exception"],
            }
        # Ensure the final state always contains a well-formed response dict, even in degraded failure modes, to simplify downstream handling
        response = dict(state.get("pipeline_response") or {})
        # If the pipeline response is missing or malformed, create a standardized degraded response with error info
        if not response:
            response = {
                "success": False,
                "error": "Orchestration completed without a pipeline response",
                "degraded_mode": True,
                "degraded_reasons": ["missing_pipeline_response"],
            }
        response["orchestration_trace"] = {
            "trace_id": state.get("trace_id"),
        }
        state["pipeline_response"] = response
        # Determine success based on the presence of a successful pipeline response; this is a simplification and can be enhanced with more nuanced logic if needed
        success = bool((state.get("pipeline_response") or {}).get("success"))
        # End the observability trace with success/failure info if the service supports it; fail gracefully if not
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

    def _create_graph(self):
        """Build a minimal two-node graph: prepare_inputs -> run_pipeline."""
        workflow = StateGraph(ForecastOrchestraState)
        workflow.add_node("prepare_inputs", self._node_prepare_inputs)
        workflow.add_node("run_pipeline", self._node_run_pipeline)
        workflow.set_entry_point("prepare_inputs")
        workflow.add_edge("prepare_inputs", "run_pipeline")
        workflow.add_edge("run_pipeline", END)
        return workflow.compile()

    @staticmethod
    def _node_prepare_inputs(state: ForecastOrchestraState) -> ForecastOrchestraState:
        """Normalize request inputs before the pipeline run node executes."""
        state["days"] = int(state.get("days", 1))
        state["forecast_temp"] = float(state.get("forecast_temp", 20.0))
        state["forecast_humidity"] = float(state.get("forecast_humidity", 65.0))
        state["extra_kwargs"] = dict(state.get("extra_kwargs") or {})
        return state

    def _node_run_pipeline(self, state: ForecastOrchestraState) -> ForecastOrchestraState:
        """Run ForecastPipeline and store the final response in graph state."""
        pipe = ForecastPipeline(
            service=self._service,
            location=state["location"],
            days=state["days"],
            forecast_temp=state["forecast_temp"],
            forecast_humidity=state["forecast_humidity"],
            season=state.get("season"),
            **(state.get("extra_kwargs") or {}),
        )
        state["pipeline_response"] = pipe.run()
        return state

# Expose the graph and state types for external use if needed (for type annotations in the service or controllers)
__all__ = ["ForecastOrchestrationGraph", "ForecastOrchestraState"]
