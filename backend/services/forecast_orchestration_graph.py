# We wrap our core numerical forecasting pipeline in a LangGraph state machine here
# to provide clear execution steps and structured observability tracking.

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
    # Defines the exact structure of the data flowing through our LangGraph orchestration nodes.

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
    # Manages the execution flow of our forecast pipeline using LangGraph, ensuring every run is tracked.

    def __init__(
        self,
        *,
        service,
        observability_service: Any = None,
    ) -> None:
        # Wires up our model and observability services, failing immediately if LangGraph isn't installed.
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
        # Triggers the LangGraph workflow, handling observability traces and catching any unexpected runtime errors.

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
        success = bool(response.get("success"))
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
        # Assembles our simple LangGraph execution graph, pointing it directly at the pipeline run node.
        workflow = StateGraph(ForecastOrchestraState)
        workflow.add_node("run_pipeline", self._node_run_pipeline)
        workflow.set_entry_point("run_pipeline")
        workflow.add_edge("run_pipeline", END)
        return workflow.compile()

    def _node_run_pipeline(self, state: ForecastOrchestraState) -> ForecastOrchestraState:
        # Spins up a ForecastPipeline instance with the current state parameters and saves the results back to state.
        kwargs = dict(state.get("extra_kwargs") or {})
        kwargs.pop("forecast_temp", None)
        kwargs.pop("forecast_humidity", None)
        kwargs.pop("location", None)
        kwargs.pop("days", None)
        kwargs.pop("season", None)

        pipe = ForecastPipeline(
            service=self._service,
            location=state["location"],
            days=state["days"],
            forecast_temp=state["forecast_temp"],
            forecast_humidity=state["forecast_humidity"],
            season=state.get("season"),
            **kwargs,
        )
        state["pipeline_response"] = pipe.run()
        return state

# Expose the graph and state types for external use if needed (for type annotations in the service or controllers)
__all__ = ["ForecastOrchestrationGraph", "ForecastOrchestraState"]
