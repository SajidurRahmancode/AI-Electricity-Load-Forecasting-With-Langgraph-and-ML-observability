# We wrap our core numerical forecasting pipeline in a LangGraph state machine here
# to provide clear execution steps and structured observability tracking.

from __future__ import annotations

import logging
import sys
from typing import Any, Dict, Optional, TypedDict

from app.backend.services.forecast_pipeline import ForecastPipeline

logger = logging.getLogger(__name__)

# to avoid passing duplicates into ForecastPipeline.
_GRAPH_STATE_KEYS = ("location", "days", "forecast_temp", "forecast_humidity", "season")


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
        self._state_graph_cls = None
        self._end_token = None
        self._resolve_langgraph_runtime()
        self._graph = self._create_graph()

    def _resolve_langgraph_runtime(self) -> None:
        # Resolve LangGraph inside the live process to avoid stale module-level import state.
        try:
            from langgraph.graph import END as end_token, StateGraph as state_graph_cls
        except (ModuleNotFoundError, ImportError) as exc:
            raise RuntimeError(
                "LangGraph is required for orchestration"
                f" | interpreter={sys.executable}"
                f" | import_error={type(exc).__name__}: {exc}"
            ) from exc

        self._state_graph_cls = state_graph_cls
        self._end_token = end_token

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
        # Triggers the LangGraph workflow with strict hard-fail semantics.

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
        # Start an observability trace if the service is available.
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

        try:
            state = self._graph.invoke(state)

            response = dict(state.get("pipeline_response") or {})
            if not response:
                raise RuntimeError("Orchestration completed without a pipeline response")

            response["orchestration_trace"] = {
                "trace_id": state.get("trace_id"),
            }
            state["pipeline_response"] = response

            if not bool(response.get("success")):
                raise RuntimeError(response.get("error") or "Pipeline returned unsuccessful response")

            return state
        except Exception as exc:
            logger.error("Forecast orchestration failed: %s", exc, exc_info=True)
            state["error"] = str(exc)
            raise RuntimeError(f"Orchestration failed: {exc}") from exc
        finally:
            if self._observability_service and obs_trace and hasattr(self._observability_service, "end_trace"):
                try:
                    result = state.get("pipeline_response") or {"error": state.get("error")}
                    success = bool((state.get("pipeline_response") or {}).get("success"))
                    self._observability_service.end_trace(
                        obs_trace,
                        success=success,
                        result=result,
                    )
                except Exception as exc:
                    logger.warning("Failed to end observability trace: %s", exc)

    def _create_graph(self):
        # Assembles our simple LangGraph execution graph, pointing it directly at the pipeline run node.
        workflow = self._state_graph_cls(ForecastOrchestraState)
        workflow.add_node("run_pipeline", self._node_run_pipeline)
        workflow.set_entry_point("run_pipeline")
        workflow.add_edge("run_pipeline", self._end_token)
        return workflow.compile()

    def _node_run_pipeline(self, state: ForecastOrchestraState) -> ForecastOrchestraState:
        # Spins up a ForecastPipeline instance with the current state parameters and saves the results back to state.
        kwargs = dict(state.get("extra_kwargs") or {})
        # Remove keys the graph already tracks to avoid passing duplicates into ForecastPipeline
        for key in _GRAPH_STATE_KEYS:
            kwargs.pop(key, None)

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
