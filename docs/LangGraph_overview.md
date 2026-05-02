# LangGraph Multi-Agent Weather Prediction System

## Overview

This Flask application now implements a sophisticated multi-agent weather prediction system using LangGraph, a powerful framework for building complex AI workflows. LangGraph enables us to create specialized AI agents that work together to provide more accurate and reliable weather predictions than a single AI model alone.

These multi-agent weather forecasts are also used upstream in the electricity load forecasting pipeline: the structured 3–14 day weather day-cards produced here feed into the `/api/forecast/electricity` and related `/api/forecast/*` endpoints that expose load predictions.

## What is LangGraph?

LangGraph is a framework for building multi-agent AI systems where different specialized agents collaborate to solve complex problems. It uses a graph-based approach where:

- **Nodes** represent different AI agents or processing steps
- **Edges** define the flow of information between agents
- **State** maintains shared data across all agents
- **Conditional routing** allows intelligent decision-making about which agent to use next

## Why Use Multi-Agent Architecture for Weather Prediction?

Weather prediction is inherently complex and benefits from multiple specialized perspectives:

1. **Data Collection Agent**: Specializes in gathering and validating weather data
2. **Pattern Analysis Agent**: Expert at identifying weather patterns and trends
3. **Meteorological Agent**: Applies scientific meteorological principles
4. **Confidence Assessment Agent**: Evaluates prediction reliability
5. **Prediction Generator**: Synthesises all agent outputs into structured forecast day cards (3–14 days)

This approach provides:
- **Higher Accuracy**: Multiple specialized agents provide diverse insights
- **Better Reliability**: Quality control and confidence assessment
- **Explainability**: Clear reasoning chain from each agent
- **Fault Tolerance**: If one agent fails, others can still provide predictions

## System Architecture

```mermaid
flowchart LR
    A[User Request] --> B["Flask Route /predict-langgraph"]
    B --> C[LangGraph Weather Service]
    C --> D[StateGraph Workflow]
    D --> E["5 Specialized Weather Agents"]

    subgraph E["5 Specialized Weather Agents"]
        direction TB
        E1[Data Collector] --> E2[Pattern Analyzer]
        E2 --> E3[Meteorologist]
        E3 --> E4[Confidence Assessor]
        E4 --> E5[Prediction Generator]
    end

    E5 --> F{Quality Check}
    F -->|Pass| G[Multi-Agent Prediction Response]
    F -->|Fail| E3
```

## Agent Workflow

The LangGraph system follows this intelligent workflow:

```mermaid
graph TD
    A[Start] --> B[Data Collection Agent]
    B --> C[Pattern Analysis Agent]
    C --> D[Meteorological Agent]
    D --> E[Confidence Assessment Agent]
    E --> F[Prediction Generator]
    F --> G{Quality Check}
    G -->|Pass| H[Return Prediction]
    G -->|Fail| I[Request Revision]
    I --> D
```

## Implementation Details

### 1. State Management

The system uses a shared state structure that all agents can access and modify:

```python
class WeatherAnalysisState(TypedDict):
    location: str
    date: str
    weather_data: Dict[str, Any]
    analysis_results: List[Dict[str, Any]]
    confidence_scores: Dict[str, float]
    final_prediction: Dict[str, Any]
    quality_flags: List[str]
    messages: List[Any]
```

### 2. Specialized Agents

Each agent has a specific role and expertise:

#### Data Collection Agent
```python
def data_collection_agent(state: WeatherAnalysisState):
    """Gathers and validates weather data from multiple sources"""
    # Collects current conditions, historical patterns, satellite data
    # Validates data quality and completeness
    # Updates state with clean, structured weather data
```

#### Pattern Analysis Agent
```python
def pattern_analysis_agent(state: WeatherAnalysisState):
    """Identifies weather patterns and trends"""
    # Analyzes seasonal patterns, pressure systems, temperature trends
    # Identifies anomalies or unusual weather patterns
    # Provides pattern-based predictions
```

#### Meteorological Agent
```python
def meteorological_agent(state: WeatherAnalysisState):
    """Applies scientific meteorological principles"""
    # Uses atmospheric physics and meteorological models
    # Analyzes pressure gradients, wind patterns, moisture content
    # Provides scientifically-grounded predictions
```

## API Integration

The LangGraph system integrates seamlessly with the existing Flask API:

### Current Endpoints

#### `/api/forecast/electricity` (Primary)
All electricity forecasts use the LangGraph orchestration graph by default (`USE_LANGGRAPH_ORCHESTRATION=true`). The orchestration graph wraps `ForecastPipeline` stages as LangGraph nodes.

#### `/api/forecast/electricity-orchestrated` (Explicit)
Always uses the 7-node orchestration graph with full tracing, regardless of env flag.

#### `/api/electricity/model-status`
Check electricity model availability and metadata.

## Service Integration

The LangGraph orchestration integrates with the forecast pipeline:

The forecast orchestration graph (`backend/services/forecast_orchestration_graph.py`) wraps the `ForecastPipeline` stages as LangGraph nodes. The `electricity_model_service` handles ML inference, while the orchestration graph manages conditional routing, JMA retry logic, and per-node tracing.

## Benefits of This Implementation

### 1. Enhanced Accuracy
- Multiple expert perspectives on weather prediction
- Cross-validation between agents reduces errors
- Quality control ensures reliable outputs

### 2. Improved Reliability  
- Confidence scoring for each prediction component
- Graceful degradation if some agents fail
- Fallback to traditional prediction methods

### 3. Better Explainability
- Clear reasoning chain from each specialized agent
- Detailed confidence metrics and quality assessments
- Transparent decision-making process

### 4. Scalability
- Easy to add new specialized agents
- Modular architecture allows independent agent improvements
- Configurable workflow routing

## Usage Examples

### Electricity Load Forecast
```javascript
// Frontend request
const response = await fetch('/api/forecast/electricity', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
        location: 'Tokyo',
        days: 7
    })
});

const result = await response.json();
console.log(result.predicted_avg_mw);       // Average MW prediction
console.log(result.orchestration_trace);    // Per-node timing and status
console.log(result.model_info);             // R2, MAPE, MAE metrics
```

Note: `Tokyo` is shown as an example location for reproducibility. Regional model quality depends on the historical data provided.

### Check Model Status
```javascript
const status = await fetch('/api/electricity/model-status');
const statusData = await status.json();
console.log(statusData);
```

## Error Handling and Fallbacks

The system includes robust error handling:

1. **LangGraph Orchestration** (Primary): 7-node graph with conditional routing and JMA retry logic
2. **Degraded Mode**: When model artifacts are missing, falls back to degraded path
3. **Statistical Analysis** (Final Fallback): Always works, returns structured predictions from historical data

Additional resilience:
- **JMA Retry Logic**: Up to 2 retries on live JMA scrape failure before falling back to defaults
- **Conditional Routing**: Model artifact availability determines full vs degraded execution path

## Forecast Orchestration Graph (ML Pipeline)

LangGraph orchestrates the **numerical MW prediction pipeline**. The current graph focuses on ML inference, data quality, and routing (full model vs. degraded path).

### Implementation

`backend/services/forecast_orchestration_graph.py` wraps the existing `ForecastPipeline` stages as 7 LangGraph nodes:

| Node | Wraps | Purpose |
|------|-------|---------|
| `resolve_weather` | JMA daily feature resolution | Fetch JMA data with retry logic (up to 2 retries) |
| `route_model_path` | Conditional routing logic | Decide "full_model" vs "degraded_path" based on model artifact + JMA quality |
| `run_predictions` | `_run_prediction_loop` | Day x hour loop via `service.predict()` |
| `aggregate_results` | `_aggregate` | Compute avg/peak/low from hourly results |
| `extract_metrics` | `_extract_model_metrics` | Pull R², MAPE, MAE from model artifact |
| `classify_degradation` | `_classify_degradation` | Split hard vs soft degradation reasons |
| `build_response` | `_build_response` | Assemble final response dict with `orchestration_trace` metadata |

### Graph Topology

```mermaid
flowchart TD
    W[resolve_weather] -->|JMA fail & retry < 2| W
    W --> R[route_model_path]
    R -->|full_model| P[run_predictions]
    R -->|degraded_path| P

    P --> Q{Empty results?}
    Q -->|Yes| B[build_response → END]
    Q -->|No| A[aggregate_results]
    A --> M[extract_metrics]
    M --> C[classify_degradation]
    C --> B
```

### Key Capabilities

- **Conditional Routing**: Model artifact availability + JMA weather quality determine full vs degraded execution path
- **JMA Retry Logic**: Up to 2 retries on live JMA scrape failure before falling back to defaults
- **ML Observability**: The graph wrapper calls `observability.start_trace()` / `end_trace()`, and each node emits timing data to `state["node_traces"]`
- **Linear Fallback**: If `langgraph` is not installed, `_run_linear()` executes the same nodes sequentially without the graph framework

### API Endpoints

- **`POST /api/forecast/electricity-orchestrated`** — Always uses the orchestration graph
- **`POST /api/forecast/electricity`** — Uses orchestration by default (`USE_LANGGRAPH_ORCHESTRATION=true` in `.env`); set to `false` to bypass
- **`POST /api/electricity/predict`** — Direct electricity model prediction endpoint

### Frontend Integration

All electricity forecasts use the LangGraph orchestrated endpoint. The response includes an `orchestration_trace` object rendered as a pipeline trace card with per-node timing bars, success/fail indicators, route decision badges, and JMA weather source labels.

### Response Enhancement

Orchestrated responses include an `orchestration_trace` object:

```json
{
  "orchestration_trace": {
    "trace_id": "abc123def456",
    "route_decision": "full_model",
    "jma_source": "jma_live",
    "jma_retry_count": 0,
    "node_traces": [
      {"node": "resolve_weather", "duration_ms": 120.5, "success": true},
      {"node": "route_model_path", "duration_ms": 0.8, "success": true},
      ...
    ]
  }
}
```

## Future Enhancements

### Potential Additional Agents
- **Climate Change Agent**: Analyzes long-term climate patterns
- **Extreme Weather Agent**: Specializes in severe weather detection
- **Agricultural Agent**: Focuses on farming-relevant weather factors
- **Aviation Agent**: Specialized for flight weather conditions

### Advanced Features
- **Learning System**: Agents improve based on prediction accuracy
- **Real-time Data Integration**: Continuous data stream processing
- **Ensemble Predictions**: Multiple prediction scenarios with probabilities
- **Geographic Specialization**: Location-specific agent expertise

## Technical Requirements

### Dependencies
- `langgraph`: Orchestration graph framework
- Existing Flask ecosystem (Flask, SQLAlchemy, etc.)

### Installation
```bash
# In the flasking virtual environment
pip install langgraph
```

### Environment Setup
The system automatically detects LangGraph availability and gracefully degrades if not installed:

```python
try:
    from langgraph.graph import StateGraph, END
    LANGGRAPH_AVAILABLE = True
except ImportError:
    LANGGRAPH_AVAILABLE = False
    # Falls back to traditional prediction methods
```

## Conclusion

The LangGraph multi-agent implementation transforms this Flask weather and electricity load forecasting application into a sophisticated AI system that leverages the power of specialized agents working together. This approach provides more accurate, reliable, and explainable weather predictions while simultaneously powering downstream load forecasts, all while maintaining compatibility with the existing application architecture.

The system demonstrates how modern AI frameworks like LangGraph can enhance traditional applications by introducing collaborative intelligence, where multiple specialized AI agents work together to solve complex problems more effectively than any single model could alone.