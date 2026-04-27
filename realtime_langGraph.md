> **ARCHIVED (2026-04-26)**: The WebSocket-based real-time agent monitoring described in this document was removed during the backend reorganization. The `websocket_service.py`, `langgraph_service.py`, and related services no longer exist. Real-time progress is now conveyed through the `orchestration_trace` object in HTTP responses. See [LangGraph_overview.md](LangGraph_overview.md) for current architecture.

# Real-Time LangGraph Multi-Agent Weather Prediction System (ARCHIVED)

## Table of Contents
1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Real-Time Implementation](#real-time-implementation)
4. [WebSocket Integration](#websocket-integration)
5. [Multi-Model Integration](#multi-model-integration)
6. [Groq Cloud Integration](#lm-studio-integration)
7. [Code Analysis](#code-analysis)
8. [API Integration](#api-integration)
9. [Performance Considerations](#performance-considerations)

## Overview

The Real-Time LangGraph Multi-Agent Weather Prediction System is a sophisticated implementation that combines the power of LangGraph's orchestration capabilities with real-time WebSocket communication, multi-model AI integration, and local Groq Cloud deployment. This system provides live monitoring and interaction with a 5-agent weather prediction workflow.

### Key Features
- **Real-time WebSocket Communication**: Live updates from 5 specialized AI agents
- **Multi-Agent Orchestration**: LangGraph coordinates data collection, pattern analysis, meteorological modeling, confidence assessment, and quality control
- **Multi-Model Support**: Integration with Groq Cloud (local Qwen3), Groq Cloud fallback, Gemini API, and LangChain
- **Live Dashboard**: Interactive web interface for monitoring agent progress
- **Background Processing**: Non-blocking execution with threaded workflows

## Architecture

```
┌─────────────────┐    WebSocket    ┌─────────────────┐
│   Frontend      │◄──────────────►│   WebSocket     │
│   Dashboard     │                │   Service       │
└─────────────────┘                └─────────────────┘
                                            │
                                    ┌───────┴───────┐
                                    │               │
                            ┌───────▼──────┐ ┌──────▼──────┐
                            │ Weather      │ │ LangGraph   │
                            │ Service      │ │ Service     │
                            └──────────────┘ └─────────────┘
                                    │               │
                            ┌───────▼───────┐       │
                            │ Multi-Model   │       │
                            │ Integration   │       │
                            │ - Groq Cloud   │       │
                            │ - Gemini API  │       │
                            │ - LangChain   │       │
                            └───────────────┘       │
                                                    │
                            ┌───────────────────────▼───────────────────────┐
                            │                LangGraph Agents                │
                            │ ┌─────────┐ ┌─────────┐ ┌─────────────────┐   │
                            │ │  Data   │ │Pattern  │ │ Meteorological  │   │
                            │ │Collection│ │Analysis │ │     Agent       │   │
                            │ └─────────┘ └─────────┘ └─────────────────┘   │
                            │ ┌─────────┐ ┌─────────┐                       │
                            │ │Confidence│ │Quality  │                       │
                            │ │Assessment│ │Control  │                       │
                            │ └─────────┘ └─────────┘                       │
                            └───────────────────────────────────────────────┘
```

## Real-Time Implementation

### Core Components

#### 1. WebSocket Service (`backend/websocket_service.py`)

The heart of real-time communication, managing bidirectional data flow between the frontend and backend agents.

```python
class LangGraphWebSocketService:
    def __init__(self, app: Flask = None):
        """Initialize WebSocket service for real-time agent monitoring"""
        self.app = app
        self.socketio = None
        self.active_workflows: Dict[str, WorkflowStatus] = {}
        self.active_agents: Dict[str, AgentStatus] = {}
        self.connected_clients: Dict[str, Dict[str, Any]] = {}
```

**Key Real-Time Features:**
- **Workflow Management**: Tracks active prediction workflows with unique IDs
- **Agent Status Monitoring**: Real-time status updates for all 5 agents
- **Client Connection Management**: Handles multiple concurrent WebSocket connections
- **Event Broadcasting**: Broadcasts agent progress to all connected clients

#### 2. Background Processing

Non-blocking execution ensures the WebSocket remains responsive while agents process predictions:

```python
def _start_background_prediction(self, workflow_id, city, days):
    """Start the actual prediction in a background thread"""
    import threading
    from backend.routes import weather_service
    
    def run_prediction():
        try:
            # Update workflow status - update directly and broadcast
            workflow = self.active_workflows.get(workflow_id)
            if workflow:
                workflow.status = 'running'
                workflow.progress = 0.1
                workflow.message = 'Starting weather prediction...'
                self.broadcast_workflow_status(workflow)
            
            # Access LangGraph service through weather service
            langgraph_service = weather_service.langgraph_service
            
            # Execute prediction with real-time updates
            result = langgraph_service.predict_weather_with_langgraph(
                location=city, 
                prediction_days=days,
                workflow_id=workflow_id  # Enables real-time agent broadcasting
            )
```

**Impact on Code Architecture:**
- **Threading Model**: Separates WebSocket communication from AI processing
- **Service Integration**: Direct access to weather service's LangGraph instance
- **Error Handling**: Comprehensive exception management with real-time error broadcasting
- **Progress Tracking**: Live progress updates throughout the prediction lifecycle

## WebSocket Integration

### Event System

The WebSocket implementation uses a comprehensive event system for real-time communication:

#### Client → Server Events
```python
@self.socketio.on('start_prediction')
def handle_start_prediction(data):
    """Handle prediction start request"""
    city = data.get('city', 'Tokyo')
    days = data.get('days', 7)
    
    # Create workflow with real-time tracking
    workflow_id = self.start_workflow(
        workflow_type='weather_prediction',
        params={'city': city, 'days': days}
    )
    
    # Start background prediction
    self._start_background_prediction(workflow_id, city, days)
```

#### Server → Client Events
```python
# Workflow status updates
self.socketio.emit('workflow_status', {
    'workflow_id': workflow_id,
    'status': 'running',
    'progress': 0.5,
    'agents': agent_statuses
})

# Individual agent updates
self.socketio.emit('agent_status', {
    'agent_id': agent_id,
    'name': 'Data Collection Agent',
    'status': 'processing',
    'progress': 0.7,
    'message': 'Collecting weather data from APIs'
})

# Prediction completion
self.socketio.emit('prediction_completed', {
    'workflow_id': workflow_id,
    'result': prediction_data,
    'city': city,
    'days': days
})
```

### Frontend Integration

The frontend dashboard (`frontend/templates/realtime_dashboard.html`) implements a reactive interface:

```javascript
// Real-time connection management
const socket = io();

// Listen for agent status updates
socket.on('agent_status', function(data) {
    updateAgentCard(data.agent_id, data);
    addLogEntry(`${data.name}: ${data.message}`, data.status);
});

// Handle prediction completion
socket.on('prediction_completed', function(data) {
    const resultHtml = `
        <div class="alert alert-success mt-3">
            <h5><i class="fas fa-check-circle"></i> Prediction Completed!</h5>
            <p><strong>City:</strong> ${data.city}</p>
            <details>
                <summary><strong>Detailed Results:</strong></summary>
                <pre>${JSON.stringify(data.result, null, 2)}</pre>
            </details>
        </div>
    `;
    $('#statusDisplay').append(resultHtml);
});
```

## Multi-Model Integration

### Model Hierarchy and Fallback System

The system implements a sophisticated multi-model architecture with intelligent fallbacks:

#### Primary: Groq Cloud Integration
```python
class GroqFallbackService:
    def __init__(self, base_url: str = "http://127.0.0.1:1234"):
        """Initialize Groq Cloud service for local LLM inference (Qwen3-14B)"""
        self.base_url = base_url
        self.client = None
        self.available = False
        self.model_name = None
        
    async def generate_response(self, prompt: str, context: dict = None) -> str:
        """Generate response using local Groq Cloud model"""
        try:
            response = await self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "You are a meteorological expert."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7,
                max_tokens=1000
            )
            return response.choices[0].message.content
        except Exception as e:
            self.logger.error(f"Groq Cloud generation failed: {e}")
            raise
```

#### Secondary: Gemini API
```python
class GeminiService:
    def __init__(self):
        """Initialize Gemini API service as backup"""
        self.api_key = os.getenv('GEMINI_API_KEY')
        self.available = self.api_key is not None
        
    def generate_weather_analysis(self, prompt: str) -> str:
        """Generate weather analysis using Gemini API"""
        if not self.available:
            raise Exception("Gemini API not available")
            
        # Implementation details...
```

#### Tertiary: Statistical Fallback
```python
def _generate_statistical_prediction(self, state: WeatherAnalysisState) -> str:
    """Fallback statistical prediction when AI models unavailable"""
    # Statistical analysis using historical data patterns
    # Mathematical models for weather prediction
    # Time series analysis and pattern recognition
```

### Model Selection Logic

The system automatically selects the best available model:

```python
async def _generate_response_with_fallback(self, prompt: str, agent_type: str) -> str:
    """Generate response with intelligent model fallback"""
    
    # Try Groq Cloud (local, fast, private)
    if self.groq_service and self.groq_service.available:
        try:
            response = await self.groq_service.generate_response(prompt)
            self._broadcast_agent_update(agent_type, "completed", 1.0, 
                                       f"Generated response using Groq Cloud ({self.groq_service.model_name})")
            return response
        except Exception as e:
            self.logger.warning(f"Groq Cloud failed, trying Gemini: {e}")
    
    # Fallback to Gemini API (cloud, reliable)
    if self.langchain_service and self.langchain_service.available:
        try:
            response = await self.langchain_service.generate_weather_analysis(prompt)
            self._broadcast_agent_update(agent_type, "completed", 1.0, 
                                       "Generated response using Gemini API")
            return response
        except Exception as e:
            self.logger.warning(f"Gemini API failed, using statistical fallback: {e}")
    
    # Final fallback: Statistical analysis
    return self._generate_statistical_prediction_for_agent(agent_type)
```

## Groq Cloud Integration

### Local LLM Deployment

Groq Cloud provides local inference capabilities, offering several advantages:

#### Benefits of Local Processing
- **Privacy**: Data never leaves the local environment
- **Speed**: No network latency for model inference
- **Cost**: No per-token charges for API usage
- **Reliability**: Independent of external service availability

#### Integration Implementation

```python
class GroqFallbackService:
    def __init__(self, base_url: str = "http://127.0.0.1:1234"):
        """Initialize connection to local Groq Cloud server"""
        self.base_url = base_url
        self.headers = {"Content-Type": "application/json"}
        self.session = requests.Session()
        
    def check_availability(self) -> bool:
        """Check if Groq Cloud is running and model is loaded"""
        try:
            response = self.session.get(f"{self.base_url}/v1/models", timeout=5)
            if response.status_code == 200:
                models = response.json().get('data', [])
                if models:
                    self.model_name = models[0]['id']
                    self.available = True
                    return True
        except Exception as e:
            self.logger.warning(f"Groq Cloud not available: {e}")
        return False
```

#### Agent-Specific Prompts

Each LangGraph agent uses specialized prompts optimized for their role:

```python
def _get_agent_prompt(self, agent_type: str, data: dict) -> str:
    """Get specialized prompts for each agent type"""
    
    prompts = {
        'data_collection': f"""
        As a meteorological data collection expert, analyze and validate weather data for {data['location']}.
        Current data: {data['weather_data']}
        Historical context: {data['historical_data']}
        
        Provide:
        1. Data quality assessment
        2. Missing data identification
        3. Anomaly detection
        4. Data source reliability evaluation
        """,
        
        'pattern_analysis': f"""
        As a weather pattern analysis specialist, identify trends and patterns in the data.
        Data for analysis: {data['collected_data']}
        Timeframe: {data['prediction_days']} days
        
        Analyze:
        1. Seasonal patterns
        2. Temperature trends
        3. Precipitation patterns
        4. Pressure system movements
        """,
        
        'meteorological': f"""
        As a meteorological modeling expert, apply advanced atmospheric physics.
        Current conditions: {data['current_conditions']}
        Atmospheric data: {data['atmospheric_data']}
        
        Generate:
        1. Atmospheric pressure analysis
        2. Wind pattern predictions
        3. Temperature gradient analysis
        4. Weather system evolution
        """
    }
    
    return prompts.get(agent_type, "Analyze the weather data provided.")
```

### Groq Cloud Real-Time Communication

The integration includes real-time status updates during Groq Cloud processing:

```python
async def _process_with_groq(self, agent_type: str, prompt: str) -> str:
    """Process agent request with Groq Cloud and real-time updates"""
    
    # Update agent status: starting Groq Cloud request
    self._broadcast_agent_update(agent_type, "processing", 0.3, 
                               f"Sending request to Groq Cloud ({self.groq_service.model_name})")
    
    # Make request to Groq Cloud
    response = await self.groq_service.generate_response(prompt)
    
    # Update agent status: processing complete
    self._broadcast_agent_update(agent_type, "completed", 1.0, 
                               f"Response received from Groq Cloud ({len(response)} characters)")
    
    return response
```

## Code Analysis

### Service Initialization Chain

The real-time system follows a specific initialization order to ensure proper integration:

```python
# 1. Base services initialization
weather_service = WeatherPredictionService()

# 2. Groq Cloud service initialization
groq_service = GroqFallbackService()
groq_service.check_availability()

# 3. LangChain integration (with Groq Cloud wrapper)
langchain_service = LangChainRAGService(groq_service=groq_service)

# 4. LangGraph multi-agent service (with WebSocket support)
langgraph_service = LangGraphWeatherService(
    weather_service=weather_service,
    groq_service=groq_service,
    langchain_service=langchain_service,
    websocket_service=websocket_service  # Real-time integration
)

# 5. WebSocket service initialization
websocket_service = LangGraphWebSocketService(app)
websocket_service.init_app(app)

# 6. Cross-service integration
weather_service.langgraph_service = langgraph_service
langgraph_service.websocket_service = websocket_service
```

### Real-Time Agent Broadcasting

Each agent broadcasts its progress in real-time:

```python
def _broadcast_agent_update(self, agent_type: str, status: str, progress: float, message: str):
    """Broadcast agent status update to WebSocket clients"""
    if self.websocket_service:
        try:
            agent_data = {
                'agent_id': f"{self.workflow_id}_{agent_type}",
                'name': self.agent_definitions[agent_type]['name'],
                'status': status,
                'progress': progress,
                'message': message,
                'timestamp': datetime.now().isoformat(),
                'model_used': self._get_current_model_info()
            }
            
            # Emit to all connected clients
            self.websocket_service.socketio.emit('agent_status', agent_data)
            
            # Update internal agent tracking
            if self.workflow_id in self.websocket_service.active_workflows:
                workflow = self.websocket_service.active_workflows[self.workflow_id]
                for agent in workflow.agents:
                    if agent.agent_id.endswith(agent_type):
                        agent.status = status
                        agent.progress = progress
                        agent.message = message
                        break
                        
        except Exception as e:
            self.logger.error(f"Failed to broadcast agent update: {e}")
```

### Error Handling and Resilience

The system implements comprehensive error handling with real-time error broadcasting:

```python
async def _execute_agent_with_resilience(self, agent_type: str, state: WeatherAnalysisState) -> str:
    """Execute agent with error handling and real-time updates"""
    max_retries = 3
    retry_count = 0
    
    while retry_count < max_retries:
        try:
            # Update status: attempting execution
            self._broadcast_agent_update(agent_type, "processing", 0.2, 
                                       f"Executing {agent_type} agent (attempt {retry_count + 1})")
            
            # Execute agent logic
            result = await self._execute_agent_logic(agent_type, state)
            
            # Success: broadcast completion
            self._broadcast_agent_update(agent_type, "completed", 1.0, 
                                       f"{agent_type} completed successfully")
            return result
            
        except Exception as e:
            retry_count += 1
            error_msg = f"{agent_type} failed (attempt {retry_count}): {str(e)}"
            
            if retry_count < max_retries:
                # Retry: broadcast retry status
                self._broadcast_agent_update(agent_type, "retrying", 0.1, 
                                           f"Retrying {agent_type} due to: {str(e)}")
                await asyncio.sleep(2)  # Brief delay before retry
            else:
                # Final failure: broadcast error
                self._broadcast_agent_update(agent_type, "failed", 0.0, 
                                           f"{agent_type} failed after {max_retries} attempts: {str(e)}")
                raise
```

## API Integration

### RESTful API Endpoints

The system exposes several API endpoints that integrate with the real-time system:

```python
@api.route('/api/weather/prediction/start', methods=['POST'])
def start_prediction():
    """Start weather prediction with real-time monitoring"""
    data = request.get_json()
    location = data.get('location', 'Tokyo')
    days = data.get('days', 3)
    
    # Create workflow through WebSocket service
    workflow_id = websocket_service.start_workflow(
        workflow_type='weather_prediction',
        params={'location': location, 'days': days}
    )
    
    # Start background prediction
    websocket_service._start_background_prediction(workflow_id, location, days)
    
    return jsonify({
        'status': 'started',
        'workflow_id': workflow_id,
        'websocket_url': '/socket.io'
    })

@api.route('/api/weather/workflow/<workflow_id>/status', methods=['GET'])
def get_workflow_status(workflow_id):
    """Get current workflow status"""
    workflow = websocket_service.get_workflow_status(workflow_id)
    if not workflow:
        return jsonify({'error': 'Workflow not found'}), 404
        
    return jsonify({
        'workflow_id': workflow_id,
        'status': workflow.status,
        'progress': workflow.progress,
        'agents': [agent.to_dict() for agent in workflow.agents or []],
        'start_time': workflow.start_time.isoformat() if workflow.start_time else None,
        'end_time': workflow.end_time.isoformat() if workflow.end_time else None
    })
```

### External API Integration

The system integrates with multiple external APIs while maintaining real-time updates:

```python
class ExternalAPIIntegration:
    """Integration with external weather APIs"""
    
    def __init__(self, websocket_service=None):
        self.websocket_service = websocket_service
        self.api_endpoints = {
            'openweather': 'https://api.openweathermap.org/data/2.5',
            'weatherapi': 'https://api.weatherapi.com/v1',
            'visualcrossing': 'https://weather.visualcrossing.com/VisualCrossingWebServices/rest/services'
        }
    
    async def collect_weather_data(self, location: str, agent_id: str) -> dict:
        """Collect data from multiple APIs with real-time updates"""
        
        # Update: starting data collection
        self._update_agent_status(agent_id, "processing", 0.1, "Starting data collection from APIs")
        
        results = {}
        total_apis = len(self.api_endpoints)
        
        for i, (api_name, endpoint) in enumerate(self.api_endpoints.items()):
            try:
                # Update progress for each API
                progress = 0.1 + (0.8 * i / total_apis)
                self._update_agent_status(agent_id, "processing", progress, 
                                        f"Fetching data from {api_name}")
                
                # Make API request
                data = await self._fetch_from_api(endpoint, location)
                results[api_name] = data
                
            except Exception as e:
                self.logger.warning(f"Failed to fetch from {api_name}: {e}")
                results[api_name] = None
        
        # Final update: data collection complete
        self._update_agent_status(agent_id, "completed", 1.0, 
                                f"Data collected from {len([r for r in results.values() if r])} APIs")
        
        return results
```

## Performance Considerations

### Optimization Strategies

#### 1. Asynchronous Processing
```python
async def predict_weather_with_langgraph(self, location: str = "Tokyo", prediction_days: int = 3, workflow_id: str = None):
    """Main prediction method with async agent execution"""
    
    # Initialize state with workflow ID for real-time updates
    initial_state = WeatherAnalysisState(
        location=location,
        prediction_days=prediction_days,
        workflow_id=workflow_id,
        agents_status={}
    )
    
    # Execute agents asynchronously where possible
    tasks = []
    
    # Data collection (independent, can run concurrently)
    tasks.append(asyncio.create_task(
        self._execute_data_collection_agent(initial_state)
    ))
    
    # Wait for data collection before pattern analysis
    await asyncio.gather(*tasks)
    
    # Sequential execution for dependent agents
    state = await self._execute_pattern_analysis_agent(initial_state)
    state = await self._execute_meteorological_agent(state)
    state = await self._execute_confidence_agent(state)
    final_state = await self._execute_quality_control_agent(state)
    
    return final_state.to_dict()
```

#### 2. Efficient WebSocket Broadcasting
```python
class OptimizedWebSocketService:
    """Optimized WebSocket service with batched updates"""
    
    def __init__(self):
        self.update_queue = asyncio.Queue()
        self.broadcast_interval = 0.1  # 100ms batching
        
    async def _batch_broadcast_worker(self):
        """Worker to batch and broadcast updates efficiently"""
        pending_updates = {}
        
        while True:
            try:
                # Collect updates for batching interval
                timeout = asyncio.wait_for(
                    self.update_queue.get(), 
                    timeout=self.broadcast_interval
                )
                
                update = await timeout
                agent_id = update['agent_id']
                
                # Batch updates by agent_id (only keep latest)
                pending_updates[agent_id] = update
                
            except asyncio.TimeoutError:
                # Timeout reached, broadcast all pending updates
                if pending_updates:
                    self._broadcast_batch(pending_updates)
                    pending_updates.clear()
```

#### 3. Memory Management
```python
def cleanup_completed_workflows(self, max_age_hours: int = 24):
    """Clean up old workflows to prevent memory leaks"""
    current_time = datetime.now()
    cutoff_time = current_time - timedelta(hours=max_age_hours)
    
    for workflow_id, workflow in list(self.active_workflows.items()):
        if (workflow.status in ['completed', 'failed', 'stopped'] and 
            workflow.end_time and workflow.end_time < cutoff_time):
            
            # Clean up workflow and associated agents
            del self.active_workflows[workflow_id]
            
            # Clean up associated agents
            agent_ids_to_remove = [agent_id for agent_id in self.active_agents.keys() 
                                 if agent_id.startswith(workflow_id)]
            for agent_id in agent_ids_to_remove:
                del self.active_agents[agent_id]
```

### Monitoring and Metrics

```python
class PerformanceMonitor:
    """Monitor system performance and real-time metrics"""
    
    def __init__(self, websocket_service):
        self.websocket_service = websocket_service
        self.metrics = {
            'active_workflows': 0,
            'total_predictions': 0,
            'average_prediction_time': 0,
            'groq_requests': 0,
            'api_requests': 0,
            'websocket_connections': 0
        }
    
    def update_metrics(self):
        """Update and broadcast performance metrics"""
        self.metrics.update({
            'active_workflows': len(self.websocket_service.active_workflows),
            'websocket_connections': len(self.websocket_service.connected_clients),
            'timestamp': datetime.now().isoformat()
        })
        
        # Broadcast metrics to monitoring clients
        self.websocket_service.socketio.emit('system_metrics', self.metrics)
```

## Conclusion

The Real-Time LangGraph Multi-Agent Weather Prediction System represents a sophisticated integration of modern AI orchestration, real-time communication, and multi-model deployment strategies. The system's architecture enables:

- **Scalable Real-Time Processing**: Efficient handling of multiple concurrent predictions
- **Intelligent Model Fallbacks**: Robust operation even when primary models are unavailable
- **Comprehensive Monitoring**: Full visibility into agent execution and system performance
- **Flexible Integration**: Easy integration with new models and external APIs

The combination of WebSocket real-time updates, LangGraph orchestration, local Groq Cloud deployment, and comprehensive error handling creates a production-ready system capable of delivering sophisticated weather predictions with full transparency and real-time monitoring capabilities.