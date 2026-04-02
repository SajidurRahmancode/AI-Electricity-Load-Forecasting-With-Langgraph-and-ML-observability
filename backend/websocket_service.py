"""
WebSocket service for real-time LangGraph agent monitoring.

async_mode is now auto-detected at runtime:
  - 'gevent'    when running under gunicorn gevent worker (production)
  - 'eventlet'  when running under gunicorn eventlet worker (legacy)
  - 'threading' for local dev (python app.py)

This avoids the "OSError: [Errno 9] Bad file descriptor" and
"WORKER TIMEOUT" errors caused by mismatched async_mode and worker class.
"""

from flask import Flask
from flask_socketio import SocketIO, emit, join_room, leave_room
import json
import threading
import time
from datetime import datetime
from typing import Dict, Any, Optional, List
import logging
from dataclasses import dataclass, asdict
import uuid


def _detect_async_mode() -> str:
    """Detect the correct async_mode based on what is running."""
    import sys
    # Check if we were launched by gunicorn
    if 'gunicorn' in sys.modules:
        # Check worker class
        try:
            from gunicorn.workers.ggevent import GeventWorker  # type: ignore
            # If this import succeeds and we're in a worker, use gevent
            return 'gevent'
        except ImportError:
            pass
        try:
            from gunicorn.workers.geventlet import EventletWorker  # type: ignore
            return 'eventlet'
        except ImportError:
            pass
    # Check if gevent is monkey-patched (fastest check)
    try:
        from gevent import monkey as _gm
        if _gm.is_module_patched('socket'):
            return 'gevent'
    except ImportError:
        pass
    # Check if eventlet is monkey-patched
    try:
        import eventlet.patcher as _ep
        if _ep.is_monkey_patched('socket'):
            return 'eventlet'
    except ImportError:
        pass
    return 'threading'


@dataclass
class AgentStatus:
    agent_id: str
    name: str
    status: str
    progress: float
    message: str
    timestamp: datetime
    data: Optional[Dict[str, Any]] = None
    
    def to_dict(self):
        return {
            'agent_id': self.agent_id,
            'name': self.name,
            'status': self.status,
            'progress': self.progress,
            'message': self.message,
            'timestamp': self.timestamp.isoformat(),
            'data': self.data or {}
        }


@dataclass
class WorkflowStatus:
    workflow_id: str
    status: str
    progress: float
    start_time: datetime
    end_time: Optional[datetime] = None
    agents: List[AgentStatus] = None
    
    def to_dict(self):
        return {
            'workflow_id': self.workflow_id,
            'status': self.status,
            'progress': self.progress,
            'start_time': self.start_time.isoformat(),
            'end_time': self.end_time.isoformat() if self.end_time else None,
            'agents': [agent.to_dict() for agent in (self.agents or [])]
        }


class LangGraphWebSocketService:
    
    def __init__(self, app: Flask = None):
        self.app = app
        self.socketio = None
        self.active_workflows: Dict[str, WorkflowStatus] = {}
        self.active_agents: Dict[str, AgentStatus] = {}
        self.connected_clients: Dict[str, Dict[str, Any]] = {}
        self.logger = logging.getLogger(__name__)
        
        self.agent_definitions = {
            'data_collection': {
                'name': 'Data Collection Agent',
                'description': 'Collects weather data from multiple sources',
                'icon': 'fa-database'
            },
            'pattern_analysis': {
                'name': 'Pattern Analysis Agent', 
                'description': 'Analyzes historical weather patterns',
                'icon': 'fa-chart-line'
            },
            'meteorological': {
                'name': 'Meteorological Agent',
                'description': 'Applies meteorological models and expertise',
                'icon': 'fa-cloud-sun'
            },
            'confidence_assessment': {
                'name': 'Confidence Assessment Agent',
                'description': 'Evaluates prediction confidence and uncertainty',
                'icon': 'fa-shield-alt'
            },
            'quality_control': {
                'name': 'Quality Control Agent',
                'description': 'Validates and refines final predictions',
                'icon': 'fa-check-circle'
            }
        }
        
    def init_app(self, app: Flask, cors_allowed_origins="*"):
        self.app = app
        async_mode = _detect_async_mode()
        self.logger.info("🔌 SocketIO async_mode detected: %s", async_mode)

        self.socketio = SocketIO(
            app,
            cors_allowed_origins=cors_allowed_origins,
            async_mode=async_mode,
            logger=False,        # Reduce log noise from socket events
            engineio_logger=False,
        )
        
        self._register_handlers()
        self._start_background_tasks()
        return self.socketio
    
    def _register_handlers(self):
        
        @self.socketio.on('connect')
        def handle_connect():
            client_id = str(uuid.uuid4())
            self.connected_clients[client_id] = {
                'connected_at': datetime.now(),
                'session_id': client_id
            }
            self.logger.info("Client connected: %s", client_id)
            emit('connection_established', {
                'client_id': client_id,
                'server_time': datetime.now().isoformat(),
                'active_workflows': len(self.active_workflows),
                'agent_definitions': self.agent_definitions
            })
            if self.active_workflows:
                for workflow in self.active_workflows.values():
                    emit('workflow_status', workflow.to_dict())
                    
        @self.socketio.on('disconnect')
        def handle_disconnect():
            self.logger.info("Client disconnected")
            
        @self.socketio.on('join_workflow')
        def handle_join_workflow(data):
            workflow_id = data.get('workflow_id')
            if workflow_id:
                join_room(f"workflow_{workflow_id}")
                emit('joined_workflow', {'workflow_id': workflow_id})
                
        @self.socketio.on('leave_workflow')
        def handle_leave_workflow(data):
            workflow_id = data.get('workflow_id')
            if workflow_id:
                leave_room(f"workflow_{workflow_id}")
                emit('left_workflow', {'workflow_id': workflow_id})
                
        @self.socketio.on('start_prediction')
        def handle_start_prediction(data):
            try:
                city = data.get('city', 'Tokyo')
                days = data.get('days', 7)
                workflow_id = self.start_workflow(
                    workflow_type='weather_prediction',
                    params={'city': city, 'days': days}
                )
                emit('prediction_started', {
                    'workflow_id': workflow_id,
                    'city': city,
                    'days': days
                })
                self._start_background_prediction(workflow_id, city, days)
            except Exception as e:
                self.logger.error("Error starting prediction: %s", str(e))
                emit('error', {'message': f'Failed to start prediction: {str(e)}'})
                
        @self.socketio.on('stop_workflow')
        def handle_stop_workflow(data):
            workflow_id = data.get('workflow_id')
            if workflow_id and workflow_id in self.active_workflows:
                self.stop_workflow(workflow_id)
                emit('workflow_stopped', {'workflow_id': workflow_id})
    
    def _start_background_tasks(self):
        def monitor_agents():
            while True:
                try:
                    current_time = datetime.now()
                    for agent_id, agent in list(self.active_agents.items()):
                        time_diff = (current_time - agent.timestamp).total_seconds()
                        if agent.status == 'running' and time_diff > 300:
                            agent.status = 'error'
                            agent.message = 'Agent timeout - no updates received'
                            self.broadcast_agent_status(agent)
                    time.sleep(30)
                except Exception as e:
                    self.logger.error("Error in agent monitoring: %s", str(e))
                    time.sleep(60)
        
        monitor_thread = threading.Thread(target=monitor_agents, daemon=True)
        monitor_thread.start()
    
    def start_workflow(self, workflow_type: str, params: Dict[str, Any]) -> str:
        workflow_id = str(uuid.uuid4())
        workflow = WorkflowStatus(
            workflow_id=workflow_id,
            status='pending',
            progress=0.0,
            start_time=datetime.now()
        )
        self.active_workflows[workflow_id] = workflow
        agents = []
        for agent_type in self.agent_definitions.keys():
            agent = AgentStatus(
                agent_id=f"{workflow_id}_{agent_type}",
                name=self.agent_definitions[agent_type]['name'],
                status='idle',
                progress=0.0,
                message='Waiting to start',
                timestamp=datetime.now()
            )
            agents.append(agent)
            self.active_agents[agent.agent_id] = agent
        workflow.agents = agents
        self.broadcast_workflow_status(workflow)
        self.logger.info("Started workflow %s of type %s", workflow_id, workflow_type)
        return workflow_id
    
    def _start_background_prediction(self, workflow_id, city, days):
        def run_prediction():
            try:
                self.logger.info("Starting LangGraph prediction for %s, %d days (workflow: %s)", city, days, workflow_id)
                from backend.routes import get_weather_service
                weather_service = get_weather_service()
                if weather_service is None:
                    raise Exception("Weather service not initialized")
                workflow = self.active_workflows.get(workflow_id)
                if workflow:
                    workflow.status = 'running'
                    workflow.progress = 0.1
                    self.broadcast_workflow_status(workflow)
                if not hasattr(weather_service, 'langgraph_service') or not weather_service.langgraph_service:
                    raise Exception("LangGraph service not available in weather service")
                langgraph_service = weather_service.langgraph_service
                if not langgraph_service.available:
                    raise Exception("LangGraph service is not available")
                result = langgraph_service.predict_weather_with_langgraph(
                    location=city,
                    prediction_days=days,
                    workflow_id=workflow_id
                )
                if workflow:
                    workflow.status = 'completed'
                    workflow.progress = 1.0
                    workflow.end_time = datetime.now()
                    self.broadcast_workflow_status(workflow)
                if self.socketio:
                    self.socketio.emit('prediction_completed', {
                        'workflow_id': workflow_id,
                        'result': result,
                        'city': city,
                        'days': days
                    })
                self.logger.info("Prediction completed for workflow %s", workflow_id)
            except Exception as e:
                error_msg = f"Prediction failed: {str(e)}"
                self.logger.error("Error in prediction workflow %s: %s", workflow_id, error_msg)
                workflow = self.active_workflows.get(workflow_id)
                if workflow:
                    workflow.status = 'failed'
                    workflow.end_time = datetime.now()
                    self.broadcast_workflow_status(workflow)
                if self.socketio:
                    self.socketio.emit('prediction_error', {
                        'workflow_id': workflow_id,
                        'error': error_msg
                    })
        
        t = threading.Thread(target=run_prediction, daemon=True)
        t.start()
    
    def stop_workflow(self, workflow_id: str):
        if workflow_id in self.active_workflows:
            workflow = self.active_workflows[workflow_id]
            workflow.status = 'stopped'
            workflow.end_time = datetime.now()
            for agent in workflow.agents or []:
                if agent.status == 'running':
                    agent.status = 'stopped'
                    agent.message = 'Workflow stopped by user'
                    self.broadcast_agent_status(agent)
            self.broadcast_workflow_status(workflow)
            del self.active_workflows[workflow_id]
    
    def update_agent_status(self, agent_id: str, status: str, progress: float,
                          message: str, data: Optional[Dict[str, Any]] = None):
        if agent_id in self.active_agents:
            agent = self.active_agents[agent_id]
            agent.status = status
            agent.progress = progress
            agent.message = message
            agent.timestamp = datetime.now()
            agent.data = data
            self.broadcast_agent_status(agent)
            workflow_id = agent_id.split('_')[0]
            if workflow_id in self.active_workflows:
                self._update_workflow_progress(workflow_id)
    
    def _update_workflow_progress(self, workflow_id: str):
        if workflow_id not in self.active_workflows:
            return
        workflow = self.active_workflows[workflow_id]
        agents = workflow.agents or []
        if not agents:
            return
        total_progress = sum(agent.progress for agent in agents)
        overall_progress = total_progress / len(agents)
        agent_statuses = [agent.status for agent in agents]
        if all(status == 'completed' for status in agent_statuses):
            workflow.status = 'completed'
            workflow.end_time = datetime.now()
        elif any(status == 'error' for status in agent_statuses):
            workflow.status = 'error'
        elif any(status == 'running' for status in agent_statuses):
            workflow.status = 'running'
        workflow.progress = overall_progress
        self.broadcast_workflow_status(workflow)
    
    def broadcast_agent_status(self, agent: AgentStatus):
        if self.socketio:
            self.socketio.emit('agent_status', agent.to_dict())
    
    def broadcast_workflow_status(self, workflow: WorkflowStatus):
        if self.socketio:
            self.socketio.emit('workflow_status', workflow.to_dict())
            self.socketio.emit(
                'workflow_status',
                workflow.to_dict(),
                room=f"workflow_{workflow.workflow_id}"
            )
    
    def broadcast_prediction_result(self, workflow_id: str, result: Dict[str, Any]):
        if self.socketio:
            self.socketio.emit('prediction_result', {
                'workflow_id': workflow_id,
                'result': result,
                'timestamp': datetime.now().isoformat()
            })
    
    def broadcast_error(self, workflow_id: str, error: str):
        if self.socketio:
            self.socketio.emit('workflow_error', {
                'workflow_id': workflow_id,
                'error': error,
                'timestamp': datetime.now().isoformat()
            })
    
    def get_workflow_status(self, workflow_id: str) -> Optional[WorkflowStatus]:
        return self.active_workflows.get(workflow_id)
    
    def get_agent_status(self, agent_id: str) -> Optional[AgentStatus]:
        return self.active_agents.get(agent_id)
    
    def get_active_workflows(self) -> List[WorkflowStatus]:
        return list(self.active_workflows.values())
    
    def cleanup_completed_workflows(self, max_age_hours: int = 24):
        current_time = datetime.now()
        for workflow_id, workflow in list(self.active_workflows.items()):
            if workflow.status in ['completed', 'error', 'stopped']:
                if workflow.end_time:
                    age_hours = (current_time - workflow.end_time).total_seconds() / 3600
                    if age_hours > max_age_hours:
                        for agent in workflow.agents or []:
                            if agent.agent_id in self.active_agents:
                                del self.active_agents[agent.agent_id]
                        del self.active_workflows[workflow_id]
                        self.logger.info("Cleaned up old workflow: %s", workflow_id)


websocket_service = LangGraphWebSocketService()
__all__ = ['LangGraphWebSocketService', 'websocket_service', 'AgentStatus', 'WorkflowStatus']