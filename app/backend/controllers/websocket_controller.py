import logging
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.backend.services.websocket_service import manager

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/ws", tags=["WebSockets"])

@router.websocket("/notifications")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        while True:
            data = await websocket.receive_text()
            
            from app.backend.models.schemas import WSMessage
            import json
            try:
                parsed = json.loads(data)
                validated = WSMessage(**parsed)
                logger.debug("Received valid WS message: %s", validated.type)
            except Exception as e:
                logger.warning("Invalid WS message received: %s", e)
    except WebSocketDisconnect:
        manager.disconnect(websocket)
