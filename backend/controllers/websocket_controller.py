import logging
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from backend.services.websocket_service import manager

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/ws", tags=["WebSockets"])

@router.websocket("/notifications")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        while True:
            data = await websocket.receive_text()
            # We can process incoming client messages here if needed.
            # For now, just keep the connection alive.
    except WebSocketDisconnect:
        manager.disconnect(websocket)
