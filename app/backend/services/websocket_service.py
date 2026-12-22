import asyncio
import json
import logging
from typing import List

from fastapi import WebSocket

logger = logging.getLogger(__name__)

class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
        logger.info(f"WebSocket connected. Total: {len(self.active_connections)}")

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
            logger.info(f"WebSocket disconnected. Total: {len(self.active_connections)}")

    async def broadcast(self, message: dict):
        from app.backend.models.schemas import WSMessage
        try:
            validated_msg = WSMessage(**message)
            text = validated_msg.model_dump_json()
        except Exception as e:
            logger.error("Failed to validate WS message: %s", e)
            return

        dead_connections = []
        for connection in self.active_connections:
            try:
                await connection.send_text(text)
            except Exception:
                dead_connections.append(connection)
        for dead in dead_connections:
            self.disconnect(dead)

    def broadcast_sync(self, message: dict):
        """Broadcast from synchronous code (for example an APScheduler job).

        Only reaches clients connected to *this* process. The schedulers run in
        a separate worker process (app/workers/run_worker.py), where this
        manager holds no connections, so worker-originated DRIFT_UPDATE and
        JMA_UPDATE events do not reach browsers. Delivering those requires a
        shared channel (Redis pub/sub or a polled table) between the worker and
        the API process.
        """
        if not self.active_connections:
            logger.debug(
                "broadcast_sync: no connections in this process; message dropped"
            )
            return

        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        if running_loop is not None:
            running_loop.create_task(self.broadcast(message))
            return

        # No loop in this thread: run to completion and always close the loop
        # we created, otherwise every scheduler tick leaks one.
        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(self.broadcast(message))
        finally:
            # Only close what we created. Calling set_event_loop(None) here
            # would clear a loop this thread may have configured elsewhere.
            loop.close()

manager = ConnectionManager()
