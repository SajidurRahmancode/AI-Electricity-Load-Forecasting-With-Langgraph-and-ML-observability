"""broadcast_sync must not leak an event loop per call."""

import asyncio

import pytest

from app.backend.services.websocket_service import ConnectionManager


class _StubSocket:
    def __init__(self):
        self.sent = []

    async def send_text(self, text):
        self.sent.append(text)


def _message():
    return {"type": "DRIFT_UPDATE", "payload": {"region": "tokyo"}}


def test_no_connections_is_a_noop():
    manager = ConnectionManager()
    manager.broadcast_sync(_message())  # must not raise or create a loop
    assert manager.active_connections == []


def test_does_not_leak_event_loops():
    manager = ConnectionManager()
    manager.active_connections.append(_StubSocket())

    for _ in range(25):
        manager.broadcast_sync(_message())

    # A leaked loop would leave a non-closed loop set on this thread.
    with pytest.raises(RuntimeError):
        asyncio.get_running_loop()


def test_delivers_to_connected_socket():
    manager = ConnectionManager()
    sock = _StubSocket()
    manager.active_connections.append(sock)

    manager.broadcast_sync(_message())

    assert len(sock.sent) == 1
    assert "DRIFT_UPDATE" in sock.sent[0]
