import asyncio
import websockets

async def test_ws():
    uri = "ws://localhost:5000/api/ws/notifications"
    headers = {
        "Origin": "http://localhost:5000",
        "Cookie": "connect.sid=s%3AIqYBOoQK-Z3_g4r4jYal12vdWhhnFMcn.Lup8olfhSfduG1gcow3Wu1yWjTtqcuS9SuFs3Pa3IqI; session=eyJ1c2VyX2lkIjogMX0=.ajPCSQ.pTsK0XZx9MN87gIHXgU9wkcBk4s"
    }
    try:
        async with websockets.connect(uri, additional_headers=headers) as websocket:
            print("Connected!", flush=True)
            await websocket.send("Hello")
            response = await websocket.recv()
            print("Received:", response, flush=True)
    except Exception as e:
        print("Failed:", repr(e), flush=True)

if __name__ == "__main__":
    asyncio.run(test_ws())
