import asyncio
import websockets
import json

async def test_ws():
    uri = "ws://localhost:8002/ws"
    async with websockets.connect(uri) as websocket:
        # Subscribe to EURUSD 3min
        sub = {"type": "subscribe", "symbol": "EURUSD", "tf": "3min"}
        await websocket.send(json.dumps(sub))
        print(f"Sent: {sub}")
        
        # Listen for messages
        for _ in range(5):
            msg = await websocket.recv()
            data = json.loads(msg)
            print(f"Received: {data.get('type')} - {data}")

if __name__ == "__main__":
    asyncio.run(test_ws())
