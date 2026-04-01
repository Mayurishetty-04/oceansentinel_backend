import asyncio
import websockets
import json

async def test_ws():
    uri = "ws://localhost:8001/ws"
    try:
        async with websockets.connect(uri) as websocket:
            print("Connected to stream")
            message = await websocket.recv()
            print(f"Received message: {message}")
            data = json.loads(message)
            if "class" in data and "confidence" in data:
                print("Test passed: Data structure confirmed")
            else:
                print("Test failed: Incomplete data structure")
    except Exception as e:
        print(f"Test failed error: {e}")

if __name__ == "__main__":
    asyncio.run(test_ws())
