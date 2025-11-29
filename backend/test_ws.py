
import asyncio
import websockets
import json

async def test_connection():
    uri = "ws://localhost:8000/ws/analyze_ml"
    try:
        async with websockets.connect(uri) as websocket:
            print(f"Connected to {uri}")
            
            # Send a dummy message
            payload = {
                "task": "name_response_ml",
                "image": "", # Empty image for test
                "timestamp": 123456789
            }
            await websocket.send(json.dumps(payload))
            print("Sent payload")
            
            response = await websocket.recv()
            print(f"Received response: {response}")
            
    except Exception as e:
        print(f"Connection failed: {e}")

if __name__ == "__main__":
    asyncio.run(test_connection())
