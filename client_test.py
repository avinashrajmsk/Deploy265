"""Test all 4 endpoints. Usage: python client_test.py <BASE_URL> <API_KEY>"""
import asyncio
import json
import sys
import requests
import websockets

async def test_cold_start(base, key):
    ws_url = base.replace("https://", "wss://").replace("http://", "ws://") + "/cold_start_signal"
    async with websockets.connect(ws_url, extra_headers={"X-API-Key": key}) as ws:
        while True:
            msg = json.loads(await ws.recv())
            print("[cold_start]", msg)
            if msg.get("event") == "ready":
                break

async def test_stream(base, key, text="नमस्ते दोस्तों, कैसे हो आप?"):
    ws_url = base.replace("https://", "wss://").replace("http://", "ws://") + "/stream"
    async with websockets.connect(ws_url, extra_headers={"X-API-Key": key}) as ws:
        await ws.send(json.dumps({"text": text, "language": "hi"}))
        total = 0
        chunks = 0
        with open("stream_out.pcm", "wb") as f:
            async for msg in ws:
                if isinstance(msg, bytes):
                    f.write(msg)
                    total += len(msg)
                    chunks += 1
                else:
                    print("[stream]", msg)
                    break
        print(f"[stream] {chunks} chunks, {total} bytes -> stream_out.pcm")

def main():
    base = sys.argv[1].rstrip("/")
    key = sys.argv[2]

    # /health
    r = requests.get(f"{base}/health", timeout=30)
    print("[health]", r.status_code, r.json())

    # /warmup
    r = requests.post(f"{base}/warmup", headers={"X-API-Key": key}, timeout=600)
    print("[warmup]", r.status_code, r.json())

    # cold start ws
    asyncio.run(test_cold_start(base, key))

    # /synthesize
    r = requests.post(
        f"{base}/synthesize",
        headers={"X-API-Key": key, "Content-Type": "application/json"},
        json={"text": "नमस्ते, मैं स्वर हूँ।", "language": "hi"},
        timeout=300,
    )
    print("[synthesize]", r.status_code, len(r.content), "bytes")
    with open("synthesize_out.wav", "wb") as f:
        f.write(r.content)

    # /stream
    asyncio.run(test_stream(base, key))

if __name__ == "__main__":
    main()
