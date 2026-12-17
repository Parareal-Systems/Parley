"""Switch the LLM over /ws and time it (every `models` frame is printed with its progress), then
time one `tts` line for character 1. The switch is server-wide: everyone using that brain gets
the new model.

  docker run --rm --network host -v "$PWD/tools:/tools:ro" parley-brain \
      python /tools/switch_model.py ws://127.0.0.1:8770/ws <model id>
"""
import asyncio, json, sys, time
import aiohttp

async def main(url, model):
    async with aiohttp.ClientSession() as s:
        async with s.ws_connect(url) as ws:
            await ws.send_json({"type": "hello", "client": "switch-test", "version": "0", "protocol": 2, "capabilities": {}})
            async def beat():
                while True:
                    await asyncio.sleep(10); await ws.send_json({"type": "ping"})
            hb = asyncio.get_running_loop().create_task(beat())
            t0 = None
            while True:
                m = json.loads((await ws.receive(timeout=600)).data)
                if m["type"] == "models":
                    if t0 is None:
                        print(f"before: current={m['current']} status={m['status']}")
                        t0 = time.monotonic()
                        await ws.send_json({"type": "model.select", "model": model})
                        continue
                    print(f"{time.monotonic()-t0:6.2f}s  current={m['current']} status={m['status']} progress={m['progress']} error={m['error']}")
                    if m["current"] == model and m["status"] in ("loaded", "failed"):
                        break
                elif m["type"] == "pong":
                    continue
                elif m["type"] == "error":
                    print("ERROR", m); return
            t1 = time.monotonic()
            await ws.send_json({"type": "tts", "text": "Wren: [happy] Hello there, this is a one-off line.", "character_id": 1, "ref": "t1"})
            while True:
                m = json.loads((await ws.receive(timeout=120)).data)
                if m["type"] in ("tts.audio", "error"):
                    print(f"tts after {time.monotonic()-t1:.2f}s:", {k: m.get(k) for k in ("type", "ref", "duration", "text", "code")})
                    break

asyncio.run(main(sys.argv[1], sys.argv[2]))
