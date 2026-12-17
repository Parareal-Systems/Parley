"""Push-to-talk round trip on a real stack: synthesise a sentence with `tts`, stream it back as
push-to-talk mic audio in real time, then print the stt.final and the times to the reply and its
first voiced chunk (measured from mic.stop). Starts a new chat with the first character.

  docker run --rm --network host -v "$PWD/tools:/tools:ro" parley-brain \
      python /tools/mic_ptt.py ws://127.0.0.1:8770/ws
"""
import asyncio, io, json, sys, time, wave
import aiohttp, numpy as np

URL = sys.argv[1]; BASE = URL.replace("ws://", "http://").rsplit("/ws", 1)[0]
SENT = "What kind of tea are you making tonight?"

async def main():
    async with aiohttp.ClientSession() as s, s.ws_connect(URL) as ws:
        async def recv(pred, timeout=60):
            end = time.monotonic() + timeout
            while True:
                m = json.loads((await ws.receive(timeout=end - time.monotonic())).data)
                if m["type"] in ("error",): print("  error:", m)
                if pred(m): return m
        await ws.send_json({"type": "hello", "client": "mic-ptt-check", "version": "0", "protocol": 2, "capabilities": {"mic": True}})
        lists = await recv(lambda m: m["type"] == "lists")
        cid = lists["characters"][0]["id"]
        await ws.send_json({"type": "session.start", "chat_id": "new", "bindings": [{"role": "main", "character_id": cid, "target": "avatar-1"}]})
        await recv(lambda m: m["type"] == "session.started")
        await recv(lambda m: m["type"] == "state" and m["state"] == "idle", 90)    # greeting done
        await ws.send_json({"type": "tts", "text": SENT, "ref": "src"})
        a = await recv(lambda m: m["type"] == "tts.audio")
        async with s.get(BASE + a["audio"]) as r: raw = await r.read()
        w = wave.open(io.BytesIO(raw)); rate = w.getframerate(); pcm = w.readframes(w.getnframes())
        print(f"speech: {len(pcm)/2/rate:.2f} s at {rate} Hz")
        await ws.send_json({"type": "mic.start", "rate": rate, "channels": 1, "format": "s16le", "mode": "ptt", "barge_in": False})
        st = await recv(lambda m: m["type"] == "stt.state"); print("  stt.state", st)
        step = int(rate * 0.1) * 2
        pcm = b"\0" * step * 3 + pcm + b"\0" * step * 2
        for i in range(0, len(pcm), step):
            await ws.send_bytes(pcm[i:i+step]); await asyncio.sleep(0.1)
        t0 = time.monotonic()
        await ws.send_json({"type": "mic.stop"})
        while True:
            m = await recv(lambda m: m["type"] in ("stt.partial", "stt.final", "reply.start", "reply.chunk", "reply.end"), 120)
            dt = time.monotonic() - t0
            if m["type"] == "stt.final": print(f"  {dt:5.2f}s stt.final accepted={m['accepted']} reason={m['reason']} text={m['text']!r} dur={m['duration']}")
            elif m["type"] == "reply.start": print(f"  {dt:5.2f}s reply.start")
            elif m["type"] == "reply.chunk" and m.get("audio"): print(f"  {dt:5.2f}s first voiced chunk: {m.get('text','')[:80]!r}"); break
            elif m["type"] == "reply.end": print(f"  {dt:5.2f}s reply.end"); break
        await ws.send_json({"type": "session.stop"})
asyncio.run(main())
