"""Open-mic check: stream a speech clip as 48 kHz mic audio in real time, never send mic.stop,
and see whether the brain's VAD starts and ends the utterance by itself. Prints every stt.*
frame with its time. Starts a new chat with the first character, so point it at a throwaway
brain (its own data dir) rather than one people use.

  docker run --rm --network host -v "$PWD/tools:/tools:ro" -v /path/to/clips:/clips:ro parley-brain \
      python /tools/open_mic.py ws://127.0.0.1:8790/ws /clips/speech.wav <noise_dbfs or none> [gap_seconds]

`noise_dbfs` adds white noise under the whole stream (-60 is a quiet room, -45 a noisy one);
`gap_seconds` (default 4) is the silence after the speech. Any WAV works (resampled to 48 kHz);
a WAV from the voice service's /tts is an easy source of clean speech."""
import asyncio, json, sys, time, wave
import aiohttp, numpy as np

URL, CLIP, NOISE = sys.argv[1], sys.argv[2], sys.argv[3]
GAP = float(sys.argv[4]) if len(sys.argv) > 4 else 4.0
RATE = 48000

def load(path):
    w = wave.open(path)
    x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    r = w.getframerate()
    t = np.arange(int(len(x) * RATE / r)) * r / RATE
    return np.interp(t, np.arange(len(x)), x)

async def main():
    speech = load(CLIP)
    lead = np.zeros(int(RATE * 1.5)); tail = np.zeros(int(RATE * GAP))
    sig = np.concatenate([lead, speech, tail])
    if NOISE != "none":
        rng = np.random.default_rng(1)
        sig = sig + rng.normal(0, 10 ** (float(NOISE) / 20), len(sig))
    pcm = (np.clip(sig, -1, 1) * 32767).astype(np.int16).tobytes()
    speech_end = (len(lead) + len(speech)) / RATE
    async with aiohttp.ClientSession() as s, s.ws_connect(URL) as ws:
        q = asyncio.Queue()
        async def reader():
            async for m in ws:
                if m.type == aiohttp.WSMsgType.TEXT: await q.put(json.loads(m.data))
        rt = asyncio.create_task(reader())
        async def wait(pred, timeout=60):
            end = time.monotonic() + timeout
            while True:
                m = await asyncio.wait_for(q.get(), end - time.monotonic())
                if pred(m): return m
        await ws.send_json({"type": "hello", "client": "open-mic-check", "version": "0", "protocol": 2, "capabilities": {"mic": True}})
        lists = await wait(lambda m: m["type"] == "lists")
        await ws.send_json({"type": "session.start", "chat_id": "new", "bindings": [{"role": "main", "character_id": lists["characters"][0]["id"], "target": "avatar-1"}]})
        await wait(lambda m: m["type"] == "session.started")
        await wait(lambda m: m["type"] == "state" and m["state"] == "idle", 90)
        await ws.send_json({"type": "mic.start", "rate": RATE, "channels": 1, "format": "s16le", "mode": "open", "barge_in": False})
        await wait(lambda m: m["type"] == "stt.state")
        t0 = time.monotonic()
        events = []
        async def watch():
            while True:
                m = await q.get()
                if m["type"] in ("stt.state", "stt.partial", "stt.final", "error"):
                    events.append((time.monotonic() - t0, m))
        wt = asyncio.create_task(watch())
        step = int(RATE * 0.05) * 2                     # 50 ms frames, as a client sends them
        for i in range(0, len(pcm), step):
            await ws.send_bytes(pcm[i:i + step]); await asyncio.sleep(0.05)
        await asyncio.sleep(3)
        wt.cancel(); rt.cancel()
        print(f"clip {CLIP.split('/')[-1]}, noise {NOISE}, speech ends at {speech_end:.2f} s, stream {len(pcm)/2/RATE:.2f} s")
        for t, m in events:
            m = {k: v for k, v in m.items() if k != "type"} | {"type": m["type"]}
            print(f"  {t:6.2f}s {m}")
        if not any(m["type"] == "stt.final" for _, m in events): print("  NO stt.final")
asyncio.run(main())
