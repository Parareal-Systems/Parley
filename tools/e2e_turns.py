"""Drive the Parley brain over /ws like a client app: start a chat, send a few lines, time each reply.

  --audio   act as an audio client, like an app with a speaker: hello with capabilities.audio "wav-http",
            fetch every chunk's WAV (prefetched as soon as its chunk arrives), "play" the chunks
            in order (report `started`, wait the chunk's duration, report `finished`), and print
            the time to first audio. Each turn then ends when the server goes back to idle.

Run inside the parley-brain image (it has aiohttp):
  docker run --rm --network host -v "$PWD/tools:/tools:ro" parley-brain \
      python /tools/e2e_turns.py [--audio] [ws://127.0.0.1:8770/ws]
"""
import argparse
import asyncio
import json
import statistics
import time
from urllib.parse import urlsplit

import aiohttp

LINES = [
    "Hi! Who are you, and what are you up to tonight?",
    "Tell me one thing you like about this place.",
    "Okay, describe what you're wearing in one sentence.",
]


async def recv(ws, deadline):
    msg = await ws.receive(timeout=max(0.1, deadline - time.monotonic()))
    if msg.type != aiohttp.WSMsgType.TEXT:
        raise RuntimeError(f"socket: {msg.type} {msg.data}")
    return json.loads(msg.data)


class Player:
    """Plays one reply's chunks in order, like an app's speech queue: each WAV is fetched as
    soon as its chunk arrives, and starts once the chunk before it has finished."""

    def __init__(self, ws, http, base, t0):
        self.ws, self.http, self.base, self.t0 = ws, http, base, t0
        self.queue = asyncio.Queue()
        self.first_fetched = None       # seconds from t0: the first WAV is downloaded
        self.first_playing = None       # seconds from t0: the first chunk starts playing
        self.audio_seconds = 0.0
        self.fetch_times = []
        self.cancelled = False
        self.task = asyncio.get_running_loop().create_task(self.run())

    def add(self, chunk):
        self.queue.put_nowait((chunk, asyncio.get_running_loop().create_task(self.fetch(chunk))))

    def close(self):
        self.queue.put_nowait(None)

    async def fetch(self, chunk):
        t = time.monotonic()
        async with self.http.get(self.base + chunk["audio"]) as r:
            body = await r.read()
            if r.status != 200 or r.headers.get("Content-Type") != "audio/wav" or body[:4] != b"RIFF":
                raise RuntimeError(f"bad audio for chunk {chunk['index']}: HTTP {r.status}, {len(body)} bytes")
        now = time.monotonic()
        self.fetch_times.append(now - t)
        if self.first_fetched is None:
            self.first_fetched = now - self.t0
        return body

    async def report(self, chunk, state):
        await self.ws.send_json({"type": "playback", "message_id": chunk["message_id"], "chunk": chunk["index"],
                                 "state": state, "t": round(time.monotonic() - self.t0, 3)})

    async def run(self):
        while True:
            item = await self.queue.get()
            if item is None or self.cancelled:
                return
            chunk, fetch = item
            try:
                await fetch
            except Exception as e:  # noqa: BLE001
                print("  AUDIO ERROR", e)
                await self.report(chunk, "skipped")
                continue
            if self.cancelled:
                return
            if self.first_playing is None:
                self.first_playing = time.monotonic() - self.t0
            await self.report(chunk, "started")
            await asyncio.sleep(chunk["duration"])
            self.audio_seconds += chunk["duration"]
            if self.cancelled:
                return
            await self.report(chunk, "finished")


async def turn(ws, http, base, label, audio, t0=None, deadline=180, results=None):
    t0 = t0 or time.monotonic()
    end_by = time.monotonic() + deadline
    first = first_audio_chunk = end = idle = None
    chunks, timing = [], None
    player = Player(ws, http, base, t0) if audio else None
    ended = False
    try:
        while True:
            m = await recv(ws, end_by)
            kind = m.get("type")
            now = time.monotonic() - t0
            if kind == "reply.chunk":
                if first is None:
                    first = now
                chunks.append(m)
                if audio and m.get("audio"):
                    if first_audio_chunk is None:
                        first_audio_chunk = now
                    player.add(m)
            elif kind == "reply.end":
                end, timing, ended = now, m.get("timing"), True
                if player:
                    player.close()
                else:
                    break
            elif kind == "reply.cancel":
                print(f"  reply.cancel, heard: {m.get('heard_text')!r}")
                if player:
                    player.cancelled = True
                break
            elif kind == "state" and m.get("state") == "idle" and ended:
                idle = now
                break
            elif kind == "notice":
                print("  NOTICE", m.get("text"))
            elif kind == "error":
                print("  ERROR", m)
                if not chunks:
                    break
    finally:
        if player and not player.task.done():
            player.cancelled = True
            player.task.cancel()
    text = " ".join(c["text"] for c in chunks)
    emos = [c.get("emotion") for c in chunks if c.get("emotion")]
    voiced = [c for c in chunks if c.get("audio")]
    r = lambda x: "–" if x is None else f"{x:.2f} s"  # noqa: E731
    line = f"[{label}] first chunk {r(first)}, reply.end {r(end)}, {len(chunks)} chunk(s)"
    if audio:
        line += (f", {len(voiced)} voiced; first audio chunk {r(first_audio_chunk)}, WAV fetched "
                 f"{r(player.first_fetched)}, first audio playing {r(player.first_playing)}, speech end (idle) "
                 f"{r(idle)}, {player.audio_seconds:.1f} s of audio")
        if player.fetch_times:
            line += f", WAV fetch {statistics.median(player.fetch_times) * 1000:.0f} ms median"
    print(line + f", emotions {emos}")
    print("   ", text)
    if timing:
        print("    server timing:", timing)
    if results is not None:
        results.append({"label": label, "first_chunk": first, "first_audio": player.first_playing if player else None,
                        "end": end, "idle": idle, "chunks": len(chunks)})


async def main(url, audio):
    parts = urlsplit(url)
    base = f"{'https' if parts.scheme == 'wss' else 'http'}://{parts.netloc}"
    results = []
    async with aiohttp.ClientSession() as http:
        async with http.ws_connect(url) as ws:
            await ws.send_json({"type": "hello", "client": "e2e", "version": "0", "protocol": 2,
                                "capabilities": {"audio": "wav-http"} if audio else {}})
            chars = []
            end_by = time.monotonic() + 30
            while True:
                m = await recv(ws, end_by)
                if m["type"] == "lists":
                    chars = m.get("characters", [])
                    break
            print("characters:", [(c["id"], c["name"]) for c in chars], "| audio client" if audio else "| text only")
            t0 = time.monotonic()
            await ws.send_json({"type": "session.start", "chat_id": "new",
                                "bindings": [{"role": "main", "character_id": chars[0]["id"], "target": "avatar-1"}]})
            while True:
                m = await recv(ws, end_by)
                if m["type"] == "error":
                    print("ERROR", m)
                    return
                if m["type"] == "session.started":
                    break
            # The greeting streams (and, with --audio, is voiced) right after the session starts.
            try:
                await turn(ws, http, base, "greeting", audio, t0=t0, deadline=60)
            except asyncio.TimeoutError:
                print("[greeting] none within 60 s")
            for line in LINES:
                print(">>", line)
                t0 = time.monotonic()
                await ws.send_json({"type": "say", "text": line, "reply": True})
                await turn(ws, http, base, "reply", audio, t0=t0, results=results)
    if audio:
        firsts = [x["first_audio"] for x in results if x["first_audio"] is not None]
        if firsts:
            print(f"time to first audio over {len(firsts)} replies: "
                  + ", ".join(f"{x:.2f}" for x in firsts) + f" s; median {statistics.median(firsts):.2f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("url", nargs="?", default="ws://127.0.0.1:8770/ws")
    ap.add_argument("--audio", action="store_true", help="act as an audio client (fetch, play and report each chunk)")
    args = ap.parse_args()
    asyncio.run(main(args.url, args.audio))
