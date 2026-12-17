"""Speech output end to end (P1): the brain with the fake LLM and a fake coqui, driven over the
WebSocket like an app (an audio client) and the studio (text only). Needs aiohttp, so it
runs in the brain image and is skipped on a bare host Python.
"""
import asyncio
import json
import os
import tempfile
import time
import unittest

import support
from parley.seed import VOICE
from test_speech import make_wav

if support.HAVE_AIOHTTP:
    import aiohttp
    from aiohttp import web

    from parley.config import Settings
    from parley.server import PARLEY, create_app

# What the fake LLM says (see parley/fakellm.py): three chunks after the sentence limit
CHUNK0 = "hello there"          # "Oh, hello there! You said: ..."
CHUNK1 = "lovely thing"         # "That is a lovely thing to hear, ..."
CHUNK2 = "fake model"           # "I am the fake model, ..."


class FakeCoqui:
    """GET /tts returns a silent WAV of `seconds(text)` after `delay(text)`; `fail(text)` -> an HTTP
    status makes it fail. Records every request and how many were open at once."""

    def __init__(self):
        self.delay = lambda text: 0.0
        self.seconds = lambda text: 0.3
        self.fail = lambda text: None
        self.junk = False               # answer 200 with something that is not a WAV
        self.voice_names = ["Claribel Dervla", "Ana Florence", "clone: wren.wav", "trained: wren"]
        self.voice_lists = 0            # GET /voices requests
        self.requests = []
        self.done = []
        self.open = 0
        self.max_open = 0
        self.app = web.Application()
        self.app.router.add_get("/tts", self.tts)
        self.app.router.add_get("/voices", self.voices)
        self.app.router.add_get("/api/info", self.info)
        self.runner = None

    async def start(self):
        self.runner = web.AppRunner(self.app, access_log=None)
        await self.runner.setup()
        await web.TCPSite(self.runner, "127.0.0.1", 0).start()
        return f"http://127.0.0.1:{self.runner.addresses[0][1]}"

    async def stop(self):
        await self.runner.cleanup()

    async def tts(self, request):
        q = dict(request.query)
        self.requests.append(q)
        self.open += 1
        self.max_open = max(self.max_open, self.open)
        try:
            delay = self.delay(q["text"])
            if delay:
                await asyncio.sleep(delay)
            status = self.fail(q["text"])
            if status:
                return web.Response(status=status, text="synthesis failed")
            self.done.append(q["text"])
            if self.junk:
                return web.Response(text="<html>oops</html>", content_type="text/html")
            return web.Response(body=make_wav(self.seconds(q["text"])), content_type="audio/wav")
        finally:
            self.open -= 1

    async def voices(self, _request):
        self.voice_lists += 1
        return web.Response(text="".join(name + "\n" for name in self.voice_names))

    async def info(self, _request):
        return web.json_response({"model": "xtts", "trainer": {"running": True, "job": None},
                                  "fx": [{"id": "deeper", "label": "Deeper"}, {"id": "hall", "label": "Large hall"}]})


@unittest.skipUnless(support.HAVE_AIOHTTP, "needs aiohttp: run the suite in the brain image")
class Pipeline(unittest.IsolatedAsyncioTestCase):
    SETTINGS = {}

    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.coqui = FakeCoqui()
        voice_url = await self.coqui.start()
        options = dict(env={}, data_dir=self.tmp.name, llm="fake", fake_delay=0.02, react_window=0.15, react_gap=0,
                       voice_url=voice_url, user_name="Sam", playback_grace=0.4,
                       stt_dir=os.path.join(self.tmp.name, "stt"))      # never a real speech model
        options.update(self.SETTINGS)
        self.settings = Settings.load(**options)
        await self.start_brain()
        self.http = aiohttp.ClientSession()

    async def start_brain(self):
        self.app = create_app(self.settings)
        self.runner = web.AppRunner(self.app, access_log=None)
        await self.runner.setup()
        await web.TCPSite(self.runner, "127.0.0.1", 0).start()
        self.base = f"http://127.0.0.1:{self.runner.addresses[0][1]}"

    async def asyncTearDown(self):
        await self.http.close()
        await self.runner.cleanup()
        await self.coqui.stop()
        self.tmp.cleanup()

    # ---- helpers ------------------------------------------------------------------------

    async def connect(self, audio=True):
        ws = await self.http.ws_connect(self.base + "/ws")
        await ws.send_json({"type": "hello", "client": "test", "version": "1", "protocol": 2,
                            "capabilities": {"audio": "wav-http" if audio else "none", "vision": False, "mic": False}})
        self.assertEqual((await self.recv(ws))["type"], "welcome")
        self.lists = await self.recv(ws)
        self.assertEqual((await self.recv(ws))["type"], "models")
        return ws

    async def recv(self, ws, timeout=5.0):
        while True:
            msg = await ws.receive(timeout=timeout)
            if msg.type != aiohttp.WSMsgType.TEXT:
                raise AssertionError(f"expected a text frame, got {msg.type!r}")
            data = json.loads(msg.data)
            data["_t"] = time.monotonic()
            if data.get("type") != "pong":
                return data

    async def until(self, ws, pred, timeout=8.0):
        seen = []
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while True:
            m = await self.recv(ws, max(0.05, deadline - loop.time()))
            seen.append(m)
            if pred(m):
                return m, seen

    async def quiet(self, ws, seconds):
        """Frames that arrive within `seconds` (expected to be none, usually)."""
        frames = []
        loop = asyncio.get_running_loop()
        deadline = loop.time() + seconds
        while (left := deadline - loop.time()) > 0:
            try:
                frames.append(await self.recv(ws, left))
            except asyncio.TimeoutError:
                break
        return frames

    async def reply(self, ws, timeout=8.0):
        start, seen = await self.until(ws, lambda m: m["type"] == "reply.start", timeout)
        mid = start["message_id"]
        end, more = await self.until(ws, lambda m: m["type"] in ("reply.end", "reply.cancel")
                                     and m["message_id"] == mid, timeout)
        frames = seen + more
        chunks = [m for m in frames if m["type"] == "reply.chunk" and m["message_id"] == mid]
        return {"start": start, "end": end, "chunks": chunks, "frames": frames, "id": mid}

    async def start_session(self, ws, role="main", report=True):
        cid = self.lists["characters"][0]["id"]
        await ws.send_json({"type": "session.start", "chat_id": "new",
                            "bindings": [{"role": role, "character_id": cid, "target": "avatar-1"}]})
        started, _ = await self.until(ws, lambda m: m["type"] == "session.started")
        greeting = await self.reply(ws)
        self.assertEqual(greeting["start"]["kind"], "greeting")
        if report:
            await self.played(ws, greeting)
        await self.until(ws, lambda m: m["type"] == "state" and m["state"] == "idle")
        return started, greeting

    async def played(self, ws, r):
        for c in r["chunks"]:
            for state in ("started", "finished"):
                await ws.send_json({"type": "playback", "message_id": r["id"], "chunk": c["index"], "state": state})

    async def messages(self, chat_id):
        async with self.http.get(f"{self.base}/api/chats/{chat_id}/messages") as r:
            return (await r.json())["messages"]

    async def fetch(self, path, headers=None):
        async with self.http.get(self.base + path, headers=headers or {}) as r:
            return r.status, dict(r.headers), await r.read()


class Voiced(Pipeline):
    async def test_chunks_carry_audio_in_order_even_when_a_later_one_is_ready_first(self):
        self.coqui.delay = lambda text: 0.8 if CHUNK0 in text else 0.05
        self.coqui.seconds = lambda text: 0.5 if CHUNK0 in text else 0.25
        ws = await self.connect()
        started, greeting = await self.start_session(ws)
        self.assertTrue(all(c["audio"] for c in greeting["chunks"]))
        self.assertEqual(greeting["start"]["role"], "main")

        self.coqui.done.clear()
        await ws.send_json({"type": "say", "text": "How is the shop today?"})
        r = await self.reply(ws)
        self.assertEqual(r["end"]["type"], "reply.end")
        self.assertEqual(r["start"]["role"], "main")
        self.assertEqual(r["start"]["speaker"], "Wren")
        kinds = [m["type"] if m["type"] != "state" else "state:" + m["state"] for m in r["frames"]]
        self.assertEqual(kinds[:3], ["state:thinking", "reply.start", "state:speaking"])
        chunks = r["chunks"]
        self.assertEqual([c["index"] for c in chunks], [0, 1, 2])
        # coqui finished chunks 1 and 2 before chunk 0, yet chunk 0 went out first
        order = [next(i for i, t in enumerate(self.coqui.done) if key in t) for key in (CHUNK0, CHUNK1, CHUNK2)]
        self.assertGreater(order[0], order[1])
        self.assertGreater(order[0], order[2])
        self.assertLessEqual(self.coqui.max_open, 2)
        for c in chunks:
            self.assertEqual(set(c) - {"_t"}, {"type", "message_id", "index", "text", "emotion", "audio",
                                               "duration", "range"})
            self.assertRegex(c["audio"], r"^/audio/[0-9a-f]{32}\.wav$")
            status, headers, body = await self.fetch(c["audio"])
            self.assertEqual(status, 200)
            self.assertEqual(headers["Content-Type"], "audio/wav")
            self.assertEqual(body[:4], b"RIFF")
            self.assertIsInstance(c["duration"], float)
        self.assertAlmostEqual(chunks[0]["duration"], 0.5, places=2)
        self.assertAlmostEqual(chunks[1]["duration"], 0.25, places=2)
        self.assertEqual(len({c["audio"] for c in chunks}), 3)
        self.assertIsNotNone(r["end"]["timing"]["first_audio"])
        self.assertGreaterEqual(r["end"]["timing"]["first_audio"], 0.8)
        # what coqui was asked: the chunk's clean text, the sample character's voice, the card's language
        req = next(q for q in self.coqui.requests if CHUNK1 in q["text"])
        self.assertEqual(req, {"text": req["text"], "voice": VOICE, "language": "en"})
        self.assertNotIn("[", req["text"])

        await self.played(ws, r)
        idle, _ = await self.until(ws, lambda m: m["type"] == "state")
        self.assertEqual(idle["state"], "idle")
        reply = (await self.messages(started["chat_id"]))[-1]
        self.assertEqual(reply["heard_text"], reply["text"])
        self.assertEqual([c["audio"] for c in reply["meta"]["chunks"]], [c["audio"] for c in chunks])
        self.assertTrue(reply["meta"]["voiced"])
        self.assertIn("spoken", reply["meta"]["timing"])
        await ws.close()

    async def test_at_most_two_requests_in_flight(self):
        self.coqui.delay = lambda text: 1.0
        ws = await self.connect()
        await self.start_session(ws)
        self.coqui.max_open = 0
        await ws.send_json({"type": "say", "text": "hi"})
        r = await self.reply(ws, timeout=10)
        self.assertEqual(len(r["chunks"]), 3)
        self.assertEqual(self.coqui.max_open, 2)
        await ws.close()

    async def test_speaking_lasts_until_the_last_chunk_is_reported(self):
        self.settings.playback_grace = 5.0
        ws = await self.connect()
        await self.start_session(ws)
        await ws.send_json({"type": "say", "text": "hi"})
        r = await self.reply(ws)
        self.assertEqual(await self.quiet(ws, 0.5), [], "still speaking: no idle without reports")
        for c in r["chunks"][:-1]:
            for state in ("started", "finished"):
                await ws.send_json({"type": "playback", "message_id": r["id"], "chunk": c["index"], "state": state})
        self.assertEqual(await self.quiet(ws, 0.3), [], "the last chunk has not been reported yet")
        last = r["chunks"][-1]["index"]
        await ws.send_json({"type": "playback", "message_id": r["id"], "chunk": last, "state": "started"})
        t = time.monotonic()
        await ws.send_json({"type": "playback", "message_id": r["id"], "chunk": last, "state": "skipped"})
        idle, _ = await self.until(ws, lambda m: m["type"] == "state")
        self.assertEqual(idle["state"], "idle")
        self.assertLess(idle["_t"] - t, 0.3)
        await ws.close()

    async def test_without_reports_speaking_ends_after_the_durations_plus_grace(self):
        self.coqui.seconds = lambda text: 0.6
        ws = await self.connect()
        await self.start_session(ws)
        await ws.send_json({"type": "say", "text": "hi"})
        r = await self.reply(ws)
        idle, _ = await self.until(ws, lambda m: m["type"] == "state")
        self.assertEqual(idle["state"], "idle")
        # The expected timeline from when each chunk arrived: each starts when sent or when the one
        # before it ends, lasts its duration; speech ends 0.4 s (the grace) after the last one.
        end = None
        for c in r["chunks"]:
            start = c["_t"] if end is None else max(c["_t"], end)
            end = start + c["duration"]
        expected = end + 0.4
        self.assertGreater(idle["_t"], expected - 0.15)
        self.assertLess(idle["_t"], expected + 0.5)
        await ws.close()

    async def test_interrupt_cancels_pending_speech(self):
        self.settings.tts_in_flight = 1
        self.app[PARLEY].hub.tts_slots = asyncio.Semaphore(1)
        self.settings.playback_grace = 5.0
        self.coqui.delay = lambda text: 0.5
        self.coqui.seconds = lambda text: 2.0
        ws = await self.connect()
        started, _ = await self.start_session(ws)
        self.coqui.requests.clear()
        await ws.send_json({"type": "say", "text": "tell me a story"})
        first, _ = await self.until(ws, lambda m: m["type"] == "reply.chunk")
        await ws.send_json({"type": "playback", "message_id": first["message_id"], "chunk": 0, "state": "started"})
        await ws.send_json({"type": "interrupt"})
        cancel, frames = await self.until(ws, lambda m: m["type"] in ("reply.cancel", "reply.end"))
        self.assertEqual(cancel["type"], "reply.cancel")
        self.assertEqual(cancel["message_id"], first["message_id"])
        self.assertEqual(cancel["heard_text"], first["text"])           # only what was played
        self.assertFalse([m for m in frames if m["type"] == "reply.chunk"])
        later = await self.quiet(ws, 1.5)
        self.assertEqual([m["type"] for m in later], ["state"])          # idle, and nothing else
        self.assertEqual(later[0]["state"], "idle")
        # chunk 1 was being voiced and was dropped; chunk 2 was never even asked for
        self.assertEqual(len(self.coqui.requests), 2)
        self.assertFalse(any(CHUNK2 in q["text"] for q in self.coqui.requests))
        reply = (await self.messages(started["chat_id"]))[-1]
        self.assertTrue(reply["meta"]["cancelled"])
        self.assertEqual(reply["heard_text"], reply["text"][:first["range"][1]])
        await ws.close()

    async def test_new_say_while_speaking_cuts_back_to_what_was_heard(self):
        self.settings.playback_grace = 5.0
        self.coqui.seconds = lambda text: 2.0
        ws = await self.connect()
        started, _ = await self.start_session(ws)
        await ws.send_json({"type": "say", "text": "first question"})
        r1 = await self.reply(ws)
        self.assertEqual(r1["end"]["type"], "reply.end")                 # all chunks are out ...
        await ws.send_json({"type": "playback", "message_id": r1["id"], "chunk": 0, "state": "started"})
        await ws.send_json({"type": "playback", "message_id": r1["id"], "chunk": 0, "state": "finished"})
        await ws.send_json({"type": "playback", "message_id": r1["id"], "chunk": 1, "state": "started"})
        await ws.send_json({"type": "say", "text": "second question"})   # ... but chunk 2 was not heard
        cancel, _ = await self.until(ws, lambda m: m["type"] == "reply.cancel")
        self.assertEqual(cancel["message_id"], r1["id"])
        self.assertEqual(cancel["heard_text"], " ".join(c["text"] for c in r1["chunks"][:2]))
        r2 = await self.reply(ws)
        self.assertFalse([m for m in r2["frames"] if m.get("message_id") == r1["id"]])
        msgs = await self.messages(started["chat_id"])
        old = next(m for m in msgs if m["id"] == r1["id"])
        self.assertTrue(old["meta"]["interrupted"])
        self.assertEqual(old["heard_text"], old["text"][:r1["chunks"][1]["range"][1]])
        prompt = self.app[PARLEY].llm.requests[-1]["messages"]
        self.assertIn(old["heard_text"], [m["content"] for m in prompt if m["role"] == "assistant"])
        await ws.close()

    async def test_late_reports_refine_heard_text(self):
        self.coqui.seconds = lambda text: 0.2
        ws = await self.connect()
        started, _ = await self.start_session(ws)
        await ws.send_json({"type": "say", "text": "hi"})
        r = await self.reply(ws)
        await self.until(ws, lambda m: m["type"] == "state" and m["state"] == "idle")    # by the timeout
        reply = (await self.messages(started["chat_id"]))[-1]
        self.assertEqual(reply["heard_text"], reply["text"])           # no reports: assumed heard
        self.assertEqual(reply["meta"]["assumed"], [0, 1, 2])
        for chunk, state in ((0, "started"), (1, "skipped"), (2, "skipped")):
            await ws.send_json({"type": "playback", "message_id": r["id"], "chunk": chunk, "state": state})
        await ws.send_json({"type": "flags.set", "set": []})
        await self.until(ws, lambda m: m["type"] == "flags")
        reply = (await self.messages(started["chat_id"]))[-1]
        self.assertEqual(reply["heard_text"], reply["text"][:r["chunks"][0]["range"][1]])
        await ws.close()

    async def test_react_events_wait_for_the_speech_to_end(self):
        self.settings.playback_grace = 5.0
        ws = await self.connect()
        await self.start_session(ws)
        await ws.send_json({"type": "say", "text": "hi"})
        r = await self.reply(ws)
        await ws.send_json({"type": "event", "route": "react", "text": "A bell rings.", "source": "test"})
        self.assertFalse([m for m in await self.quiet(ws, 0.6) if m["type"] == "reply.start"])
        await self.played(ws, r)
        held = await self.reply(ws)
        self.assertEqual(held["start"]["kind"], "react")
        await ws.close()

    async def test_role_from_the_binding(self):
        ws = await self.connect()
        _, greeting = await self.start_session(ws, role="left")
        self.assertEqual(greeting["start"]["role"], "left")
        await ws.close()


class Fallback(Pipeline):
    async def test_coqui_down_gives_text_and_one_notice_per_turn(self):
        await self.coqui.stop()
        ws = await self.connect()
        started, greeting = await self.start_session(ws, report=False)
        self.assertTrue(all(c["audio"] is None and c["duration"] is None for c in greeting["chunks"]))
        for line in ("hi", "still there?"):
            await ws.send_json({"type": "say", "text": line})
            r = await self.reply(ws)
            self.assertEqual(r["end"]["type"], "reply.end")
            self.assertEqual(len(r["chunks"]), 3)
            self.assertTrue(all(c["audio"] is None and c["duration"] is None for c in r["chunks"]))
            notices = [m for m in r["frames"] if m["type"] == "notice"]
            self.assertEqual(len(notices), 1)
            self.assertEqual((notices[0]["level"], notices[0]["code"]), ("warning", "voice_unavailable"))
            self.assertEqual(notices[0]["message_id"], r["id"])
            t = time.monotonic()
            idle, _ = await self.until(ws, lambda m: m["type"] == "state")
            self.assertEqual(idle["state"], "idle")
            self.assertLess(idle["_t"] - t, 0.3)                     # nothing to wait for: text only
        reply = (await self.messages(started["chat_id"]))[-1]
        self.assertEqual(reply["heard_text"], reply["text"])
        self.assertIn("voice_error", reply["meta"])
        self.coqui = FakeCoqui()            # so tearDown has something to stop
        await self.coqui.start()
        await ws.close()

    async def test_a_failure_mid_reply_makes_the_rest_text_only(self):
        self.coqui.fail = lambda text: 500 if CHUNK1 in text else None
        ws = await self.connect()
        await self.start_session(ws)
        await ws.send_json({"type": "say", "text": "hi"})
        r = await self.reply(ws)
        self.assertIsNotNone(r["chunks"][0]["audio"])
        self.assertEqual([c["audio"] for c in r["chunks"][1:]], [None, None])
        self.assertEqual(len([m for m in r["frames"] if m["type"] == "notice"]), 1)
        self.assertFalse(any(CHUNK2 in q["text"] for q in self.coqui.requests))
        await self.played(ws, {"id": r["id"], "chunks": r["chunks"][:1]})
        idle, _ = await self.until(ws, lambda m: m["type"] == "state")
        self.assertEqual(idle["state"], "idle")
        await ws.close()

    async def test_a_coqui_reply_that_is_not_a_wav(self):
        self.coqui.junk = True
        ws = await self.connect()
        await self.start_session(ws, report=False)
        await ws.send_json({"type": "say", "text": "hi"})
        r = await self.reply(ws)
        self.assertTrue(all(c["audio"] is None for c in r["chunks"]))
        notice = next(m for m in r["frames"] if m["type"] == "notice")
        self.assertIn("not a WAV", notice["text"])
        await ws.close()


class TextOnly(Pipeline):
    async def test_text_clients_keep_p0_behaviour(self):
        ws = await self.connect(audio=False)
        await self.start_session(ws, report=False)
        await ws.send_json({"type": "say", "text": "hi"})
        r = await self.reply(ws)
        self.assertTrue(all(c["audio"] is None for c in r["chunks"]))
        self.assertFalse([m for m in r["frames"] if m["type"] == "notice"])
        self.assertEqual(self.coqui.requests, [])
        t = time.monotonic()
        idle, _ = await self.until(ws, lambda m: m["type"] == "state")
        self.assertEqual(idle["state"], "idle")
        self.assertLess(idle["_t"] - t, 0.3)

        # A second hello switches audio on (the studio's "Speak replies")
        self.settings.playback_grace = 5.0
        await ws.send_json({"type": "hello", "client": "test", "version": "1", "protocol": 2,
                            "capabilities": {"audio": "wav-http"}})
        await self.until(ws, lambda m: m["type"] == "lists")
        await ws.send_json({"type": "say", "text": "and now?"})
        r = await self.reply(ws)
        self.assertTrue(all(c["audio"] for c in r["chunks"]))
        self.assertEqual(await self.quiet(ws, 0.3), [])                 # speaking, waiting for reports
        # ... and off again: nobody plays audio now, so the speech wait ends at once
        t = time.monotonic()
        await ws.send_json({"type": "hello", "client": "test", "version": "1", "protocol": 2, "capabilities": {}})
        idle, _ = await self.until(ws, lambda m: m["type"] == "state")
        self.assertEqual(idle["state"], "idle")
        self.assertLess(idle["_t"] - t, 0.5)
        await ws.close()

    async def test_a_watching_text_client_sees_idle_when_the_audio_client_leaves(self):
        self.settings.playback_grace = 5.0
        app = await self.connect()
        started, _ = await self.start_session(app)
        studio = await self.connect(audio=False)
        await studio.send_json({"type": "session.start", "chat_id": started["chat_id"]})
        await self.until(studio, lambda m: m["type"] == "session.started")
        await app.send_json({"type": "say", "text": "hi"})
        r = await self.reply(studio)
        self.assertTrue(all(c["audio"] for c in r["chunks"]))          # an audio client listens: voiced
        self.assertEqual(await self.quiet(studio, 0.3), [])
        await app.close()
        idle, _ = await self.until(studio, lambda m: m["type"] == "state", timeout=2)
        self.assertEqual(idle["state"], "idle")
        await studio.close()


class Rest(Pipeline):
    async def test_audio_is_served_with_ranges(self):
        p = self.app[PARLEY]
        data = make_wav(0.1)
        audio_id = p.audio.save(data)
        size = len(data)
        path = f"/audio/{audio_id}.wav"
        status, headers, body = await self.fetch(path)
        self.assertEqual((status, body), (200, data))
        self.assertEqual(headers["Content-Type"], "audio/wav")
        self.assertEqual(headers["Accept-Ranges"], "bytes")
        cases = [("bytes=0-9", 206, data[:10], f"bytes 0-9/{size}"),
                 ("bytes=10-", 206, data[10:], f"bytes 10-{size - 1}/{size}"),
                 ("bytes=-4", 206, data[-4:], f"bytes {size - 4}-{size - 1}/{size}"),
                 (f"bytes=100-{size * 2}", 206, data[100:], f"bytes 100-{size - 1}/{size}"),
                 (f"bytes={size}-", 416, b"", f"bytes */{size}"),
                 ("bytes=9-2", 416, b"", f"bytes */{size}"),
                 ("bytes=0-1,5-6", 200, data, None),
                 ("pages=1", 200, data, None)]
        for rng, want_status, want_body, want_range in cases:
            status, headers, body = await self.fetch(path, {"Range": rng})
            self.assertEqual(status, want_status, rng)
            self.assertEqual(body, want_body, rng)
            self.assertEqual(headers.get("Content-Range"), want_range, rng)
        async with self.http.head(self.base + path) as r:
            self.assertEqual((r.status, int(r.headers["Content-Length"])), (200, size))
        for bad in ("/audio/" + "0" * 32 + ".wav", "/audio/xyz.wav", "/audio/..%2Fparley.sqlite.wav"):
            status, _, body = await self.fetch(bad)
            self.assertEqual(status, 404, bad)
            self.assertIn(b"error", body)

    async def test_old_audio_is_swept_at_startup(self):
        await self.runner.cleanup()
        folder = os.path.join(self.tmp.name, "audio")
        os.makedirs(folder, exist_ok=True)
        old = os.path.join(folder, "a" * 32 + ".wav")
        new = os.path.join(folder, "b" * 32 + ".wav")
        for f in (old, new):
            with open(f, "wb") as fh:
                fh.write(b"RIFF")
        past = time.time() - 6 * 3600 - 60
        os.utime(old, (past, past))
        await self.start_brain()
        self.assertFalse(os.path.exists(old))
        self.assertTrue(os.path.exists(new))

    async def test_voices_and_setting_a_characters_voice(self):
        async with self.http.get(self.base + "/api/voices") as r:
            self.assertEqual(r.status, 200)
            data = await r.json()
        self.assertEqual(data["voices"], ["Claribel Dervla", "Ana Florence", "clone: wren.wav", "trained: wren"])
        self.assertEqual([f["id"] for f in data["fx"]], ["deeper", "hall"])
        self.assertEqual(data["default"], "")

        async with self.http.get(self.base + "/api/characters") as r:
            cid = (await r.json())["characters"][0]["id"]
        url = f"{self.base}/api/characters/{cid}"
        patch = {"parley": {"voice": "clone: wren.wav", "fx": "deeper+hall", "rate": 2, "pitch": -1, "volume": 90}}
        async with self.http.patch(url, json=patch) as r:
            self.assertEqual(r.status, 200)
            ext = (await r.json())["card"]["extensions"]["parley"]
        self.assertEqual(ext["voice"], "clone: wren.wav")
        self.assertEqual(ext["max_sentences"], 3)                 # the seed's other settings stay
        for bad in ({"parley": {"rate": 50}}, {"parley": {"colour": "red"}}, {"voice": "x"}, [1]):
            async with self.http.patch(url, json=bad) as r:
                self.assertEqual(r.status, 400, bad)
        async with self.http.patch(url, data=b"not json") as r:
            self.assertEqual(r.status, 400)
        async with self.http.patch(f"{self.base}/api/characters/999", json=patch) as r:
            self.assertEqual(r.status, 404)
        async with self.http.patch(url, json=patch, headers={"Origin": "http://evil.example"}) as r:
            self.assertEqual(r.status, 403)

        ws = await self.connect()
        started, _ = await self.start_session(ws)
        req = self.coqui.requests[-1]
        self.assertEqual({k: req[k] for k in ("voice", "fx", "rate", "pitch", "volume")},
                         {"voice": "clone: wren.wav", "fx": "deeper+hall", "rate": "2", "pitch": "-1", "volume": "90"})
        # A change applies to an open chat from its next reply
        async with self.http.patch(url, json={"parley": {"voice": "trained: wren", "fx": None}}) as r:
            self.assertEqual(r.status, 200)
        await ws.send_json({"type": "say", "text": "hi"})
        await self.reply(ws)
        req = self.coqui.requests[-1]
        self.assertEqual(req["voice"], "trained: wren")
        self.assertNotIn("fx", req)
        await ws.close()

    async def test_voices_when_coqui_is_down(self):
        await self.coqui.stop()
        async with self.http.get(self.base + "/api/voices") as r:
            self.assertEqual(r.status, 502)
            self.assertIn("error", await r.json())
        self.coqui = FakeCoqui()
        await self.coqui.start()


class EmotionClips(Pipeline):
    async def set_voice(self, voice):
        async with self.http.get(self.base + "/api/characters") as r:
            cid = (await r.json())["characters"][0]["id"]
        async with self.http.patch(f"{self.base}/api/characters/{cid}", json={"parley": {"voice": voice}}) as r:
            self.assertEqual(r.status, 200)

    def voice_for(self, key):
        return next(q for q in reversed(self.coqui.requests) if key in q["text"]).get("voice")

    async def test_an_emotion_picks_the_clone_voices_clip_for_it(self):
        self.coqui.voice_names += ["clone: wren.happy.wav", "clone: wren.sad.wav", "clone: Other.tender.wav"]
        await self.set_voice("clone: wren.wav")
        ws = await self.connect()
        _, greeting = await self.start_session(ws)               # "[happy] Oh, hi there! ..."
        self.assertEqual(greeting["chunks"][0]["emotion"], "happy")
        self.assertEqual(self.voice_for("hi there"), "clone: wren.happy.wav")
        await ws.send_json({"type": "say", "text": "hi"})
        r = await self.reply(ws)
        self.assertEqual([c["emotion"] for c in r["chunks"]], ["happy", None, "tender"])
        self.assertEqual(self.voice_for(CHUNK0), "clone: wren.happy.wav")
        self.assertEqual(self.voice_for(CHUNK1), "clone: wren.wav")         # no emotion
        self.assertEqual(self.voice_for(CHUNK2), "clone: wren.wav")         # no tender clip of this voice
        sent = {key: next(q for q in reversed(self.coqui.requests) if key in q["text"]).get("emotion")
                for key in (CHUNK0, CHUNK1, CHUNK2)}
        self.assertEqual(sent, {CHUNK0: "happy", CHUNK1: None, CHUNK2: "tender"})    # for voices that take directions
        self.assertEqual(self.coqui.voice_lists, 1)                              # the list is cached
        await self.played(ws, r)
        await self.until(ws, lambda m: m["type"] == "state" and m["state"] == "idle")

        # One-off speech too
        await ws.send_json({"type": "tts", "text": "[sad] Oh no, that is a shame.", "ref": 1})
        audio, _ = await self.until(ws, lambda m: m["type"] == "tts.audio")
        self.assertEqual(audio["text"], "Oh no, that is a shame.")
        self.assertEqual(self.voice_for("that is a shame"), "clone: wren.sad.wav")

        # Only clone voices have clips
        await self.set_voice("trained: wren")
        await ws.send_json({"type": "say", "text": "and now?"})
        await self.reply(ws)
        self.assertEqual(self.voice_for(CHUNK0), "trained: wren")
        await ws.close()

    async def test_without_clips_or_a_voice_list_the_voice_stays(self):
        await self.set_voice("clone: wren.wav")
        ws = await self.connect()
        await self.start_session(ws)
        self.assertEqual(self.voice_for("hi there"), "clone: wren.wav")
        await ws.close()


class DefaultVoice(Pipeline):
    SETTINGS = {"default_voice": "Ana Florence"}

    async def test_the_default_voice_is_used_when_the_card_has_none(self):
        ws = await self.connect()
        await self.start_session(ws)
        self.assertTrue(self.coqui.requests)
        self.assertTrue(all(q.get("voice") == "Ana Florence" for q in self.coqui.requests))
        async with self.http.get(self.base + "/api/info") as r:
            info = await r.json()
        self.assertTrue(info["voice"]["reachable"])
        self.assertEqual(info["voice"]["default_voice"], "Ana Florence")
        self.assertIs(info["voice"]["info"]["trainer"]["running"], True)     # the studio shows Voices for it
        await ws.close()


class NarratorVoice(Pipeline):
    SETTINGS = {"default_voice": "Ana Florence", "narrator_voice": "Claribel Dervla"}

    async def test_the_narrator_speaks_in_its_own_voice_and_reports_reach_it(self):
        ws = await self.connect()
        started, _ = await self.start_session(ws)
        await ws.send_json({"type": "event", "route": "narrate", "text": "The shop bell rings. Sam comes in.",
                            "exact": True})
        r = await self.reply(ws)
        self.assertEqual((r["start"]["speaker"], r["start"]["role"]), ("Narrator", "narrator"))
        self.assertEqual(len(r["chunks"]), 2)
        self.assertTrue(all(c["audio"] for c in r["chunks"]))
        voices = {q["text"]: q.get("voice") for q in self.coqui.requests}
        self.assertEqual(voices["The shop bell rings."], "Claribel Dervla")
        self.assertEqual(voices["Sam comes in."], "Claribel Dervla")
        self.assertEqual({v for t, v in voices.items() if "bell" not in t and "comes in" not in t}, {"Ana Florence"})
        # playback reports work for the narrator's lines as for the character's
        await ws.send_json({"type": "playback", "message_id": r["id"], "chunk": 0, "state": "finished"})
        await ws.send_json({"type": "playback", "message_id": r["id"], "chunk": 1, "state": "skipped"})
        await self.until(ws, lambda m: m["type"] == "state" and m["state"] == "idle")
        narration = (await self.messages(started["chat_id"]))[-1]
        self.assertEqual((narration["role"], narration["heard_text"]), ("narration", "The shop bell rings."))
        await ws.close()


if __name__ == "__main__":
    unittest.main()
