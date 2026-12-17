"""Model selection end to end (docs/ARCHITECTURE.md, Models): the brain against a fake llama.cpp
router (loopback only) and against the fake backend, driven over the WebSocket and REST.
Needs aiohttp, so it runs in the brain image and is skipped on a bare host Python.
"""
import asyncio
import json
import os
import tempfile
import time
import unittest

import support

if support.HAVE_AIOHTTP:
    import aiohttp
    from aiohttp import web

    from parley import llm as llm_module
    from parley import models as models_module
    from parley.config import Settings
    from parley.server import PARLEY, create_app
    from test_tts_pipeline import FakeCoqui

GEMMA = "gemma-4-12B-it-Q4_K_M"
OTHER = "other-instruct-Q4_K_M"
THOUGHT = "SECRET-THOUGHT the user wants a greeting"


class FakeRouter:
    """A llama.cpp router as far as Parley uses it: GET /models (and /v1/models), POST
    /models/load and /models/unload (answered at once; the load then takes `load_seconds`),
    GET /models/sse (progress events), POST /v1/chat/completions (streams a reply when the
    requested model is loaded). `single=True` serves one fixed model (no status objects)."""

    def __init__(self, models=(GEMMA, OTHER), loaded=(), load_seconds=0.3, single=False,
                 unload_seconds=0.0, strict_limit=False):
        self.state = {m: {"value": "loaded" if m in loaded else "unloaded"} for m in models}
        self.load_seconds = load_seconds
        self.unload_seconds = unload_seconds   # like the real router: an unload takes a while
        self.strict_limit = strict_limit       # like the real router: refuse a load while another is in
        self.single = single
        self.fail = set()               # ids whose load fails
        self.reasoning = False          # stream reasoning_content before the reply
        self.reply = "Hello there, friend. How are you doing today? I am fine, thanks."
        self.word_delay = 0.005
        self.progress_events = 4        # SSE progress events per load
        self.loads, self.unloads, self.chats, self.reloads = [], [], [], 0
        self.listeners: set[asyncio.Queue] = set()
        self.tasks = set()
        self.app = web.Application()
        self.app.router.add_get("/models", self.models)
        self.app.router.add_get("/v1/models", self.models)
        self.app.router.add_post("/models/load", self.load)
        self.app.router.add_post("/models/unload", self.unload)
        self.app.router.add_get("/models/sse", self.sse)
        self.app.router.add_post("/v1/chat/completions", self.chat)
        self.runner = None

    async def start(self):
        self.runner = web.AppRunner(self.app, access_log=None)
        await self.runner.setup()
        await web.TCPSite(self.runner, "127.0.0.1", 0).start()
        return f"http://127.0.0.1:{self.runner.addresses[0][1]}"

    async def stop(self):
        for t in self.tasks:
            t.cancel()
        for q in list(self.listeners):
            q.put_nowait(None)          # ends the /models/sse handlers, so cleanup need not wait for them
        await self.runner.cleanup()

    async def models(self, request):
        if request.query.get("reload"):
            self.reloads += 1
        if self.single:
            return web.json_response({"object": "list", "data": [{"id": "single.gguf", "object": "model"}]})
        return web.json_response({"object": "list", "data": [
            {"id": m, "object": "model", "path": f"/models/{m}.gguf", "status": dict(st, args=["/app/llama-server"])}
            for m, st in self.state.items()]})

    def push(self, model, status, progress=None):
        data = {"status": status}
        if progress is not None:
            data["progress"] = {"value": progress}
        for q in list(self.listeners):
            q.put_nowait({"model": model, "event": "model_status", "data": data})

    async def load(self, request):
        mid = (await request.json()).get("model")
        if mid not in self.state:
            return web.json_response({"error": {"message": f"model {mid} not found"}}, status=400)
        if self.strict_limit and any(o != mid and st["value"] in ("loaded", "loading") for o, st in self.state.items()):
            self.refused = getattr(self, "refused", 0) + 1
            return web.json_response({"error": {"code": 500, "message": "model limit reached, try again later",
                                                "type": "server_error"}}, status=500)
        self.loads.append(mid)
        for other, st in self.state.items():     # --models-max 1
            if other != mid and st["value"] in ("loaded", "loading"):
                self.state[other] = {"value": "unloaded"}
        self.state[mid] = {"value": "loading"}
        task = asyncio.get_running_loop().create_task(self._loading(mid))
        self.tasks.add(task)
        return web.json_response({"success": True})

    async def _loading(self, mid):
        steps = max(1, self.progress_events)
        for i in range(steps):
            self.push(mid, "loading", i / steps)
            await asyncio.sleep(self.load_seconds / steps)
        if mid in self.fail:
            self.state[mid] = {"value": "unloaded", "failed": True, "exit_code": 1}
            self.push(mid, "unloaded")
        else:
            self.state[mid] = {"value": "loaded"}
            self.push(mid, "loaded")

    async def unload(self, request):
        mid = (await request.json()).get("model")
        self.unloads.append(mid)
        if mid in self.state:
            if self.unload_seconds > 0:
                async def later():
                    await asyncio.sleep(self.unload_seconds)
                    self.state[mid] = {"value": "unloaded"}
                task = asyncio.get_running_loop().create_task(later())
                self.tasks.add(task)
            else:
                self.state[mid] = {"value": "unloaded"}
        return web.json_response({"success": True})

    async def sse(self, request):
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        q = asyncio.Queue()
        self.listeners.add(q)
        try:
            while True:
                event = await q.get()
                if event is None:
                    break
                await resp.write(f"data: {json.dumps(event)}\n\n".encode())
        except (ConnectionResetError, asyncio.CancelledError):
            pass
        finally:
            self.listeners.discard(q)
        return resp

    async def chat(self, request):
        body = await request.json()
        self.chats.append(body)
        if not self.single and self.state.get(body.get("model"), {}).get("value") != "loaded":
            return web.json_response({"error": {"message": f"model {body.get('model')} is not loaded"}}, status=400)
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        try:
            if self.reasoning:
                for piece in (THOUGHT, ". Wren: [happy] I should say hi.\n"):
                    data = json.dumps({"choices": [{"delta": {"reasoning_content": piece}}]})
                    await resp.write(f"data: {data}\n\n".encode())
            for word in self.reply.split(" "):
                data = json.dumps({"choices": [{"delta": {"content": word + " "}}]})
                await resp.write(f"data: {data}\n\n".encode())
                await asyncio.sleep(self.word_delay)
            await resp.write(b"data: [DONE]\n\n")
        except ConnectionResetError:
            pass
        return resp


class Base(unittest.IsolatedAsyncioTestCase):
    """The brain on a free loopback port; subclasses say which LLM it talks to."""

    async def asyncSetUp(self):
        self._poll = llm_module.LOAD_POLL
        llm_module.LOAD_POLL = 0.05
        self.tmp = tempfile.TemporaryDirectory()
        self.coqui = FakeCoqui()
        self.voice_url = await self.coqui.start()
        self.http = aiohttp.ClientSession()
        self.runner = None

    async def start_brain(self, **options):
        opts = dict(env={}, data_dir=self.tmp.name, fake_delay=0.02, voice_url=self.voice_url, user_name="Sam",
                    playback_grace=0.3, model_load_timeout=5, models_dir=os.path.join(self.tmp.name, "models"),
                    stt_dir=os.path.join(self.tmp.name, "stt"))         # never a real speech model
        opts.update(options)
        self.settings = Settings.load(**opts)
        self.app = create_app(self.settings)
        self.runner = web.AppRunner(self.app, access_log=None)
        await self.runner.setup()
        await web.TCPSite(self.runner, "127.0.0.1", 0).start()
        self.base = f"http://127.0.0.1:{self.runner.addresses[0][1]}"

    async def asyncTearDown(self):
        await self.http.close()
        if self.runner is not None:
            await self.runner.cleanup()
        await self.coqui.stop()
        self.tmp.cleanup()
        llm_module.LOAD_POLL = self._poll

    async def connect(self, audio=False):
        ws = await self.http.ws_connect(self.base + "/ws")
        await ws.send_json({"type": "hello", "client": "test", "version": "1", "protocol": 2,
                            "capabilities": {"audio": "wav-http" if audio else "none"}})
        self.assertEqual((await self.recv(ws))["type"], "welcome")
        self.lists = await self.recv(ws)
        self.assertEqual(self.lists["type"], "lists")
        models = await self.recv(ws)
        self.assertEqual(models["type"], "models")
        return ws, models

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

    async def models_until(self, ws, status, current=None, timeout=8.0):
        def done(m):
            return m["type"] == "models" and m["status"] == status and (current is None or m["current"] == current)
        return await self.until(ws, done, timeout)

    async def loaded(self, timeout=8.0):
        """Wait until the brain reports a loaded model (startup)."""
        p = self.app[PARLEY]
        deadline = time.monotonic() + timeout
        while p.models.status != "loaded":
            self.assertLess(time.monotonic(), deadline, f"still {p.models.status}: {p.models.error}")
            await asyncio.sleep(0.02)

    async def session(self, ws):
        await ws.send_json({"type": "session.start", "chat_id": "new"})
        started, _ = await self.until(ws, lambda m: m["type"] == "session.started")
        await self.until(ws, lambda m: m["type"] == "reply.end")             # the greeting
        await self.until(ws, lambda m: m["type"] == "state" and m["state"] == "idle")
        return started

    async def reply(self, ws, timeout=8.0):
        start, seen = await self.until(ws, lambda m: m["type"] == "reply.start", timeout)
        end, more = await self.until(ws, lambda m: m["type"] in ("reply.end", "reply.cancel")
                                     and m["message_id"] == start["message_id"], timeout)
        frames = seen + more
        return {"start": start, "end": end, "frames": frames,
                "chunks": [m for m in frames if m["type"] == "reply.chunk" and m["message_id"] == start["message_id"]]}


class RouterBase(Base):
    SINGLE = False

    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.router = FakeRouter(single=self.SINGLE)
        self.router_url = await self.router.start()

    async def asyncTearDown(self):
        await super().asyncTearDown()
        await self.router.stop()

    async def start(self, **options):
        await self.start_brain(llm="openai", llm_url=self.router_url + "/v1", **options)

    async def chat_messages(self, chat_id):
        async with self.http.get(f"{self.base}/api/chats/{chat_id}/messages") as r:
            return (await r.json())["messages"]


@unittest.skipUnless(support.HAVE_AIOHTTP, "needs aiohttp: run the suite in the brain image")
class Router(RouterBase):

    async def test_startup_loads_the_default_and_items_carry_sizes(self):
        os.makedirs(os.path.join(self.tmp.name, "models"))
        with open(os.path.join(self.tmp.name, "models", GEMMA + ".gguf"), "wb") as f:
            f.truncate(1_500_000_000)           # sparse: 1.5 GB on paper
        await self.start()
        ws, first = await self.connect()
        self.assertEqual(first["default"], GEMMA)
        self.assertEqual(first["current"], GEMMA)
        self.assertIn(first["status"], ("loading", "loaded"))
        if first["status"] == "loading":
            await self.models_until(ws, "loaded")
        self.assertEqual(self.router.loads, [GEMMA])
        async with self.http.get(self.base + "/api/models") as r:
            body = await r.json()
        self.assertNotIn("type", body)
        self.assertEqual((body["current"], body["status"], body["progress"], body["error"]), (GEMMA, "loaded", None, None))
        items = {i["id"]: i for i in body["items"]}
        self.assertEqual(set(items), {GEMMA, OTHER})
        self.assertEqual(items[GEMMA], {"id": GEMMA, "size_gb": 1.5, "status": "loaded"})
        self.assertEqual(items[OTHER], {"id": OTHER, "size_gb": None, "status": "unloaded"})
        async with self.http.get(self.base + "/api/info") as r:
            self.assertEqual((await r.json())["model"], {"current": GEMMA, "status": "loaded"})
        await ws.close()

    async def test_the_default_accepts_a_file_name_and_an_already_loaded_model_is_kept(self):
        self.router.state[OTHER] = {"value": "loaded"}
        await self.start(llm_model=OTHER + ".gguf")
        await self.loaded()
        self.assertEqual(self.app[PARLEY].models.current, OTHER)
        self.assertEqual(self.router.loads, [])

    async def test_a_restart_keeps_the_model_already_loaded_instead_of_the_default(self):
        self.router.state[OTHER] = {"value": "loaded"}
        await self.start()                      # the default is GEMMA
        await self.loaded()
        self.assertEqual(self.app[PARLEY].models.current, OTHER)
        self.assertEqual(self.router.loads, [])
        self.assertEqual(self.router.unloads, [])

    async def test_a_default_already_loading_is_followed_not_loaded_twice(self):
        self.router.state[GEMMA] = {"value": "loading"}

        async def finish():
            await asyncio.sleep(0.4)
            self.router.state[GEMMA] = {"value": "loaded"}
        task = asyncio.get_running_loop().create_task(finish())
        await self.start()
        ws, models = await self.connect()
        self.assertEqual(models["status"], "loading")
        await self.models_until(ws, "loaded", GEMMA)
        self.assertEqual(self.router.loads, [])
        await task
        await ws.close()

    async def test_a_missing_default_leaves_no_model(self):
        await self.start(llm_model="nothing-like-it.gguf")
        ws, models = await self.connect()
        if models["status"] == "loading":
            models, _ = await self.until(ws, lambda m: m["type"] == "models")
        self.assertEqual((models["current"], models["status"]), (None, "none"))
        self.assertIn("nothing-like-it", models["error"])
        await self.session(ws)                  # the greeting needs no model
        await ws.send_json({"type": "say", "text": "hello?"})
        err, frames = await self.until(ws, lambda m: m["type"] == "error")
        self.assertEqual(err["code"], "model_unavailable")
        await self.until(ws, lambda m: m["type"] == "state" and m["state"] == "idle")
        self.assertEqual(self.router.chats, [])
        await ws.close()

    async def test_select_loads_and_every_client_sees_it(self):
        await self.start()
        await self.loaded()
        a, _ = await self.connect()
        b, _ = await self.connect()
        await a.send_json({"type": "model.select", "model": OTHER + ".gguf"})     # a file name works too
        for ws in (a, b):
            loading, _ = await self.models_until(ws, "loading", OTHER)
            self.assertEqual(loading["progress"], 0.0)
            self.assertIsNone(loading["error"])
            self.assertEqual({i["id"]: i["status"] for i in loading["items"]}, {GEMMA: "unloaded", OTHER: "loading"})
            done, seen = await self.models_until(ws, "loaded", OTHER)
            self.assertIsNone(done["progress"])
            self.assertEqual({i["id"]: i["status"] for i in done["items"]}, {GEMMA: "unloaded", OTHER: "loaded"})
            progress = [m["progress"] for m in seen if m["type"] == "models" and m["status"] == "loading"]
            self.assertEqual(progress, sorted(progress))
        self.assertEqual(self.router.loads, [GEMMA, OTHER])
        self.assertIn(GEMMA, self.router.unloads)
        # Selecting the loaded model again changes nothing: the asker just gets `models` again
        await b.send_json({"type": "model.select", "model": OTHER})
        again, _ = await self.until(b, lambda m: m["type"] == "models")
        self.assertEqual((again["current"], again["status"]), (OTHER, "loaded"))
        self.assertEqual(self.router.loads, [GEMMA, OTHER])
        # Replies now go to the new model
        await self.session(a)
        await a.send_json({"type": "say", "text": "hi"})
        r = await self.reply(a)
        self.assertEqual(r["end"]["type"], "reply.end")
        self.assertEqual(self.router.chats[-1]["model"], OTHER)
        await a.close()
        await b.close()

    async def test_select_waits_for_a_slow_unload_like_the_real_router(self):
        # llama.cpp b13151 unloads asynchronously and answers a load made before the old
        # model has left with HTTP 500 "model limit reached, try again later".
        await self.start()
        await self.loaded()
        self.router.unload_seconds = 0.6
        self.router.strict_limit = True
        ws, _ = await self.connect()
        await ws.send_json({"type": "model.select", "model": OTHER})
        done, seen = await self.models_until(ws, "loaded", OTHER)
        self.assertFalse([m for m in seen if m["type"] == "models" and m["status"] == "failed"])
        self.assertIsNone(done["error"])
        self.assertEqual(self.router.loads, [GEMMA, OTHER])
        self.assertIn(GEMMA, self.router.unloads)
        await ws.close()

    async def test_progress_updates_are_throttled(self):
        self.router.progress_events = 60
        self.router.load_seconds = 1.2
        await self.start()
        await self.loaded()
        ws, _ = await self.connect()
        await ws.send_json({"type": "model.select", "model": OTHER})
        _, seen = await self.models_until(ws, "loaded", OTHER)
        loading = [m for m in seen if m["type"] == "models" and m["status"] == "loading"]
        self.assertGreaterEqual(len(loading), 3)                    # progress does come through ...
        self.assertLessEqual(len(loading), 4 * 1.2 + 3)             # ... at most 4 a second
        gaps = [b["_t"] - a["_t"] for a, b in zip(loading[1:], loading[2:])]
        self.assertTrue(all(g > 0.2 for g in gaps), gaps)
        await ws.close()

    async def test_unknown_model_and_bad_requests(self):
        await self.start()
        await self.loaded()
        ws, _ = await self.connect()
        await ws.send_json({"type": "model.select", "model": "no-such-model"})
        err, _ = await self.until(ws, lambda m: m["type"] == "error")
        self.assertEqual((err["code"], err["ref"]), ("not_found", "model.select"))
        self.assertGreaterEqual(self.router.reloads, 1)            # it looked for a new file first
        await ws.send_json({"type": "model.select"})
        err, _ = await self.until(ws, lambda m: m["type"] == "error")
        self.assertEqual(err["code"], "bad_request")
        async with self.http.post(self.base + "/api/models/select", json={"model": "nope"}) as r:
            self.assertEqual(r.status, 404)
            self.assertEqual((await r.json())["code"], "not_found")
        async with self.http.post(self.base + "/api/models/select", json={"model": OTHER},
                                  headers={"Origin": "http://evil.example"}) as r:
            self.assertEqual(r.status, 403)
        async with self.http.post(self.base + "/api/models/select", data=b"nope") as r:
            self.assertEqual(r.status, 400)
        self.assertEqual(self.router.loads, [GEMMA])
        async with self.http.post(self.base + "/api/models/select", json={"model": OTHER}) as r:
            self.assertEqual(r.status, 200)
            body = await r.json()
        self.assertEqual((body["current"], body["status"]), (OTHER, "loading"))
        await self.models_until(ws, "loaded", OTHER)
        await ws.close()

    async def test_select_during_a_reply_interrupts_it(self):
        self.router.reply = " ".join(["This is a long sentence with many words in it."] * 5)
        self.router.word_delay = 0.06
        await self.start()
        await self.loaded()
        ws, _ = await self.connect()
        await self.session(ws)
        await ws.send_json({"type": "say", "text": "tell me everything"})
        await self.until(ws, lambda m: m["type"] == "reply.chunk")
        await ws.send_json({"type": "model.select", "model": OTHER})
        cancel, frames = await self.until(ws, lambda m: m["type"] in ("reply.cancel", "reply.end"))
        self.assertEqual(cancel["type"], "reply.cancel")
        types = [m["type"] for m in frames]
        self.assertNotIn("models", types)                          # interrupted first, then loading
        idle, _ = await self.until(ws, lambda m: m["type"] == "state")
        self.assertEqual(idle["state"], "idle")
        await self.models_until(ws, "loading", OTHER)
        await self.models_until(ws, "loaded", OTHER)
        await ws.close()

    async def test_a_say_while_loading_waits_and_then_replies(self):
        self.router.load_seconds = 0.8
        await self.start()
        await self.loaded()
        ws, _ = await self.connect()
        await self.session(ws)
        await ws.send_json({"type": "model.select", "model": OTHER})
        await self.models_until(ws, "loading", OTHER)
        t = time.monotonic()
        await ws.send_json({"type": "say", "text": "are you there?"})
        thinking, _ = await self.until(ws, lambda m: m["type"] == "state")
        self.assertEqual(thinking["state"], "thinking")
        start, seen = await self.until(ws, lambda m: m["type"] == "reply.start")
        loaded = [m for m in seen if m["type"] == "models" and m["status"] == "loaded"]
        self.assertTrue(loaded, "the reply started only once the model was loaded")
        self.assertGreater(start["_t"] - t, 0.4)
        end, _ = await self.until(ws, lambda m: m["type"] in ("reply.end", "reply.cancel"))
        self.assertEqual(end["type"], "reply.end")
        self.assertEqual(self.router.chats[-1]["model"], OTHER)
        await ws.close()

    async def test_a_failed_load_gives_model_unavailable(self):
        self.router.fail.add(OTHER)
        self.router.load_seconds = 0.6
        await self.start()
        await self.loaded()
        ws, _ = await self.connect()
        started = await self.session(ws)
        await ws.send_json({"type": "model.select", "model": OTHER})
        await self.models_until(ws, "loading", OTHER)
        await ws.send_json({"type": "say", "text": "hello?"})
        err, seen = await self.until(ws, lambda m: m["type"] == "error")
        self.assertEqual(err["code"], "model_unavailable")
        failed = [m for m in seen if m["type"] == "models" and m["status"] == "failed"]
        self.assertTrue(failed)
        self.assertEqual(failed[-1]["current"], OTHER)
        self.assertIn("exit code 1", failed[-1]["error"])
        self.assertEqual({i["id"]: i["status"] for i in failed[-1]["items"]}[OTHER], "failed")
        idle, _ = await self.until(ws, lambda m: m["type"] == "state" and m["state"] == "idle")
        self.assertFalse([m for m in seen if m["type"] == "reply.start"])
        roles = [m["role"] for m in await self.chat_messages(started["chat_id"])]
        self.assertEqual(roles, ["char", "user"])                   # no empty reply left behind
        # A say now fails at once; picking a working model again recovers
        await ws.send_json({"type": "say", "text": "still nothing?"})
        err, _ = await self.until(ws, lambda m: m["type"] == "error", timeout=2)
        self.assertEqual(err["code"], "model_unavailable")
        await ws.send_json({"type": "model.select", "model": GEMMA})
        await self.models_until(ws, "loaded", GEMMA)
        await ws.send_json({"type": "say", "text": "and now?"})
        self.assertEqual((await self.reply(ws))["end"]["type"], "reply.end")
        await ws.close()

    async def test_a_load_that_takes_too_long_fails(self):
        self.router.load_seconds = 3
        await self.start(model_load_timeout=0.5)
        ws, _ = await self.connect()
        failed, _ = await self.models_until(ws, "failed")
        self.assertIn("longer than 0.5 s", failed["error"])
        await ws.close()

    async def test_the_greeting_does_not_wait_for_a_model(self):
        self.router.load_seconds = 3
        await self.start()
        ws, models = await self.connect()
        self.assertEqual(models["status"], "loading")
        t = time.monotonic()
        await ws.send_json({"type": "session.start", "chat_id": "new"})
        greeting = await self.reply(ws, timeout=2)
        self.assertEqual(greeting["start"]["kind"], "greeting")
        self.assertEqual(greeting["end"]["type"], "reply.end")
        self.assertLess(time.monotonic() - t, 1.5)
        self.assertEqual(self.app[PARLEY].models.status, "loading")
        await ws.close()

    async def test_reasoning_is_never_spoken(self):
        self.router.reasoning = True
        await self.start()
        await self.loaded()
        ws, _ = await self.connect(audio=True)
        started = await self.session(ws)
        self.coqui.requests.clear()
        await ws.send_json({"type": "say", "text": "hi"})
        r = await self.reply(ws)
        self.assertEqual(r["end"]["type"], "reply.end")
        everything = json.dumps(r["frames"]) + json.dumps(self.coqui.requests)
        self.assertNotIn("SECRET-THOUGHT", everything)
        self.assertNotIn("I should say hi", everything)
        self.assertTrue(r["chunks"][0]["text"].startswith("Hello there, friend."))
        self.assertTrue(all(c["audio"] for c in r["chunks"]))
        self.assertTrue(self.coqui.requests)
        self.assertNotIn("SECRET-THOUGHT", json.dumps(await self.chat_messages(started["chat_id"])))
        await ws.close()


@unittest.skipUnless(support.HAVE_AIOHTTP, "needs aiohttp: run the suite in the brain image")
class CharacterModels(RouterBase):
    """A character's own chat model (extensions.parley.model): its turns use it, loading it first
    when it is local; characters without one go back to the server-wide choice."""

    async def set_model(self, ws, character_id, model):
        await ws.send_json({"type": "character.update", "id": character_id, "fields": {"model": model}})
        got, _ = await self.until(ws, lambda m: m["type"] in ("character", "error"))
        return got

    async def open_chat(self, ws, character_id):
        await ws.send_json({"type": "session.start", "chat_id": "new",
                            "bindings": [{"role": "main", "character_id": character_id, "target": "a"}]})
        started, _ = await self.until(ws, lambda m: m["type"] == "session.started")
        if character_id == self.lists["characters"][0]["id"]:      # Wren has a greeting; a blank card none
            await self.until(ws, lambda m: m["type"] == "state" and m["state"] == "idle")
        return started

    async def test_its_turns_load_its_model_and_the_others_go_back(self):
        await self.start()
        await self.loaded()
        a, first = await self.connect()
        self.assertEqual(first["selected"], GEMMA)
        wren = self.lists["characters"][0]["id"]
        got = await self.set_model(a, wren, OTHER)
        self.assertEqual(got["character"]["model"], OTHER)
        await self.open_chat(a, wren)               # the chat opening starts the load
        loaded, _ = await self.models_until(a, "loaded", OTHER)
        self.assertEqual(loaded["selected"], GEMMA)     # the server-wide choice stays
        await a.send_json({"type": "say", "text": "hi"})
        r = await self.reply(a)
        self.assertEqual(r["end"]["type"], "reply.end")
        self.assertEqual(self.router.chats[-1]["model"], OTHER)
        # Another character, without a model of its own: the server's choice loads again
        b, _ = await self.connect()
        await b.send_json({"type": "character.create", "fields": {"name": "Wren two"}})
        made, _ = await self.until(b, lambda m: m["type"] == "character")
        self.assertIsNone(made["character"]["model"])
        await self.open_chat(b, made["character"]["id"])
        await b.send_json({"type": "say", "text": "hello"})
        r = await self.reply(b)
        self.assertEqual(r["end"]["type"], "reply.end")
        self.assertEqual(self.router.chats[-1]["model"], GEMMA)
        self.assertEqual(self.router.loads, [GEMMA, OTHER, GEMMA])
        # Back in Wren's chat: hers again
        await a.send_json({"type": "say", "text": "and you?"})
        r = await self.reply(a)
        self.assertEqual(self.router.chats[-1]["model"], OTHER)
        # Selecting the model in use makes it the server-wide choice; nothing loads
        await a.send_json({"type": "model.select", "model": OTHER})
        chosen, _ = await self.until(a, lambda m: m["type"] == "models" and m["selected"] == OTHER)
        self.assertEqual(chosen["current"], OTHER)
        await b.send_json({"type": "say", "text": "still there?"})
        await self.reply(b)
        self.assertEqual(self.router.chats[-1]["model"], OTHER)
        self.assertEqual(self.router.loads, [GEMMA, OTHER, GEMMA, OTHER])
        # Clearing it: the server's choice
        got = await self.set_model(a, wren, None)
        self.assertIsNone(got["character"]["model"])
        await a.close()
        await b.close()

    async def test_a_switch_interrupts_replies_in_other_chats(self):
        await self.start()
        await self.loaded()
        self.router.word_delay = 0.05           # a slow reply, to be cut off
        a, _ = await self.connect()
        wren = self.lists["characters"][0]["id"]
        await self.open_chat(a, wren)
        b, _ = await self.connect()
        await b.send_json({"type": "character.create", "fields": {"name": "Wren two", "model": OTHER}})
        made, _ = await self.until(b, lambda m: m["type"] == "character")
        await a.send_json({"type": "say", "text": "tell me a long story"})
        await self.until(a, lambda m: m["type"] == "reply.chunk")
        await self.open_chat(b, made["character"]["id"])    # its model replaces the one replying in a's chat
        cut, _ = await self.until(a, lambda m: m["type"] in ("reply.cancel", "reply.end"))
        self.assertEqual(cut["type"], "reply.cancel")
        await self.models_until(b, "loaded", OTHER)
        await a.close()
        await b.close()

    async def test_unknown_models_are_refused_and_a_gone_one_falls_back(self):
        await self.start()
        await self.loaded()
        a, _ = await self.connect()
        wren = self.lists["characters"][0]["id"]
        err = await self.set_model(a, wren, "no-such-model")
        self.assertEqual((err["type"], err["code"]), ("error", "bad_request"))
        self.assertIn("There is no model", err["text"])
        err = await self.set_model(a, wren, "openai:gpt-none")
        self.assertEqual((err["type"], err["code"]), ("error", "bad_request"))
        # A model that was in the list when it was set and has gone since
        p = self.app[PARLEY]
        card = p.store.get_character(wren)["card"]
        card.setdefault("extensions", {}).setdefault("parley", {})["model"] = "gone-model"
        p.store.update_character(wren, card)
        await self.open_chat(a, wren)
        await a.send_json({"type": "say", "text": "hi"})
        note, _ = await self.until(a, lambda m: m["type"] == "notice" and m.get("code") == "model_unavailable")
        self.assertIn("gone-model", note["text"])
        r = await self.reply(a)
        self.assertEqual(r["end"]["type"], "reply.end")
        self.assertEqual(self.router.chats[-1]["model"], GEMMA)
        await a.send_json({"type": "say", "text": "again"})
        frames = (await self.reply(a))["frames"]
        self.assertFalse([m for m in frames if m["type"] == "notice"])     # said once per chat
        await a.close()


@unittest.skipUnless(support.HAVE_AIOHTTP, "needs aiohttp: run the suite in the brain image")
class SingleModel(RouterBase):
    SINGLE = True

    async def test_a_fixed_model_cannot_switch(self):
        await self.start(llm_model="my-endpoint-model")
        await self.loaded()
        ws, models = await self.connect()
        self.assertEqual(models["current"], "my-endpoint-model")
        self.assertEqual(models["items"], [{"id": "my-endpoint-model", "size_gb": None, "status": "loaded"}])
        await ws.send_json({"type": "model.select", "model": "something-else"})
        err, _ = await self.until(ws, lambda m: m["type"] == "error")
        self.assertEqual(err["code"], "models_unsupported")
        await ws.send_json({"type": "model.select", "model": "my-endpoint-model"})
        again, _ = await self.until(ws, lambda m: m["type"] == "models")
        self.assertEqual(again["status"], "loaded")
        async with self.http.post(self.base + "/api/models/select", json={"model": "x"}) as r:
            self.assertEqual(r.status, 409)
        await self.session(ws)
        await ws.send_json({"type": "say", "text": "hi"})
        await self.reply(ws)
        self.assertEqual(self.router.chats[-1]["model"], "my-endpoint-model")
        self.assertEqual(self.router.loads, [])
        await ws.close()

    async def test_without_a_model_name_it_is_called_default(self):
        await self.start()
        await self.loaded()
        _, models = await self.connect()
        self.assertEqual((models["current"], models["default"]), ("default", "default"))


@unittest.skipUnless(support.HAVE_AIOHTTP, "needs aiohttp: run the suite in the brain image")
class Fake(Base):
    async def test_fake_switching(self):
        await self.start_brain(llm="fake", fake_load=0.8)
        await self.loaded()
        ws, models = await self.connect()
        self.assertEqual((models["current"], models["status"], models["default"]), ("fake-small", "loaded", "fake-small"))
        self.assertEqual([(i["id"], i["status"]) for i in models["items"]],
                         [("fake-small", "loaded"), ("fake-large", "unloaded"), ("fake-broken", "unloaded")])
        await ws.send_json({"type": "model.select", "model": "fake-large"})
        done, seen = await self.models_until(ws, "loaded", "fake-large")
        progress = [m["progress"] for m in seen if m["type"] == "models" and m["status"] == "loading"]
        self.assertEqual(progress, [0.0, 0.5, 1.0])
        await self.session(ws)
        await ws.send_json({"type": "say", "text": "hi"})
        await self.reply(ws)
        self.assertEqual(self.app[PARLEY].llm.requests[-1]["model"], "fake-large")

        await ws.send_json({"type": "model.select", "model": "fake-broken"})
        failed, _ = await self.models_until(ws, "failed", "fake-broken")
        self.assertIn("never can", failed["error"])
        self.assertEqual({i["id"]: i["status"] for i in failed["items"]}["fake-broken"], "failed")
        await ws.send_json({"type": "say", "text": "hi"})
        err, _ = await self.until(ws, lambda m: m["type"] == "error")
        self.assertEqual(err["code"], "model_unavailable")
        await ws.close()

    async def test_the_last_selection_wins(self):
        await self.start_brain(llm="fake", fake_load=0.6)
        await self.loaded()
        ws, _ = await self.connect()
        await ws.send_json({"type": "model.select", "model": "fake-broken"})
        await self.models_until(ws, "loading", "fake-broken")
        await ws.send_json({"type": "model.select", "model": "fake-large"})
        done, seen = await self.models_until(ws, "loaded", "fake-large")
        self.assertFalse([m for m in seen if m["type"] == "models" and m["status"] == "failed"])
        await asyncio.sleep(0.7)            # the abandoned load must not come back to overwrite it
        self.assertEqual((self.app[PARLEY].models.current, self.app[PARLEY].models.status), ("fake-large", "loaded"))
        await ws.close()


class Ids(unittest.TestCase):
    def test_ids_from_file_names(self):
        from parley.models import model_id
        self.assertEqual(model_id("gemma-4-12B-it-Q4_K_M.gguf"), "gemma-4-12B-it-Q4_K_M")
        self.assertEqual(model_id("models/x.GGUF"), "x")
        self.assertEqual(model_id(" plain-id "), "plain-id")
        self.assertEqual(model_id(""), "")

    def test_sizes(self):
        from parley.models import gguf_size
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "a.gguf"), "wb") as f:
                f.truncate(2_340_000_000)
            os.makedirs(os.path.join(tmp, "split"))
            for i in (1, 2):
                with open(os.path.join(tmp, "split", f"split-0000{i}-of-00002.gguf"), "wb") as f:
                    f.truncate(1_000_000_000)
            self.assertEqual(gguf_size(tmp, "/models/a.gguf", "a"), 2.34)
            self.assertEqual(gguf_size(tmp, None, "a"), 2.34)
            self.assertEqual(gguf_size(tmp, "/models/split", "split"), 2.0)
            self.assertIsNone(gguf_size(tmp, None, "missing"))
            self.assertIsNone(gguf_size("", None, "a"))
            self.assertIsNone(gguf_size(os.path.join(tmp, "nope"), None, "a"))


if __name__ == "__main__":
    unittest.main()
