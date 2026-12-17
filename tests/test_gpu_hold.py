"""Lending the GPU (docs/ARCHITECTURE.md, Lending the GPU): POST /api/gpu/hold unloads the LLM
and keeps it unloaded until /api/gpu/release or the lease runs out, so another job (voice
training) can have the memory. Driven over REST and the WebSocket against the fake backend and a
fake llama.cpp router (loopback only); those tests need aiohttp and run in the brain image. The
startup case at the end needs only the standard library.
"""
import asyncio
import os
import tempfile
import time
import unittest

import support
from test_models import GEMMA, OTHER, Base, RouterBase

from parley import models as models_module
from parley.config import Settings
from parley.fakellm import FakeLLM
from parley.models import HOLD_TTL, HOLD_TTL_MAX, HOLD_TTL_MIN, ModelManager, ModelUnavailable, hold_ttl
from parley.sse import LLMError

if support.HAVE_AIOHTTP:
    import aiohttp
    from aiohttp import web

    from parley import llm as llm_module
    from parley.server import PARLEY, create_app

REASON = "Training the voice 'Wren' (about 20 min)"


class HoldMixin:
    """REST helpers for the GPU routes."""

    async def hold(self, status=200, **body):
        async with self.http.post(self.base + "/api/gpu/hold", json=body) as r:
            self.assertEqual(r.status, status, await r.text())
            return await r.json()

    async def release(self, **body):
        async with self.http.post(self.base + "/api/gpu/release", json=body or None) as r:
            self.assertEqual(r.status, 200, await r.text())
            return await r.json()

    async def gpu(self):
        async with self.http.get(self.base + "/api/gpu") as r:
            self.assertEqual(r.status, 200)
            return await r.json()

    async def held_frame(self, ws):
        m, _ = await self.until(ws, lambda m: m["type"] == "models" and m.get("hold") is not None)
        return m

    def fast_sync(self):
        """The models sync every 0.1 s instead of every 30 s."""
        saved = models_module.SYNC_EVERY
        models_module.SYNC_EVERY = 0.1
        self.addCleanup(setattr, models_module, "SYNC_EVERY", saved)


@unittest.skipUnless(support.HAVE_AIOHTTP, "needs aiohttp: run the suite in the brain image")
class RouterHold(HoldMixin, RouterBase):

    async def test_hold_waits_for_the_unload_renews_and_release_reloads(self):
        await self.start()
        await self.loaded()
        ws, first = await self.connect()
        self.assertIsNone(first["hold"])
        self.router.unload_seconds = 0.4        # like the real router: the model leaves a moment later
        t = time.monotonic()
        body = await self.hold(by="trainer", reason=REASON, ttl=300)
        self.assertGreater(time.monotonic() - t, 0.3, "the answer came before the model had left")
        self.assertEqual(self.router.state[GEMMA]["value"], "unloaded")
        self.assertEqual((body["held"], body["by"], body["reason"], body["unloaded"]), (True, "trainer", REASON, GEMMA))
        self.assertAlmostEqual(body["until"], time.time() + 300, delta=5)
        self.assertNotIn("warning", body)
        self.assertEqual(self.router.unloads, [GEMMA])
        # Every client is told: no model, the reason as the error, and who holds the GPU
        m = await self.held_frame(ws)
        self.assertEqual((m["current"], m["status"], m["hold"]), (None, "none", {"by": "trainer", "reason": REASON}))
        self.assertIn(REASON, m["error"])
        self.assertEqual(await self.gpu(), body)
        async with self.http.get(self.base + "/api/models") as r:
            self.assertEqual((await r.json())["hold"], {"by": "trainer", "reason": REASON})

        # Renewing (the holder's keep-alive) moves the lease and unloads nothing again
        renewed = await self.hold(by="trainer", reason=REASON, ttl=600)
        self.assertTrue(renewed["held"])
        self.assertGreater(renewed["until"], body["until"] + 250)
        self.assertEqual(renewed["unloaded"], GEMMA)
        self.assertEqual(self.router.unloads, [GEMMA])
        # ... and a new reason reaches the clients
        await self.hold(by="trainer", reason="Training the voice 'Wren': epoch 3 of 10", ttl=600)
        m, _ = await self.until(ws, lambda m: m["type"] == "models" and "epoch 3" in (m["error"] or ""))
        self.assertEqual(m["hold"]["reason"], "Training the voice 'Wren': epoch 3 of 10")

        # Release: the model that was loaded loads again, in the background
        self.assertEqual(await self.release(by="trainer"), {"held": False, "reloading": GEMMA})
        done, seen = await self.models_until(ws, "loaded", GEMMA)
        self.assertIsNone(done["hold"])
        self.assertTrue([m for m in seen if m["type"] == "models" and m["status"] == "loading" and m["hold"] is None])
        self.assertEqual(self.router.loads, [GEMMA, GEMMA])
        # Idempotent
        self.assertEqual(await self.release(), {"held": False, "reloading": None})
        self.assertEqual(await self.gpu(), {"held": False, "by": None, "reason": None, "until": None, "unloaded": None})
        self.assertEqual(self.router.loads, [GEMMA, GEMMA])
        await ws.close()

    async def test_the_unload_wait_is_bounded(self):
        await self.start()
        await self.loaded()
        saved = llm_module.UNLOAD_WAIT
        llm_module.UNLOAD_WAIT = 0.3
        self.addCleanup(setattr, llm_module, "UNLOAD_WAIT", saved)
        self.router.unload_seconds = 30         # it never leaves while the test runs
        t = time.monotonic()
        body = await self.hold(by="trainer", reason=REASON)
        self.assertLess(time.monotonic() - t, 3)
        self.assertTrue(body["held"])
        self.assertEqual(body["unloaded"], GEMMA)
        self.assertIn("still loaded", body["warning"])
        self.assertEqual(await self.release(), {"held": False, "reloading": GEMMA})
        await self.loaded()

    async def test_a_hold_interrupts_a_reply_in_progress(self):
        self.router.reply = " ".join(["This is a long sentence with many words in it."] * 5)
        self.router.word_delay = 0.06
        await self.start()
        await self.loaded()
        ws, _ = await self.connect()
        await self.session(ws)
        await ws.send_json({"type": "say", "text": "tell me everything"})
        await self.until(ws, lambda m: m["type"] == "reply.chunk")
        await self.hold(by="trainer", reason=REASON)
        end, frames = await self.until(ws, lambda m: m["type"] in ("reply.cancel", "reply.end"))
        self.assertEqual(end["type"], "reply.cancel")
        self.assertFalse([m for m in frames if m["type"] == "error"], "the stream must not end in an llm_error")
        await self.until(ws, lambda m: m["type"] == "state" and m["state"] == "idle")
        self.assertEqual(self.router.state[GEMMA]["value"], "unloaded")
        await ws.close()

    async def test_the_watchdog_keeps_the_gpu_free_while_held(self):
        self.fast_sync()
        await self.start()
        await self.loaded()
        # Not held: a model that went missing behind the brain's back is loaded again
        self.router.state[GEMMA] = {"value": "unloaded"}
        deadline = time.monotonic() + 3
        while self.router.loads != [GEMMA, GEMMA]:
            self.assertLess(time.monotonic(), deadline, f"never reloaded: {self.router.loads}")
            await asyncio.sleep(0.05)
        await self.loaded()
        # Held: nothing is reloaded ...
        ws, _ = await self.connect()
        await self.hold(by="trainer", reason=REASON)
        await asyncio.sleep(0.5)                # five syncs
        self.assertEqual(self.router.loads, [GEMMA, GEMMA])
        self.assertEqual(self.app[PARLEY].models.status, "none")
        # ... and a model loaded by someone else is unloaded again
        self.router.state[OTHER] = {"value": "loaded"}
        deadline = time.monotonic() + 3
        while self.router.state[OTHER]["value"] != "unloaded":
            self.assertLess(time.monotonic(), deadline, "the stray model stayed loaded")
            await asyncio.sleep(0.05)
        self.assertIn(OTHER, self.router.unloads)
        self.assertEqual(self.router.loads, [GEMMA, GEMMA])
        # The model put back is the one the hold took; the clients saw no load before the release
        self.assertEqual(await self.release(), {"held": False, "reloading": GEMMA})
        _, seen = await self.models_until(ws, "loaded", GEMMA)
        statuses = [m["status"] for m in seen if m["type"] == "models"]
        self.assertEqual(statuses[0], "none")
        self.assertEqual(set(statuses[:statuses.index("loading")]), {"none"})
        await ws.close()


@unittest.skipUnless(support.HAVE_AIOHTTP, "needs aiohttp: run the suite in the brain image")
class FixedModelHold(HoldMixin, RouterBase):
    SINGLE = True

    async def test_a_fixed_model_cannot_be_held(self):
        await self.start(llm_model="my-endpoint-model")
        await self.loaded()
        body = await self.hold(status=409, by="trainer", reason=REASON)
        self.assertEqual(body["code"], "models_unsupported")
        self.assertFalse((await self.gpu())["held"])
        self.assertEqual(self.app[PARLEY].models.status, "loaded")


@unittest.skipUnless(support.HAVE_AIOHTTP, "needs aiohttp: run the suite in the brain image")
class FakeHold(HoldMixin, Base):

    async def start_fake(self, **options):
        await self.start_brain(**{"llm": "fake", "fake_load": 0.2, **options})
        await self.loaded()
        return self.app[PARLEY].llm

    async def test_model_select_is_refused_while_held(self):
        llm = await self.start_fake()
        ws, _ = await self.connect()
        body = await self.hold(by="trainer", reason=REASON)
        self.assertEqual(body["unloaded"], "fake-small")
        self.assertEqual((llm.loaded, llm.unloads), (None, ["fake-small"]))
        await self.held_frame(ws)
        await ws.send_json({"type": "model.select", "model": "fake-large"})
        err, seen = await self.until(ws, lambda m: m["type"] == "error")
        self.assertEqual((err["code"], err["ref"]), ("model_unavailable", "model.select"))
        self.assertIn("can't be switched", err["text"])
        self.assertIn(REASON, err["text"])
        self.assertFalse([m for m in seen if m["type"] == "models" and m["status"] == "loading"])
        async with self.http.post(self.base + "/api/models/select", json={"model": "fake-large"}) as r:
            self.assertEqual(r.status, 503)
            refused = await r.json()
        self.assertEqual(refused["code"], "model_unavailable")
        self.assertIn(REASON, refused["error"])
        await asyncio.sleep(0.3)                # longer than a fake load
        self.assertIsNone(llm.loaded)
        # After the release the old model comes back, and selecting works again
        self.assertEqual(await self.release(), {"held": False, "reloading": "fake-small"})
        await self.models_until(ws, "loaded", "fake-small")
        await ws.send_json({"type": "model.select", "model": "fake-large"})
        await self.models_until(ws, "loaded", "fake-large")
        await ws.close()

    async def test_a_turn_while_held_reports_the_reason(self):
        llm = await self.start_fake()
        ws, _ = await self.connect()
        started = await self.session(ws)        # the greeting needs no model
        await self.hold(by="trainer", reason=REASON)
        await self.held_frame(ws)
        asked = len(llm.requests)
        t = time.monotonic()
        await ws.send_json({"type": "say", "text": "are you there?"})
        err, seen = await self.until(ws, lambda m: m["type"] == "error", timeout=3)
        self.assertLess(time.monotonic() - t, 1.0, "the turn waited instead of failing")
        self.assertEqual(err["code"], "model_unavailable")
        self.assertIn(REASON, err["text"])
        self.assertIn("paused", err["text"])
        self.assertFalse([m for m in seen if m["type"] == "reply.start"])
        await self.until(ws, lambda m: m["type"] == "state" and m["state"] == "idle")
        self.assertEqual(len(llm.requests), asked)
        async with self.http.get(f"{self.base}/api/chats/{started['chat_id']}/messages") as r:
            messages = (await r.json())["messages"]
        self.assertEqual([m["role"] for m in messages], ["char", "user"])     # kept, with no empty reply
        # Once released, the same chat replies again
        await self.release()
        await self.models_until(ws, "loaded", "fake-small")
        await ws.send_json({"type": "say", "text": "and now?"})
        self.assertEqual((await self.reply(ws))["end"]["type"], "reply.end")
        await ws.close()

    async def test_the_lease_runs_out_like_a_release(self):
        llm = await self.start_fake()
        p = self.app[PARLEY]
        ws, _ = await self.connect()
        # Straight to the manager: over HTTP the ttl is at least 30 s
        await p.hold_gpu("trainer", REASON, 0.5)
        self.assertIsNone(llm.loaded)
        await asyncio.sleep(0.3)
        renewed = await p.hold_gpu("trainer", None, 0.5)     # a keep-alive; no reason keeps the old one
        self.assertEqual(renewed["reason"], REASON)
        await asyncio.sleep(0.35)               # past the first deadline, before the renewed one
        self.assertTrue((await self.gpu())["held"])
        self.assertIsNone(llm.loaded)
        done, seen = await self.models_until(ws, "loaded", "fake-small", timeout=3)
        self.assertIsNone(done["hold"])
        self.assertEqual(await self.gpu(), {"held": False, "by": None, "reason": None, "until": None, "unloaded": None})
        self.assertEqual(llm.loaded, "fake-small")
        self.assertEqual(llm.unloads, ["fake-small"])
        self.assertEqual(await self.release(), {"held": False, "reloading": None})
        await ws.close()

    async def test_a_hold_during_a_load_cancels_it_and_brings_that_model_back(self):
        llm = await self.start_fake(fake_load=0.6)
        ws, _ = await self.connect()
        await ws.send_json({"type": "model.select", "model": "fake-large"})
        await self.models_until(ws, "loading", "fake-large")
        body = await self.hold(by="trainer", reason=REASON)
        self.assertEqual(body["unloaded"], "fake-large")
        await asyncio.sleep(0.8)                # the abandoned load must not finish behind the hold
        self.assertIsNone(llm.loaded)
        self.assertEqual(self.app[PARLEY].models.status, "none")
        self.assertEqual(await self.release(), {"held": False, "reloading": "fake-large"})
        await self.models_until(ws, "loaded", "fake-large")
        await ws.close()

    async def test_ttl_is_clamped_and_bad_requests_are_refused(self):
        await self.start_fake()
        body = await self.hold(by="trainer", ttl=1)
        self.assertAlmostEqual(body["until"], time.time() + HOLD_TTL_MIN, delta=3)
        self.assertEqual(body["reason"], "")
        body = await self.hold(by="trainer", ttl=10 ** 9)
        self.assertAlmostEqual(body["until"], time.time() + HOLD_TTL_MAX, delta=3)
        body = await self.hold(by="trainer")
        self.assertAlmostEqual(body["until"], time.time() + HOLD_TTL, delta=3)
        for bad in ({"by": "trainer", "ttl": "soon"}, {"by": "trainer", "ttl": True}, {"reason": "x"},
                    {"by": 5}, {"by": "x" * 41}, {"by": "trainer", "reason": ["x"]}, ["trainer"]):
            async with self.http.post(self.base + "/api/gpu/hold", json=bad) as r:
                self.assertEqual(r.status, 400, bad)
                self.assertEqual((await r.json())["code"], "bad_request")
        async with self.http.post(self.base + "/api/gpu/hold", data=b"not json") as r:
            self.assertEqual(r.status, 400)
        async with self.http.post(self.base + "/api/gpu/release", data=b"") as r:     # no body needed
            self.assertEqual(r.status, 200)
            self.assertEqual(await r.json(), {"held": False, "reloading": "fake-small"})


@unittest.skipUnless(support.HAVE_AIOHTTP, "needs aiohttp: run the suite in the brain image")
class Guards(unittest.IsolatedAsyncioTestCase):
    async def test_the_gpu_routes_need_the_token_and_refuse_other_sites(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = create_app(Settings.load(env={}, data_dir=tmp, llm="fake", fake_load=0.1, token="s3cret",
                                           allowed_hosts="parley.lan", stt="off", voice_url=""))
            runner = web.AppRunner(app, access_log=None)
            await runner.setup()
            await web.TCPSite(runner, "127.0.0.1", 0).start()
            base = f"http://127.0.0.1:{runner.addresses[0][1]}"
            auth = {"Authorization": "Bearer s3cret"}
            body = {"by": "trainer", "reason": REASON}
            try:
                async with aiohttp.ClientSession() as http:
                    for method, path in (("GET", "/api/gpu"), ("POST", "/api/gpu/hold"), ("POST", "/api/gpu/release")):
                        async with http.request(method, base + path, json=body if method == "POST" else None) as r:
                            self.assertEqual(r.status, 401, path)
                        async with http.request(method, base + path, json=body if method == "POST" else None,
                                                headers={"Authorization": "Bearer wrong"}) as r:
                            self.assertEqual(r.status, 401, path)
                    self.assertIsNone(app[PARLEY].models.held)
                    async with http.post(base + "/api/gpu/hold", json=body,
                                         headers={**auth, "Origin": "http://evil.example"}) as r:
                        self.assertEqual(r.status, 403)
                    async with http.post(base + "/api/gpu/hold", json=body,
                                         headers={**auth, "Host": "evil.example"}) as r:
                        self.assertEqual(r.status, 403)
                    self.assertIsNone(app[PARLEY].models.held)
                    async with http.post(base + "/api/gpu/hold?token=s3cret", json=body,
                                         headers={"Host": "parley.lan"}) as r:
                        self.assertEqual(r.status, 200)
                        self.assertTrue((await r.json())["held"])
                    async with http.get(base + "/api/gpu", headers=auth) as r:
                        self.assertEqual((r.status, (await r.json())["by"]), (200, "trainer"))
                    async with http.post(base + "/api/gpu/release", headers=auth) as r:
                        self.assertEqual(r.status, 200)
                        self.assertFalse((await r.json())["held"])
            finally:
                await runner.cleanup()


class Ttl(unittest.TestCase):
    def test_ttl_defaults_and_clamps(self):
        self.assertEqual(hold_ttl(None), HOLD_TTL)
        self.assertEqual((HOLD_TTL, HOLD_TTL_MIN, HOLD_TTL_MAX), (600, 30, 3600))
        self.assertEqual(hold_ttl(5), 30)
        self.assertEqual(hold_ttl(90.5), 90.5)
        self.assertEqual(hold_ttl(1e12), 3600)
        for bad in ("60", True, float("nan"), [60]):
            with self.assertRaises(ValueError):
                hold_ttl(bad)


class Flaky(FakeLLM):
    """The fake backend, not answering until `up`."""
    up = False

    async def list_models(self, rescan=False):
        if not self.up:
            raise LLMError("not reachable (connection refused or no route)")
        return await super().list_models(rescan)


class HeldAtStartup(unittest.IsolatedAsyncioTestCase):
    """A hold that arrives before the LLM has answered once (the brain restarted during a
    training, and the holder renewed): nothing loads when the LLM comes up, and what it had
    loaded is unloaded and put back afterwards."""

    async def test_a_hold_before_the_llm_answers(self):
        saved = models_module.DISCOVER_RETRY
        models_module.DISCOVER_RETRY = 0.05
        self.addCleanup(setattr, models_module, "DISCOVER_RETRY", saved)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        backend = Flaky(0.0, 0.1)
        manager = ModelManager(backend, Settings.load(env={}, data_dir=tmp.name, llm="fake",
                                                      models_dir=os.path.join(tmp.name, "models")))
        sent = []

        async def listener(snap):
            sent.append(snap)
        manager.listeners.append(listener)
        await manager.start()
        try:
            body = await manager.hold("trainer", REASON, 30)
            self.assertEqual((body["held"], body["unloaded"]), (True, None))
            with self.assertRaises(ModelUnavailable) as cm:
                await manager.wait_ready()       # no llm_error from the LLM that is down: the reason
            self.assertIn(REASON, cm.exception.text)
            backend.up = True
            deadline = time.monotonic() + 3
            while backend.loaded is not None or manager.switchable is None:
                self.assertLess(time.monotonic(), deadline, "the LLM's model was never unloaded")
                await asyncio.sleep(0.02)
            self.assertEqual(manager.gpu()["unloaded"], "fake-small")
            self.assertEqual(manager.status, "none")
            self.assertEqual(await manager.release(), {"held": False, "reloading": "fake-small"})
            deadline = time.monotonic() + 3
            while manager.status != "loaded":
                self.assertLess(time.monotonic(), deadline, manager.status)
                await asyncio.sleep(0.02)
            self.assertEqual((manager.current, backend.loaded), ("fake-small", "fake-small"))
            self.assertTrue(sent and sent[-1]["hold"] is None)
        finally:
            await manager.close()


if __name__ == "__main__":
    unittest.main()
